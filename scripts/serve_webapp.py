"""Serve the FlexPark presentation app and run local EV2Gym simulations."""

import argparse
from dataclasses import replace
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import import_module
from importlib.machinery import PathFinder
from importlib.util import find_spec
import json
import os
from pathlib import Path
import sys
from threading import Lock

import numpy as np

# Both demo configurations use EV2Gym's transformer model without power flow.
os.environ.setdefault("NUMBA_DISABLE_JIT", "1")

ROOT = Path(__file__).resolve().parents[1]
# Use the bundled simulator even when launching directly from a source checkout.
sys.path[:0] = [str(ROOT), str(ROOT / "EV2Gym-main")]

from evaluate import run_episode, run_ev2gym_mpc
from flexpark.baselines.heuristics import AFAPToTarget, ALAP, PriceAware
from flexpark.baselines.mpc import ContractMPC
from flexpark.envir.flexpark_env import FlexParkEnv


ASSETS = ROOT / "webapp"
MODELS = ROOT / "results" / "soft_q"
BENCHMARK_DEPS = ROOT / "results" / "benchmark-deps"
CHECKPOINTS = {"soft-q": MODELS / "q_0.02.pt", "hard-q": MODELS / "q_0.pt"}
HEURISTICS = "flexpark/baselines/heuristics.py"
MPC = "flexpark/baselines/mpc.py"
SOFT_Q = "flexpark/agents/soft_q.py"
POLICIES = {
    "contract-mpc": ("Contract MPC", "#006e65", "Replans charging every 15 minutes and offers contracts selectively.", (MPC,)),
    "soft-q": ("Soft fitted Q", "#5644ac", "Learns which MPC settings to use each hour with an entropy-regularized backup.",
               (SOFT_Q, "scripts/train_soft_q.py", MPC)),
    "hard-q": ("Zero-entropy Q", "#9b386e", "Uses the same fitted Q method with a hard maximum in the Bellman backup.",
               (SOFT_Q, "scripts/train_soft_q.py", MPC)),
    "price-aware": ("Price-aware", "#ae541b", "Charges when prices are low or a reported departure is close.", (HEURISTICS,)),
    "afap": ("Charge ASAP", "#456a89", "Charges at the earliest opportunity up to the requested energy.", (HEURISTICS,)),
    "alap": ("Charge ALAP", "#8f6823", "Delays charging using the driver's reported departure.", (HEURISTICS,)),
    "no-offers": ("MPC without offers", "#276a42", "Uses the contract MPC schedule with contract offers disabled.", (MPC,)),
    "empc": ("EV2Gym eMPC", "#a64950", "Uses actual departures and implicit V2G permission. FlexPark scores its dispatch afterward.",
             ("EV2Gym-main/ev2gym/baselines/mpc/eMPC.py", "scripts/evaluate.py")),
}
FACTORIES = {
    "contract-mpc": ContractMPC,
    "no-offers": lambda: ContractMPC(offers="none"),
    "price-aware": PriceAware,
    "afap": AFAPToTarget,
    "alap": ALAP,
}
SITES = {"workplace": ROOT / "configs" / "workplace_10.yaml", "public": ROOT / "configs" / "public_10.yaml"}
STATIC = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"),
          "/style.css": ("style.css", "text/css")}
RUN_LOCK = Lock()


@lru_cache(maxsize=1)
def gurobi_issue():
    installed = find_spec("gurobipy")
    if installed is None or installed.loader is None:
        # Reuse the workspace-local installation from the eMPC benchmark, if present.
        path = str(BENCHMARK_DEPS)
        spec = PathFinder.find_spec("gurobipy", [path])
        if spec is None or spec.loader is None:
            return "Install gurobipy in the Python environment running the server."
        if path not in sys.path:
            sys.path.append(path)
    try:
        import_module("gurobipy")
    except (ImportError, OSError) as exc:
        return f"Gurobi could not load in this Python environment: {exc}"
    return None


def unavailable(key):
    if key in CHECKPOINTS and (not CHECKPOINTS[key].is_file() or find_spec("torch") is None):
        return "Train the fitted Q checkpoints with scripts/train_soft_q.py."
    if key == "empc":
        return gurobi_issue()
    return None


def controller(key):
    if key in FACTORIES:
        return FACTORIES[key]()
    import torch
    from flexpark.agents.soft_q import FittedQPolicy

    torch.set_num_threads(1)
    return FittedQPolicy(torch.load(CHECKPOINTS[key], map_location="cpu", weights_only=True))


def options():
    return [
        {"id": key, "name": name, "color": color, "description": description, "sources": paths,
         "unavailable": unavailable(key)}
        for key, (name, color, description, paths) in POLICIES.items()
    ]


@lru_cache(maxsize=32)
def simulate(site, seed, noise, key):
    env = FlexParkEnv(SITES[site], ROOT / "configs" / "drivers.yaml")
    env.departure_params = replace(env.departure_params, std_minutes=noise)
    sim = env.ev2gym
    frames = []
    total_j = 0.0

    def record(reward, penalty, events):
        nonlocal total_j
        total_j += float(reward - penalty)
        step = sim.current_step - 1
        transformer = sim.transformers[0]
        ports = [
            None if ev is None else {
                "soc": float(ev.get_soc()),
                "v2g": key == "empc" or bool(getattr(getattr(ev, "flex_contract", None), "v2g_allowed", False)),
            }
            for ev in env.port_evs()
        ]
        useful_events = [
            {name: event[name] for name in (
                "type", "offered", "accepted", "satisfaction", "missing_kwh", "e_departure"
            ) if name in event}
            for event in events if event["type"] != "contract" or event["offered"]
        ]
        frames.append({
            "step": step + 1,
            "ev_kw": float(sim.current_power_usage[step]),
            "price": float(-sim.charge_prices[0, step]),
            "limit": float(transformer.max_power[step]),
            "J": total_j,
            "ports": ports,
            "events": useful_events,
        })

    try:
        if key == "empc":
            import gurobipy as gp

            gp.setParam("OutputFlag", 0)
            gp.setParam("Threads", 1)
            summary = run_ev2gym_mpc(env, seed, on_step=record)
        else:
            summary = run_episode(env, controller(key), seed, on_step=record)
        assert frames and abs(frames[-1]["J"] - summary["J"]) < 1e-7
        return {"id": key, "summary": summary, "frames": frames,
                "date": sim.sim_starting_date.isoformat(), "stepMinutes": env.timescale}
    finally:
        env.close()


def parsed_run(payload):
    if not isinstance(payload, dict) or set(payload) != {"site", "seed", "noise", "policies"}:
        raise ValueError("Provide a site, seed, departure noise and controller list.")
    site, seed, noise, policies = (payload[k] for k in ("site", "seed", "noise", "policies"))
    if not isinstance(site, str) or site not in SITES:
        raise ValueError("Choose a workplace or public site.")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Use an integer seed between 0 and 4,294,967,295.")
    if type(noise) not in (int, float) or not 0 <= noise <= 90:
        raise ValueError("Departure noise must be between 0 and 90 minutes.")
    if (not isinstance(policies, list) or not 1 <= len(policies) <= len(POLICIES)
            or any(not isinstance(key, str) or key not in POLICIES for key in policies)
            or len(set(policies)) != len(policies)):
        raise ValueError("Select at least one controller, with no duplicates.")
    for key in policies:
        if issue := unavailable(key):
            raise ValueError(issue)
    return site, seed, noise, policies


class Handler(BaseHTTPRequestHandler):
    def body(self, status, content_type, data):
        self.send_response(status)
        self.send_header("Content-Type", f"{content_type}; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def send_json(self, status, payload):
        self.body(status, "application/json", json.dumps(payload, allow_nan=False).encode("utf-8"))

    def do_GET(self):
        if self.path in STATIC:
            name, mime = STATIC[self.path]
            self.body(200, mime, (ASSETS / name).read_bytes())
        elif self.path == "/api/options":
            self.send_json(200, options())
        elif self.path.startswith("/api/source/"):
            key = self.path.rsplit("/", 1)[1]
            if key not in POLICIES:
                self.send_json(404, {"error": "Controller source not found."})
                return
            self.send_json(200, [{"path": path, "text": (ROOT / path).read_text(encoding="utf-8")}
                                 for path in POLICIES[key][3]])
        else:
            self.send_json(404, {"error": "Not found."})

    def do_POST(self):
        if self.path != "/api/run":
            self.send_json(404, {"error": "Not found."})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 4096:
                raise ValueError("Invalid simulation request size.")
            site, seed, noise, policies = parsed_run(json.loads(self.rfile.read(length)))
        except ValueError as exc:
            self.send_json(400, {"error": str(exc)})
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()

        def update(payload):
            self.wfile.write((json.dumps(payload, allow_nan=False) + "\n").encode("utf-8"))
            self.wfile.flush()

        try:
            for key in policies:
                update({"kind": "running", "id": key})
                try:
                    # EV2Gym resets NumPy's global random state between runs.
                    with RUN_LOCK:
                        result = simulate(site, seed, noise, key)
                except Exception as exc:
                    self.log_error("%s failed: %s", key, exc)
                    update({"kind": "error", "id": key, "message": str(exc)})
                    continue
                update({"kind": "result", "data": result})
            update({"kind": "complete"})
        except (BrokenPipeError, ConnectionResetError):
            pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        print(f"FlexPark demo  http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
