"""Exporte les bilans, traces et ablations de simulations appariées pour le site web.
Les épisodes sont indépendants, sans chevauchement, et validés avant écriture."""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from evaluate import run_episode
from flexpark.experiment import provenance
from flexpark.baselines.heuristics import ALAP, AFAP, PriceAware
from flexpark.baselines.mpc import MPC
from flexpark.baselines.oracle_milp import Oracle
from flexpark.envir.contracts import flexible_contract
from flexpark.envir.drivers import DepartureParams
from flexpark.envir.flexpark_env import FlexParkEnv
from evaluate_methods import ForceOffer

# Compatibilité avec les anciens imports ; une seule implémentation.
OfferOverride = ForceOffer

ROOT = Path(__file__).resolve().parents[1]

POLICIES = ["AFAP", "ALAP", "PriceAware", "MPC", "Oracle", "PPO", "PPO-horizon"]
NONE_ONLY = {"Oracle"}           # l'oracle n'est défini qu'avec l'offre à personne
OFFERS = ["none", "all", "rule26", "learned"]   # rule26 : offrir seulement si rentable (règle 26)
NOISES = [0, 30, 60]
MAIN_DISCOUNT = 0.15
EXTRA_DISCOUNTS = [0.05, 0.10]


def make_policy(name: str, offer: str, model, model_h=None):
    if name == "MPC":
        return MPC(offer)
    if name == "Oracle":
        return Oracle("none")
    if name == "PPO-horizon":
        from flexpark.agents.sb3_horizon import SB3HorizonPolicy
        return ForceOffer(SB3HorizonPolicy(model_h), offer)
    if name == "AFAP":
        return AFAP(offer)
    if name == "ALAP":
        return ALAP(offer)                      # voit le départ ANNONCÉ
    if name == "PriceAware":
        return PriceAware(offer)
    if name != "PPO" or model is None:
        raise ValueError(f"Unknown or unavailable policy: {name}")
    from train import SB3Policy
    return ForceOffer(SB3Policy(model), offer)


def key(policy, offer, discount, noise) -> str:
    d = "-" if offer == "none" else f"{discount:.2f}"
    return f"{policy}|{offer}|{d}|{noise}"


def _to_json(o):
    """Convertit les nombres NumPy (int64, float64, bool_) en types Python pour JSON."""
    return o.item() if hasattr(o, "item") else str(o)


def set_day(env: FlexParkEnv, date: dt.datetime) -> None:
    """Fait simuler à EV2Gym une date précise (au lieu d'une date tirée au hasard)."""
    env.ev2gym.config["random_day"] = False
    env.ev2gym.sim_starting_date = date


def play_day(env, policy, date, seed, checks, full: bool, *, purchase_prices=None) -> dict:
    """Joue une journée. Renvoie son bilan ; avec full=True, aussi la trace par véhicule."""
    set_day(env, date)
    env.reset(seed=seed)
    T, N = env.simulation_length, env.n_ports
    if purchase_prices is not None:
        prices = np.asarray(purchase_prices, dtype=float)
        if prices.shape != (T,) or not np.isfinite(prices).all():
            raise ValueError("purchase_prices must contain one finite price per time step")
        # EV2Gym records electricity purchases with a negative sign.
        env.ev2gym.charge_prices[:] = -prices
    to_kw = 60 / env.timescale

    E = [[None] * T for _ in range(N)]          # énergie de chaque port à la fin de chaque pas
    P = [[None] * T for _ in range(N)]          # puissance de chaque port pendant chaque pas
    power, cum_j, vehicles = [], [], {}
    cum_terms = {"payment": [], "grid": [], "wear": [], "penalty": []}   # bilan cumulé, pour la page
    totals = {"payment": 0.0, "grid": 0.0, "wear": 0.0, "penalty": 0.0}
    j, ev_profit_exact, signature = 0.0, 0.0, []
    log_start = len(getattr(policy, "offer_log", []))
    failures_start = getattr(policy, "solver_failures", 0)
    done, t = False, 0

    while not done:
        active = [(i, ev) for i, ev in enumerate(env.port_evs()) if ev is not None]
        for i, ev in active:
            if ev.flex_id not in vehicles:                       # première fois qu'on voit ce VE
                signature.append((ev.time_of_arrival, ev.flex_declared_departure, round(ev.flex_xi, 9)))
                vehicles[ev.flex_id] = {"id": ev.flex_id, "port": i, "arr": int(ev.time_of_arrival),
                                        "dep": int(ev.time_of_departure), "decl": int(ev.flex_declared_departure),
                                        "cap": round(ev.battery_capacity, 1),
                                        "e_arr": round(ev.battery_capacity_at_arrival, 2),
                                        "e_req": round(ev.flex_e_req, 2)}
        _, reward, terminated, truncated, info = env.step(policy.act(env))
        done = terminated or truncated
        terms = info["terms"]

        checks["max_reward_gap"] = max(checks["max_reward_gap"],
                                       abs(reward - (terms["payment"] + terms["grid"] - terms["wear"])))
        checks["max_overload_kw"] = max(checks["max_overload_kw"], info["overload_kw"])
        for k in totals:
            totals[k] += terms[k]
        j += reward - terms["penalty"]
        power.append(round(float(env.ev2gym.transformers[0].current_power), 2))
        cum_j.append(round(j, 3))
        for k in cum_terms:
            cum_terms[k].append(round(totals[k], 3))
        for i, ev in active:                                     # état de chaque VE après ce pas
            E[i][t] = round(float(ev.current_capacity), 2)
            P[i][t] = round(float(ev.current_energy) * to_kw, 2)

        for e in info["events"]:
            if e["type"] == "contract" and e["ev"] in vehicles:
                vehicles[e["ev"]].update(offered=e["offered"], accepted=e["accepted"],
                                         p_accept=round(e["p_accept"], 3))
            if e["type"] == "departure":
                ev_profit_exact += e["profit"]
                if e["contract"] == "c0":
                    checks["v2g_without_contract_kwh"] += e["v2g_kwh"]
                vehicles[e["ev"]].update({k: (round(v, 3) if isinstance(v, float) else v) for k, v in e.items()
                                          if k in ("contract", "e_guaranteed", "e_departure", "missing_kwh",
                                                   "charged_kwh", "v2g_kwh", "payment", "discount", "grid",
                                                   "wear", "penalty", "profit")})
        t += 1

    checks["max_ev_sum_gap"] = max(checks["max_ev_sum_gap"], abs(ev_profit_exact - j))
    vs = sorted(vehicles.values(), key=lambda v: v["id"])
    out = {
        "seed": seed, "date": date.isoformat(),
        "solver_failures": getattr(policy, "solver_failures", 0) - failures_start,
        "offered": sum(bool(v.get("offered")) for v in vs),
        "J": round(j, 3), **{k: round(v, 3) for k, v in totals.items()},
        "missing_kwh": round(sum(v.get("missing_kwh", 0) for v in vs), 3),
        "discount_paid": round(sum(v.get("discount", 0) for v in vs), 3),
        "v2g_kwh": round(sum(v.get("v2g_kwh", 0) for v in vs), 3),
        "accepted": sum(v.get("contract") == "c" for v in vs), "n_evs": len(vs),
        "_signature": sorted(signature),
    }
    if getattr(policy, "offer_log", None):
        out["rule26_log"] = [dict(entry, value=entry["value"] if np.isfinite(entry["value"]) else None)
                             for entry in policy.offer_log[log_start:]]
    if full:
        out["trace"] = {"power": power, "cumJ": cum_j, "cum": cum_terms, "E": E, "P": P, "vehicles": vs}
    return out


def learning_curve(run_dir: Path, points: int = 300) -> dict | None:
    f = run_dir / "monitor.monitor.csv"
    if not f.exists():
        return None
    mon = pd.read_csv(f, skiprows=1)
    mon["steps"] = mon["l"].cumsum()
    mon["mean50"] = mon["r"].rolling(50, min_periods=1).mean()
    idx = np.unique(np.linspace(0, len(mon) - 1, points).astype(int))
    return {"steps": mon["steps"].iloc[idx].tolist(), "J_mean50": mon["mean50"].iloc[idx].round(2).tolist(),
            "episodes": int(len(mon))}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=None, help="dossier results/models/ppo_sb3_...")
    parser.add_argument("--model-horizon", default=None, help="dossier results/models/ppo_h_... (facultatif)")
    parser.add_argument("--config", default=ROOT / "configs" / "public_10.yaml")
    parser.add_argument("--drivers", default=ROOT / "configs" / "drivers.yaml")
    parser.add_argument("--start", default="2023-03-06", help="premier jour simulé (AAAA-MM-JJ)")
    parser.add_argument("--days", type=int, default=28, help="épisodes indépendants sans chevauchement")
    parser.add_argument("--anim-days", type=int, default=7, help="jours avec trace complète (animation)")
    parser.add_argument("--out", default=ROOT / "web" / "data" / "results.js")
    parser.add_argument("--policies", nargs="+", choices=POLICIES, default=None)
    parser.add_argument("--ablations", nargs="*", choices=["no_v2g", "full_guarantee"], default=[])
    args = parser.parse_args(argv)
    if args.days <= 0 or args.anim_days <= 0:
        parser.error("--days must be positive and --anim-days positive")

    run_dir = Path(args.model) if args.model else None
    model = model_h = None
    if run_dir or args.model_horizon:
        from stable_baselines3 import PPO
        model = PPO.load(run_dir / "model.zip") if run_dir else None
        model_h = PPO.load(Path(args.model_horizon) / "model.zip") if args.model_horizon else None
    available = [p for p in POLICIES if (p != "PPO" or model is not None)
                 and (p != "PPO-horizon" or model_h is not None)]
    policies = args.policies or available
    if any(p not in available for p in policies):
        parser.error("PPO policies require their corresponding model")
    env = FlexParkEnv(args.config, args.drivers)
    cfg = env.ev2gym.config
    start = dt.datetime.strptime(args.start, "%Y-%m-%d").replace(hour=cfg["hour"], minute=cfg["minute"])
    # Fenêtres indépendantes sans chevauchement ; aucun bilan calendaire continu.
    spacing_days = int(np.ceil(env.simulation_length * env.dt_hours / 24))
    dates = [start + dt.timedelta(days=d * spacing_days) for d in range(args.days)]
    n_anim = min(args.anim_days, args.days)
    rho, bias = env.flexible.guarantee, env.departure_params.bias_minutes

    checks = {"max_reward_gap": 0.0, "max_overload_kw": 0.0, "v2g_without_contract_kwh": 0.0,
              "max_ev_sum_gap": 0.0, "same_drivers_all_policies": True, "episodes": 0}
    signatures, days_meta, summary, traces = {}, {}, {}, {}

    jobs = [(p, o, MAIN_DISCOUNT, n, args.days) for n in NOISES for o in OFFERS for p in policies
            if (o != "learned" or p in {"PPO", "PPO-horizon"}) and not (o != "none" and p in NONE_ONLY)] + \
           [(p, "all", d, n, n_anim) for n in NOISES for d in EXTRA_DISCOUNTS for p in policies if p not in NONE_ONLY]
    try:
        for k, (pol, offer, disc, noise, n_days) in enumerate(jobs):
            env.flexible = flexible_contract(discount=disc, guarantee=rho)
            env.departure_params = DepartureParams(bias_minutes=bias, std_minutes=float(noise))
            policy = make_policy(pol, offer, model, model_h)
            kk = key(pol, offer, disc, noise)
            summary[kk] = []
            for d in range(n_days):
                full = d < n_anim and disc == MAIN_DISCOUNT
                out = play_day(env, policy, dates[d], seed=d, checks=checks, full=full)
                checks["episodes"] += 1
                sig = out.pop("_signature")
                s_key = f"{noise}|{d}"
                if s_key in signatures:
                    checks["same_drivers_all_policies"] &= signatures[s_key] == sig
                else:
                    signatures[s_key] = sig
                if d not in days_meta:
                    sim = env.ev2gym
                    days_meta[d] = {"date": dates[d].strftime("%Y-%m-%d"),
                                    "weekday": dates[d].weekday(),
                                    "price": (-sim.charge_prices[0]).round(4).tolist(),
                                    "price_dis": (sim.discharge_prices[0]).round(4).tolist()}
                if full:
                    traces[f"{kk}|{d}"] = out.pop("trace")
                summary[kk].append(out)
            print(f"[{k + 1:2d}/{len(jobs)}] {kk:28s} {n_days:2d} jours, "
                  f"J moyen = {np.mean([x['J'] for x in summary[kk]]):7.2f} €")

        # Recoupement : scripts/evaluate.py (autre code) doit donner le même J sur les mêmes jours
        cross = []
        env.flexible = flexible_contract(discount=MAIN_DISCOUNT, guarantee=rho)
        env.departure_params = DepartureParams(bias_minutes=bias, std_minutes=30.0)
        for pol in policies:
            for d in range(min(3, args.days)):
                set_day(env, dates[d])
                ref = run_episode(env, make_policy(pol, "none", model, model_h), seed=d)["J"]
                mine = summary[key(pol, "none", MAIN_DISCOUNT, 30)][d]["J"]
                cross.append({"policy": pol, "day": d, "evaluate_py": round(ref, 3), "export": round(mine, 3)})
        from ablations import run_ablations
        ablations = run_ablations(env, policies, model, model_h, dates, args.ablations,
                                  summary, signatures, checks)
    finally:
        env.close()

    data = {
        "meta": {
            **provenance(args.config, args.drivers, env),
            "independent_episodes": True, "start_spacing_days": spacing_days,
            "generated": dt.datetime.now().isoformat(timespec="minutes"),
            "config": Path(args.config).name, "model": run_dir.name if run_dir else None,
            "model_horizon": Path(args.model_horizon).name if args.model_horizon else None,
            "days": args.days, "anim_days": n_anim, "T": env.simulation_length,
            "timescale_min": env.timescale, "start_hour": cfg["hour"], "n_ports": env.n_ports,
            "tr_limit_kw": float(cfg["transformer"]["max_power"]),
            "base_price": env.base_price, "battery_wear": env.battery_wear, "penalty": env.penalty,
            "guarantee": rho, "policies": policies, "none_only": sorted(NONE_ONLY), "offers": OFFERS, "noises": NOISES,
            "discount": MAIN_DISCOUNT, "discounts": sorted(EXTRA_DISCOUNTS + [MAIN_DISCOUNT]),
            "trained_on": ({"discount": yaml.safe_load((run_dir / "drivers.yaml").read_text())["contract"]["discount"],
                            "noise": yaml.safe_load((run_dir / "drivers.yaml").read_text())["departure"]["std_minutes"]}
                           if run_dir and (run_dir / "drivers.yaml").exists() else None),
            "training_metadata": json.loads((run_dir / "metadata.json").read_text()) if run_dir and (run_dir / "metadata.json").exists() else None,
        },
        "days": days_meta,
        "summary": summary,
        "traces": traces,
        "learning": learning_curve(run_dir) if run_dir else None,
        "ablations": ablations,
        "learning_h": learning_curve(Path(args.model_horizon)) if args.model_horizon else None,
        "checks": {**{k: (round(v, 9) if isinstance(v, float) else v) for k, v in checks.items()},
                   "cross_check_evaluate_py": cross},
    }
    from ablations import validate_checks
    validate_checks(data["checks"])
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("window.FLEXPARK = " + json.dumps(data, separators=(",", ":"), default=_to_json, allow_nan=False) + ";\n",
                   encoding="utf-8")
    print(f"\nÉcrit {out} ({out.stat().st_size / 1e6:.1f} Mo), {checks['episodes']} épisodes simulés.")
    print("Vérifications :", json.dumps(data["checks"], indent=1, ensure_ascii=False, default=_to_json)[:1500])


if __name__ == "__main__":
    main()
