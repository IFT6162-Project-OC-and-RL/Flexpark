"""Exporte un épisode de démonstration avec un prix d'achat alterné."""
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ablations import validate_checks
from export_web import ROOT, DepartureParams, FlexParkEnv, _to_json, key, make_policy, play_day
from flexpark.envir.contracts import flexible_contract


def write_price_stress(archive, out: Path, model: Path | None = None, model_horizon: Path | None = None):
    meta = archive["meta"]
    reference = archive["days"]["0"]
    date = dt.date.fromisoformat(reference["date"])
    baseline = next(rows[0] for k, rows in archive["summary"].items() if k.split("|")[1] == "none")
    start, seed = dt.datetime.fromisoformat(baseline["date"]), baseline["seed"]
    if start.date() != date:
        raise ValueError("La date de référence ne correspond pas au premier épisode")
    price_interval_minutes = 60
    price_block = np.arange(meta["T"]) * meta["timescale_min"] // price_interval_minutes
    price = np.where(price_block % 2 == 0, 0.01, 1.20)

    models = {}
    for policy, directory, field in (("PPO", model, "model"), ("PPO-horizon", model_horizon, "model_horizon")):
        if directory is not None:
            if directory.name != meta[field]:
                raise ValueError(f"Le modèle {policy} doit correspondre à celui de l'archive")
            from stable_baselines3 import PPO
            models[policy] = PPO.load(directory / "model.zip")

    checks = dict(max_reward_gap=0.0, max_overload_kw=0.0, v2g_without_contract_kwh=0.0,
                  max_ev_sum_gap=0.0, same_drivers_all_policies=True)
    summary, traces, signatures = {}, {}, {}
    with TemporaryDirectory() as directory:
        config, drivers = Path(directory) / "config.yaml", Path(directory) / "drivers.yaml"
        config.write_text(meta["config_yaml"], encoding="utf-8")
        drivers.write_text(meta["drivers_yaml"], encoding="utf-8")
        env = FlexParkEnv(config, drivers)
        env.flexible = flexible_contract(discount=meta["discount"], guarantee=env.flexible.guarantee)
        bias = env.departure_params.bias_minutes
        try:
            for noise in meta["noises"]:
                env.departure_params = DepartureParams(bias_minutes=bias, std_minutes=noise)
                for offer in meta["offers"]:
                    for policy in meta["policies"]:
                        k = key(policy, offer, meta["discount"], noise)
                        if k not in archive["summary"] or (policy.startswith("PPO") and policy not in models):
                            continue
                        controller = make_policy(policy, offer, models.get("PPO"), models.get("PPO-horizon"))
                        result = play_day(env, controller, start, seed, checks, full=True, purchase_prices=price)
                        np.testing.assert_array_equal(env.ev2gym.charge_prices[0], -price)
                        np.testing.assert_array_equal(env.ev2gym.discharge_prices[0].round(4), reference["price_dis"])
                        signature = result.pop("_signature")
                        checks["same_drivers_all_policies"] &= signature == signatures.setdefault(noise, signature)
                        traces[k] = result.pop("trace")
                        result.pop("rule26_log", None)
                        summary[k] = result
                        print(f"{k:28s} J = {result['J']:8.3f} EUR", flush=True)
        finally:
            env.close()
    validate_checks(checks)

    data = {
        "archive_generated": meta["generated"], "source_sha256": meta["source_sha256"],
        "day": {"date": reference["date"], "price": price.tolist(), "price_dis": reference["price_dis"],
                "price_interval_minutes": price_interval_minutes},
        "summary": summary, "traces": traces,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("window.FLEXPARK_PRICE_STRESS = " + json.dumps(data, separators=(",", ":"),
                   default=_to_json, allow_nan=False) + ";\n", encoding="utf-8")
    print(f"{len(traces)} simulations exportées dans {out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "web/data/results.js")
    parser.add_argument("--out", type=Path, default=ROOT / "web/data/price-stress.js")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--model-horizon", type=Path)
    args = parser.parse_args()
    source = args.results.read_text(encoding="utf-8")
    archive = json.loads(source[source.index("{"):source.rindex("}") + 1])
    write_price_stress(archive, args.out, args.model, args.model_horizon)


if __name__ == "__main__":
    main()
