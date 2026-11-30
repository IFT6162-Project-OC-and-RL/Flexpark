"""Évalue les ablations sur des épisodes appariés, sans réentraîner PPO.
Les comparaisons d'offre et de bruit réutilisent les simulations principales."""
from dataclasses import replace
import math
import statistics

VARIANTS = {
    "no_v2g": {"v2g_allowed": False},
    "full_guarantee": {"guarantee": 1.0},
}


def validate_checks(checks):
    for name in ("max_reward_gap", "max_ev_sum_gap", "max_overload_kw", "v2g_without_contract_kwh"):
        value = checks[name]
        if not math.isfinite(value) or value > 1e-5:
            raise ValueError(f"Validation failed: {name}={value}")
    if not checks["same_drivers_all_policies"]:
        raise ValueError("Different drivers across paired runs")
    for row in checks.get("cross_check_evaluate_py", []):
        if abs(row["evaluate_py"] - row["export"]) > .002:
            raise ValueError(f"Evaluation cross-check failed: {row}")


def run_ablations(env, policies, model, model_h, dates, variants, summary, signatures, checks):
    from export_web import make_policy, play_day, key, MAIN_DISCOUNT
    from flexpark.envir.drivers import DepartureParams
    base_contract, base_departure = env.flexible, env.departure_params
    output = {}
    try:
        for variant in variants:
            env.flexible = replace(base_contract, **VARIANTS[variant])
            env.departure_params = DepartureParams(base_departure.bias_minutes, 30.)
            output[variant] = {}
            for pol in policies:
                if pol == "Oracle":
                    continue
                for offer in ("all", "rule26"):
                    policy = make_policy(pol, offer, model, model_h)
                    rows = []
                    for seed, date in enumerate(dates):
                        row = play_day(env, policy, date, seed, checks, full=False)
                        checks["episodes"] += 1
                        checks["same_drivers_all_policies"] &= row.pop("_signature") == signatures[f"30|{seed}"]
                        if variant == "no_v2g" and row["v2g_kwh"] > .001:
                            raise ValueError("V2G remains active in no_v2g ablation")
                        rows.append(row)
                    output[variant][key(pol, offer, MAIN_DISCOUNT, 30)] = rows
                    print(f"Ablation {variant}: {pol}/{offer}", flush=True)
    finally:
        env.flexible, env.departure_params = base_contract, base_departure
    return output


def paired_stats(rows, reference):
    def index(items):
        result = {(r["seed"], r["date"]): r for r in items}
        if len(result) != len(items):
            raise ValueError("Duplicate episode identity")
        return result
    left, right = index(rows), index(reference)
    if not left or left.keys() != right.keys():
        raise ValueError("Paired analysis requires identical seeds and dates")
    gains = [left[k]["J"] - right[k]["J"] for k in left]
    return {"n": len(gains), "delta_J": statistics.mean(gains),
            "se_delta_J": statistics.stdev(gains) / math.sqrt(len(gains)) if len(gains) > 1 else None}


def analyze(data):
    summary, meta = data["summary"], data["meta"]
    discount = meta["discount"]
    output = []
    for pol in meta["policies"]:
        base = summary[f"{pol}|none|-|30"]
        for offer in ("all", "rule26", "learned"):
            k = f"{pol}|{offer}|{discount:.2f}|30"
            if k not in summary:
                continue
            rows = summary[k]
            output.append(dict(policy=pol, variant=f"offer_{offer}_vs_none", offer=offer,
                               **paired_stats(rows, base)))
            for variant, experiments in data.get("ablations", {}).items():
                if k in experiments:
                    output.append(dict(policy=pol, variant=variant, offer=offer,
                                       **paired_stats(experiments[k], rows)))
        for offer in ("none", "all", "rule26"):
            d = "-" if offer == "none" else f"{discount:.2f}"
            k = f"{pol}|{offer}|{d}|30"
            if k in summary:
                output.append(dict(policy=pol, variant="no_departure_noise", offer=offer,
                                   **paired_stats(summary[f"{pol}|{offer}|{d}|0"], summary[k])))
    return output
