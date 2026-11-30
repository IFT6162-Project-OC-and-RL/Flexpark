"""Génère les figures du site à partir des simulations de web/data/results.js."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
COLORS = {"Oracle": "#5f5f5a", "MPC": "#e87ba4", "PriceAware": "#ea6935",
          "PPO-horizon": "#008000", "AFAP": "#1bb07c", "PPO": "#2a79d6", "ALAP": "#eda100"}
NOISE_REF = 30          # erreur de départ (min) utilisée pour les figures à bruit fixe

plt.rcParams.update({"figure.figsize": (10, 5), "figure.dpi": 150, "font.size": 11,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "axes.titlelocation": "left"})


def load_results(path: Path) -> dict:
    """Lit 'window.FLEXPARK = {...};' et renvoie le dictionnaire."""
    text = path.read_text(encoding="utf-8")
    return json.loads(text[text.index("{"): text.rindex("}") + 1])


def mean_se(rows: list, key: str = "J") -> tuple:
    """Moyenne et erreur standard de `key` sur une liste d'épisodes."""
    x = np.array([r[key] for r in rows], dtype=float)
    se = x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0
    return float(x.mean()), float(se)


def euros(x: float) -> str:
    """33.2 -> '33,20 €' (format français)."""
    return f"{x:.2f}".replace(".", ",") + " €"


def episode_label(d: dict) -> str:
    m = d["meta"]
    return f"{m['days']} épisodes de {m['episode_hours']:g} h"


def fig_profit(d: dict, out: Path):
    """Barres horizontales : J moyen par politique, sans contrat, bruit de référence."""
    S, pols = d["summary"], d["meta"]["policies"]
    stats = {p: mean_se(S[f"{p}|none|-|{NOISE_REF}"]) for p in pols}
    order = sorted(pols, key=lambda p: stats[p][0])                 # meilleur en haut
    means = [stats[p][0] for p in order]
    ses = [stats[p][1] for p in order]

    fig, ax = plt.subplots()
    ax.barh(order, means, xerr=ses, capsize=4, color=[COLORS[p] for p in order])
    for y, (m, s) in enumerate(zip(means, ses)):
        ax.text(m + s + 0.4, y, euros(m), va="center")
    ax.set_xlim(0, max(m + s for m, s in zip(means, ses)) * 1.15)
    ax.set_xlabel("profit net moyen J (€ / épisode)")
    ax.set_title(f"Profit net moyen ({episode_label(d)}, sans contrat, erreur de départ {NOISE_REF} min)")
    fig.tight_layout(); fig.savefig(out); plt.close(fig)


def fig_noise(d: dict, out: Path):
    """J moyen selon l'écart-type de l'erreur sur le départ annoncé."""
    S, m = d["summary"], d["meta"]
    noises = m["noises"]
    fig, ax = plt.subplots()
    for p in m["policies"]:
        stats = [mean_se(S[f"{p}|none|-|{n}"]) for n in noises]
        y, e = zip(*stats)
        if p in m.get("none_only", []):                             # l'oracle connaît les vrais départs
            ax.axhline(np.mean(y), ls="--", color=COLORS[p], label=f"{p} (clairvoyant)")
        else:
            ax.errorbar(noises, y, yerr=e, marker="o", capsize=4, lw=2, color=COLORS[p], label=p)
    ax.set_xticks(noises)
    ax.set_xlabel("écart-type de l'erreur sur le départ annoncé (min)")
    ax.set_ylabel("J moyen (€ / épisode)")
    ax.set_title("Robustesse aux départs mal annoncés")
    ax.legend(ncol=4, frameon=False, loc="lower left")
    fig.tight_layout(); fig.savefig(out); plt.close(fig)


def fig_contract(d: dict, out: Path):
    """Gain apparié du contrat J(offre) − J(aucune offre) selon le rabais δ."""
    S, m = d["summary"], d["meta"]
    discounts = m["discounts"]
    xs = [100 * x for x in discounts]
    fig, ax = plt.subplots(figsize=(10, 6.5))
    ax.axhline(0, color="black", lw=0.8)
    for p in m["policies"]:
        if p in m.get("none_only", []):
            continue
        base = np.array([r["J"] for r in S[f"{p}|none|-|{NOISE_REF}"]])
        stats = []
        for delta in discounts:
            J = np.array([r["J"] for r in S[f"{p}|all|{delta:.2f}|{NOISE_REF}"]])
            # export_web ne joue les rabais secondaires que sur les premiers épisodes (même ordre, mêmes graines) :
            # on apparie donc sur les len(J) premiers épisodes de la base.
            stats.append(mean_se([{"J": g} for g in J - base[:len(J)]]))
        y, e = zip(*stats)
        ax.errorbar(xs, y, yerr=e, marker="o", capsize=4, lw=2, color=COLORS[p], label=f"{p} (offre à tous)")

        for mode, marker, label in (("rule26", "D", "règle 26"), ("learned", "*", "offres apprises")):
            key = f"{p}|{mode}|{m['discount']:.2f}|{NOISE_REF}"       # offres sélectionnées
            if key in S:
                J = np.array([r["J"] for r in S[key]])
                g, s = mean_se([{"J": v} for v in J - base[:len(J)]])
                ax.errorbar([100 * m["discount"]], [g], yerr=[s], marker=marker, ms=9 if marker == "D" else 14,
                            capsize=4, ls="none", color=COLORS[p], mec="black", label=f"{p} ({label})")
    ax.set_xticks(xs)
    ax.set_xlabel("rabais δ (%)")
    ax.set_ylabel("gain du contrat (€ / épisode)")
    ax.set_title("Le contrat flexible rapporte-t-il ? J(offre) − J(aucune offre)")
    ax.legend(ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8)
    fig.tight_layout(); fig.savefig(out); plt.close(fig)


def fig_wear(d: dict, out: Path):
    """Coût d'usure de la batterie (κ|e|) selon l'offre de contrat, avec l'énergie V2G qui l'explique."""
    S, m = d["summary"], d["meta"]
    modes = [("none", "-", "aucune offre", "#94a3b8"),
             ("all", f"{m['discount']:.2f}", "offre à tous", "#b8620f"),
             ("rule26", f"{m['discount']:.2f}", "si rentable (règle 26)", "#7c3aed"),
             ("learned", f"{m['discount']:.2f}", "offres choisies par l'agent", "#0b7f86")]
    pols = [p for p in m["policies"] if p not in m.get("none_only", [])]
    width = 0.8 / len(modes)
    fig, ax = plt.subplots()
    for k, (offer, disc, label, color) in enumerate(modes):
        xs, ys, es, v2g = [], [], [], []
        for i, p in enumerate(pols):
            rows = S.get(f"{p}|{offer}|{disc}|{NOISE_REF}")
            if not rows:
                continue
            w, e = mean_se(rows, "wear")
            xs.append(i + (k - (len(modes) - 1) / 2) * width); ys.append(w); es.append(e)
            v2g.append(mean_se(rows, "v2g_kwh")[0])
        bars = ax.bar(xs, ys, width, yerr=es, capsize=3, color=color, label=label)
        for b, v, e in zip(bars, v2g, es):                            # énergie V2G au-dessus de chaque barre
            if v >= 0.5:
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + e + 0.15, f"{v:.0f} kWh\nV2G",
                        ha="center", va="bottom", fontsize=8, color=color)
    ax.set_xticks(range(len(pols)), pols)
    ax.set_ylabel("coût d'usure κ·|e| (€ / épisode)")
    ax.set_title(f"Usure de la batterie selon le contrat (κ = {m['battery_wear']:.2f} €/kWh, "
                 f"rabais {100 * m['discount']:.0f} %, erreur {NOISE_REF} min)")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.15)
    ax.legend(frameon=False, loc="upper left", ncol=4, fontsize=9)
    fig.tight_layout(); fig.savefig(out); plt.close(fig)


ABLATIONS = [("no_v2g", "all", "Sans V2G\n(offre à tous)"),
             ("full_guarantee", "all", "Garantie complète ρ = 1\n(offre à tous)"),
             ("no_departure_noise", "none", "Départ annoncé exact\n(aucune offre)")]


def fig_ablation(d: dict, out: Path):
    """ΔJ apparié (variante − référence) pour chaque ablation et chaque politique, avec erreur standard."""
    from ablations import analyze                                  # même calcul que analysis.csv
    rows = {(r["policy"], r["variant"], r["offer"]): r for r in analyze(d)}
    pols = [p for p in d["meta"]["policies"] if p not in d["meta"].get("none_only", [])]
    fig, axes = plt.subplots(1, len(ABLATIONS), figsize=(12, 4.8), sharey=True)
    for ax, (variant, offer, title) in zip(axes, ABLATIONS):
        ys, es = [], []
        for p in pols:
            r = rows.get((p, variant, offer))
            ys.append(r["delta_J"] if r else np.nan)
            es.append(r["se_delta_J"] or 0.0 if r else 0.0)
        y = np.arange(len(pols))
        ax.barh(y, ys, xerr=es, capsize=3, color=[COLORS[p] for p in pols])
        ax.axvline(0, color="black", lw=0.8)
        for k, (v, e) in enumerate(zip(ys, es)):
            if np.isfinite(v):
                v = 0.0 if abs(v) < 0.05 else v                    # évite l'affichage « -0,0 »
                ax.text(v + (e + 0.8) * (1 if v >= 0 else -1), k, f"{v:+.1f}".replace(".", ","),
                        va="center", ha="left" if v >= 0 else "right", fontsize=9)
        lim = max(abs(v) + e for v, e in zip(ys, es) if np.isfinite(v)) * 1.35 + 1
        ax.set_xlim(-lim, lim)
        ax.set_title(title, fontsize=11, loc="center")
        ax.set_xlabel("ΔJ (€ / épisode)")
    axes[0].set_yticks(range(len(pols)), pols)
    axes[0].invert_yaxis()
    fig.suptitle(f"Ablations : variante − référence, épisodes appariés, erreur {NOISE_REF} min "
                 f"(référence au bruit 0 pour le départ exact)", fontweight="bold", x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(out); plt.close(fig)


def fig_learning(d: dict, out: Path):
    """Courbes d'apprentissage de PPO et PPO-horizon (moyenne glissante sur 50 épisodes)."""
    fig, ax = plt.subplots()
    for key, name in (("learning", "PPO"), ("learning_h", "PPO-horizon")):
        if d.get(key):
            ax.plot(d[key]["steps"], d[key]["J_mean50"], lw=1.8, color=COLORS[name], label=name)
    ax.set_xlabel(f"pas d'entraînement (1 épisode = {d['meta']['T']} pas)")
    ax.set_ylabel("J par épisode (€, moyenne glissante 50)")
    ax.set_title("Apprentissage des agents PPO")
    if d.get("learning") or d.get("learning_h"):
        ax.legend(frameon=False, loc="lower right")
    else:
        ax.text(.5, .5, "Aucun modèle PPO dans cette campagne", transform=ax.transAxes, ha="center")
    fig.tight_layout(); fig.savefig(out); plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=ROOT / "web" / "data" / "results.js")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "web" / "static" / "images")
    args = parser.parse_args(argv)

    d = load_results(args.results)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, fn in (("res_profit.png", fig_profit), ("res_noise.png", fig_noise),
                     ("res_contract.png", fig_contract), ("res_wear.png", fig_wear),
                     ("res_ablation.png", fig_ablation),
                     ("res_learning.png", fig_learning)):
        fn(d, args.out_dir / name)
        print("écrit", args.out_dir / name)


if __name__ == "__main__":
    main()
