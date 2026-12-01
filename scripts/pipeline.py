"""Une commande : modèles -> simulations -> ablations -> analyse -> site local."""
from __future__ import annotations
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import html
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def select_model(prefix, config, drivers):
    """Ne mélange pas modèles historiques, scénarios ou paramètres conducteurs."""
    import yaml
    candidates = []
    for directory in (ROOT / "results/models").glob(f"{prefix}_v2_{config.stem}_*_seed*"):
        try:
            meta = json.loads((directory / "metadata.json").read_text())
            if (directory / "model.zip").is_file() and meta["model_convention"] == "flexpark-corrected-v2" \
                    and yaml.safe_load(meta["config_yaml"]) == yaml.safe_load(config.read_text()) \
                    and yaml.safe_load(meta["drivers_yaml"]) == yaml.safe_load(drivers.read_text()):
                candidates.append((meta["actual_timesteps"], directory.name, directory))
        except (OSError, KeyError, ValueError):
            continue
    return max(candidates)[2] if candidates else None


def write_analysis(data, directory):
    from ablations import analyze
    rows = analyze(data)
    with (directory / "analysis.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["policy", "variant", "offer", "n", "delta_J", "se_delta_J"])
        writer.writeheader()
        writer.writerows(rows)
    body = []
    for row in rows:
        se = f'{row["se_delta_J"]:.3f}' if row["se_delta_J"] is not None else "non estimable"
        body.append('<tr>' + ''.join(f'<td>{html.escape(str(x))}</td>' for x in
                    [row["policy"], row["variant"], row["offer"], row["n"], f'{row["delta_J"]:+.3f}', se]) + '</tr>')
    (directory / "analysis.html").write_text('''<!doctype html><html lang="fr"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<script src="../static/js/theme.js"></script><link rel="stylesheet" href="../static/css/theme.css">
<title>FlexPark - Analyse et ablations</title><style>body{font:16px system-ui;max-width:1100px;margin:40px auto;padding:20px;background:var(--theme-surface);color:var(--theme-text)}a{color:var(--theme-link)}table{border-collapse:collapse;width:100%}td,th{padding:9px;border-bottom:1px solid var(--theme-line);text-align:left}th{background:var(--theme-tint)}</style>
<div class="page-tools"><a href="../index.html">Retour au projet</a><button type="button" class="theme-toggle" data-theme-toggle aria-pressed="false" hidden>Mode sombre</button></div><h1>Analyse et ablations</h1>
<p>Différences appariées sur les mêmes graines et dates. ΔJ = variante - référence (€/épisode).
SE = erreur standard de la différence ; un seul épisode ne permet pas de l'estimer.</p>
<p>offer_* : référence sans offre. Autres ablations : même politique et même offre, configuration nominale.
no_v2g : décharge interdite ; full_guarantee : garantie 100 % ; no_departure_noise : écart-type nul, biais inchangé.
PPO reste figé : ces expériences mesurent sa sensibilité, sans réentraînement.</p>
<p>Règle 26 : proposer si V estimée &gt; δ π E_req. La rentabilité réalisée n'est pas garantie.
La garantie complète modifie aussi l'acceptation des conducteurs selon le modèle du projet.</p>
<a href="analysis.csv" download>Télécharger le tableau CSV</a><table><thead><tr><th>Politique</th><th>Variante</th><th>Offre</th><th>n</th><th>ΔJ (€)</th><th>SE (€)</th></tr></thead><tbody>'''
        + ''.join(body) + '</tbody></table></html>', encoding="utf-8")
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/public_10.yaml")
    parser.add_argument("--drivers", type=Path, default=ROOT / "configs/drivers.yaml")
    parser.add_argument("--days", type=int, default=28)
    parser.add_argument("--anim-days", type=int, default=7)
    parser.add_argument("--start", default="2023-03-06")
    parser.add_argument("--ablations", nargs="*", choices=["no_v2g", "full_guarantee"], default=["no_v2g", "full_guarantee"])
    parser.add_argument("--baselines-only", action="store_true")
    parser.add_argument("--train", action="store_true", help="entraîner les deux PPO avant les expériences")
    parser.add_argument("--timesteps", type=int, default=700000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if args.days < 1 or args.anim_days < 1 or args.timesteps < 1:
        parser.error("days, anim-days et timesteps doivent être positifs")
    if args.train and args.baselines_only:
        parser.error("--train incompatible avec --baselines-only")
    args.config, args.drivers = args.config.resolve(), args.drivers.resolve()
    # Verrou inter-processus : deux campagnes ne peuvent pas publier simultanément.
    import fcntl
    root = ROOT / "results/pipeline"
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("Un pipeline est déjà actif")
        models = []
        if not args.baselines_only:
            for script, prefix in [("train.py", "ppo_sb3"), ("train_horizon.py", "ppo_h")]:
                model = select_model(prefix, args.config, args.drivers)
                if args.train or model is None:
                    print(f"Entraînement {prefix} ({args.timesteps} pas)", flush=True)
                    subprocess.run([sys.executable, str(ROOT / "scripts" / script), "--config", str(args.config),
                                    "--drivers", str(args.drivers), "--timesteps", str(args.timesteps),
                                    "--seed", str(args.seed), "--eval-episodes", str(min(args.days, 3))], cwd=ROOT, check=True)
                    model = ROOT / "results/models" / f"{prefix}_v2_{args.config.stem}_{args.timesteps}_seed{args.seed}"
                models.append(model)
        print("Modèles :", [str(p.relative_to(ROOT)) for p in models], flush=True)
        from export_price_stress import write_price_stress
        from export_web import main as export
        from make_figures import load_results, main as figures
        with tempfile.TemporaryDirectory(prefix="staging-", dir=root) as temp:
            stage = Path(temp)
            data_dir, images = stage / "data", stage / "images"
            data_dir.mkdir()
            command = ["--config", str(args.config), "--drivers", str(args.drivers), "--days", str(args.days),
                       "--anim-days", str(args.anim_days), "--start", args.start, "--out", str(data_dir / "results.js"),
                       "--ablations", *args.ablations]
            if models:
                command += ["--model", str(models[0]), "--model-horizon", str(models[1])]
            export(command)
            data = load_results(data_dir / "results.js")
            write_price_stress(data, data_dir / "price-stress.js", *models)
            write_analysis(data, data_dir)
            figures(["--results", str(data_dir / "results.js"), "--out-dir", str(images)])
            manifest = {"completed_utc": datetime.now(timezone.utc).isoformat(),
                        "config": str(args.config), "days": args.days, "ablations": args.ablations,
                        "models": [str(p) for p in models], "checks": data["checks"],
                        "source_sha256": data["meta"]["source_sha256"],
                        "results_sha256": hashlib.sha256((data_dir / "results.js").read_bytes()).hexdigest()}
            (data_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            # Tous les calculs et contrôles doivent réussir avant de remplacer les fichiers web.
            for source, destination in [(data_dir, ROOT / "web/data"), (images, ROOT / "web/static/images")]:
                destination.mkdir(parents=True, exist_ok=True)
                for path in source.iterdir():
                    target = destination / path.name
                    temporary = target.with_suffix(target.suffix + ".tmp")
                    shutil.copy2(path, temporary)
                    os.replace(temporary, target)
        print("Terminé : web/index.html ; analyse : web/data/analysis.html", flush=True)


if __name__ == "__main__":
    main()
