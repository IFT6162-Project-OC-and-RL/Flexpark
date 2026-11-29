# FlexPark

**Apprentissage par renforcement contraint pour l'achat et l'exploitation de la flexibilité V2G**

Un opérateur de parking doit-il proposer un rabais aux conducteurs en échange du droit d'utiliser leur batterie (V2G) ? Et à qui ? FlexPark étend le simulateur [EV2Gym](https://github.com/StavrosOrf/EV2Gym) en plaçant le conducteur au centre : il accepte ou refuse un contrat, et annonce une heure de départ imprécise.

---

## 1. Installation

Prérequis : [conda](https://docs.conda.io) et environ 3 Go d'espace disque (PyTorch en prend la majeure partie).

```bash
# depuis le dossier flexpark/
conda create -n flexpark python=3.12 -y
conda activate flexpark
pip install -r requirements.txt
```

`requirements.txt` installe aussi, en mode éditable :
- `EV2Gym-main/` : la copie locale d'EV2Gym, plus récente que la version de pip ;
- le projet lui-même (`-e .`), pour que les scripts et notebooks trouvent le paquet `flexpark`.

Vérification :

```bash
python -m pytest tests/ -q          # doit afficher 63 passed
```

L'avertissement `pkg_resources is deprecated` vient d'EV2Gym et peut être ignoré.

**VS Code :** `Ctrl+Shift+P` → `Python: Select Interpreter` → `~/anaconda3/envs/flexpark`. Sinon, l'éditeur signale des imports introuvables et les tests lancés depuis l'éditeur échouent.

---

## 2. Lancer le projet

Toutes les commandes se lancent depuis le dossier `flexpark/`, avec l'environnement activé (`conda activate flexpark`).

### Comparer les heuristiques

```bash
python scripts/evaluate.py --config configs/public_10.yaml --episodes 30 --out results/heuristics_public.json
```

Les heuristiques sont AFAP, AFAP-cible et ALAP (celles d'EV2Gym), ainsi que PriceAware, chacune avec ou sans offre de contrat. Elles jouent toutes **les mêmes journées** (graines 0 à n−1). Le script affiche un tableau du profit net J par jour (en €) et écrit le détail par journée dans le fichier `--out`. Comptez environ 1 min pour 30 journées.

| Option | Défaut | Rôle |
|---|---|---|
| `--config` | `configs/workplace_10.yaml` | site simulé (`public_10.yaml` = parking public) |
| `--drivers` | `configs/drivers.yaml` | contrat et modèle conducteur |
| `--episodes` | 10 | nombre de journées |
| `--out` | `results/heuristics.json` | fichier de résultats |

### Comparer le MPC avec contrats

```bash
python scripts/evaluate.py --config configs/workplace_10.yaml --mpc --episodes 100 --seed-start 1000 --out results/mpc_workplace.json
```

Le MPC replanifie la recharge et la décharge à chaque pas selon les prix, les limites du site et l'incertitude sur les départs. Il évalue aussi la valeur d'une offre de contrat à l'arrivée. Le notebook [mpc_results.ipynb](notebooks/mpc_results.ipynb) présente le profit, la satisfaction au départ et une comparaison à graines identiques avec le MPC économique d'EV2Gym (`--ev2gym-mpc-only`, avec Gurobi).

### Lancer la démonstration pour une présentation

```bash
python scripts/serve_webapp.py
```

Ouvrir [la démonstration locale](http://127.0.0.1:8765) avec l'environnement FlexPark activé. L'application lance une journée publique avec la graine 3069. On peut changer de site, de graine et d'incertitude sur les départs, comparer les contrôleurs et rejouer la journée pas à pas. Le code Python de chaque contrôleur apparaît sous les résultats.

La démonstration utilise les fichiers locaux et fonctionne hors ligne. Les options Q-learning chargent les poids de `results/soft_q/`, produits par `python scripts/train_soft_q.py`. Le MPC d'EV2Gym requiert une licence Gurobi active. Le serveur recherche `gurobipy` dans l'environnement Python, puis dans `results/benchmark-deps/` si ce dossier existe. Utiliser `--port 8766` si le port par défaut est occupé.

### Apprendre à choisir les réglages du MPC

```bash
python scripts/train_soft_q.py
```

Le Q-learning ajusté apprend à choisir chaque heure la marge sur le départ annoncé et la règle d'offre. Le MPC calcule les puissances à chaque pas. L'entraînement compare la mise à jour de Bellman régularisée par l'entropie à son équivalent sans entropie. Il sélectionne la température sur des journées de validation et évalue les modèles sur des graines distinctes. Les poids et les résultats sont enregistrés dans `results/soft_q/`. Le notebook [soft_q_results.ipynb](notebooks/soft_q_results.ipynb) présente la comparaison.

### Entraîner l'agent PPO

```bash
python scripts/train.py --config configs/public_10.yaml --timesteps 300000
```

L'entraînement utilise le PPO de Stable-Baselines3, avec la récompense r_t − λ·U_t. Une journée compte 112 pas : 300 000 pas représentent environ 2 700 journées, soit environ 13 min sur CPU. À la fin, le script évalue l'agent face aux heuristiques, sur les mêmes journées.

Tout est enregistré dans `results/models/ppo_sb3_<config>_<pas>_seed<graine>/` :

| Fichier | Contenu |
|---|---|
| `model.zip` | le modèle entraîné (rechargeable avec `PPO.load`) |
| `monitor.monitor.csv` | la récompense de chaque journée d'entraînement (courbe d'apprentissage) |
| `evaluation.json` | la comparaison finale avec les heuristiques |
| `*.yaml` | les configs utilisées, pour pouvoir reproduire l'entraînement |

| Option | Défaut | Rôle |
|---|---|---|
| `--config` | `configs/workplace_10.yaml` | site simulé |
| `--timesteps` | 50 000 | pas d'entraînement (50 000 = test rapide ; au moins 300 000 pour un résultat) |
| `--eval-episodes` | 10 | journées de l'évaluation finale |
| `--seed` | 0 | graine de PPO |

### Voir les résultats dans le notebook

```bash
python -m ipykernel install --user --name flexpark --display-name "FlexPark"   # une seule fois
jupyter notebook notebooks/resultats_entrainement.ipynb                      # ou l'ouvrir dans VS Code
```

Choisir le noyau **FlexPark**. Le notebook affiche :
1. la courbe d'apprentissage (on peut la relancer **pendant** l'entraînement pour la voir avancer) ;
2. l'évaluation finale ;
3. la comparaison journée par journée avec PriceAware ;
4. une journée jouée par l'agent : prix, puissance du transformateur, VE branchés et bilan de chaque départ.

Il lit `results/heuristics_public.json` : lancer d'abord `evaluate.py` sur `public_10.yaml` (voir plus haut).

### Utiliser l'environnement dans son propre code

```python
from flexpark.envir.flexpark_env import FlexParkEnv
from flexpark.baselines.heuristics import PriceAware

env = FlexParkEnv("configs/public_10.yaml", "configs/drivers.yaml")
policy = PriceAware(offer="all")
obs, info = env.reset(seed=0)
done = False
while not done:
    obs, reward, done, truncated, info = env.step(policy.act(env))
    for e in info["events"]:            # arrivées, contrats, départs (avec le bilan du VE)
        print(e)
env.close()
```

---

## 3. Structure du projet

```
flexpark/
├── README.md
├── requirements.txt
├── pyproject.toml          rend le paquet `flexpark` installable (pip install -e .)
├── EV2Gym-main/            simulateur EV2Gym (copie locale, non modifiée)
├── configs/
│   ├── workplace_10.yaml   parking d'entreprise, 10 bornes
│   ├── public_10.yaml      parking public, 10 bornes
│   ├── workplace_50.yaml   test de généralisation, 50 bornes (à venir)
│   └── drivers.yaml        contrat (δ, ρ), modèle d'acceptation, bruit sur le départ
├── flexpark/
│   ├── envir/              l'environnement
│   │   ├── contracts.py
│   │   ├── drivers.py
│   │   ├── safety.py
│   │   ├── observation.py
│   │   └── flexpark_env.py
│   ├── agents/             l'agent RL (à venir)
│   │   ├── networks.py
│   │   ├── ppo_lagrangian.py
│   │   └── imitation.py
│   └── baselines/
│       ├── heuristics.py
│       ├── mpc.py          contrôle prédictif avec contrats
│       └── oracle_milp.py  (à venir)
├── scripts/
│   ├── evaluate.py
│   ├── train.py
│   └── ablations.py        (à venir)
├── tests/                  63 tests
├── notebooks/
│   └── resultats_entrainement.ipynb
├── results/                sorties des scripts
└── docs/
```

### `configs/` : les réglages

Ce sont des fichiers texte qui décrivent les expériences sans toucher au code. Pour changer une expérience, on change un fichier ici.

| Fichier | Contenu |
|---|---|
| `workplace_10.yaml` | Cas V2G de l'article EV2Gym, réduit à 10 bornes, transformateur de 40 kW ; section `flexpark` : prix π, usure κ, pénalité λ |
| `public_10.yaml` | Identique, en scénario public (arrivées toute la journée, week-ends inclus) |
| `drivers.yaml` | Contrat flexible (rabais δ = 15 %, garantie ρ = 80 %), coefficients du logit d'acceptation, bruit sur le départ annoncé |

### `flexpark/envir/` : l'environnement

C'est le monde simulé, construit **autour** d'EV2Gym sans modifier son code (wrapper).

| Fichier | Rôle |
|---|---|
| `contracts.py` | Les contrats c0 (par défaut) et c (flexible), l'énergie garantie E* |
| `drivers.py` | La réaction des conducteurs : acceptation du contrat (logit), départ annoncé bruité |
| `safety.py` | La projection de sécurité : pas de V2G sans contrat, jamais de surcharge du transformateur |
| `observation.py` | Ce que l'agent voit à chaque pas : 3 nombres globaux + 5 par prise |
| `flexpark_env.py` | L'assemblage : contrats à l'arrivée, sécurité, récompense r_t, coût U_t, journal d'événements |

### `flexpark/baselines/` : les méthodes de comparaison

| Fichier | Rôle |
|---|---|
| `heuristics.py` | Les heuristiques d'EV2Gym (AFAP, AFAP-cible, ALAP), via un adaptateur, et PriceAware (charge quand c'est bon marché, fait du V2G quand c'est cher) |
| `mpc.py` | Contrôle prédictif avec offres de contrat et départs incertains |
| `oracle_milp.py` | Solution parfaite avec Gurobi, qui connaît l'avenir (à venir) |

### `flexpark/agents/` : l'agent RL (à venir)

Pour l'instant, l'agent est le PPO de Stable-Baselines3 (`scripts/train.py`). Ce dossier accueillera le PPO-Lagrangien, où la pénalité λ est apprise au lieu d'être fixée.

### `tests/` : les vérifications automatiques

| Fichier | Vérifie |
|---|---|
| `test_contracts.py`, `test_drivers.py` | les contrats, l'acceptation, le départ annoncé |
| `test_safety.py` | la projection : jamais de surcharge, jamais de V2G sans contrat |
| `test_flexpark_env.py` | la construction de l'environnement |
| `test_reward.py` | sur de vraies journées : la récompense est la somme de ses termes, les bilans par VE sont cohérents, deux politiques voient les mêmes conducteurs |

---

## En résumé

```
configs  →  envir (le monde) + baselines (les concurrents) + agent PPO
         →  scripts/evaluate.py et scripts/train.py (lancer)
         →  results/ et notebooks/ (analyser)
```
