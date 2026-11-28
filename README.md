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
python -m pytest tests/ -q          # exécute les tests unitaires, intégration et régressions de l’audit
```

L'avertissement `pkg_resources is deprecated` vient d'EV2Gym et peut être ignoré.

**VS Code :** `Ctrl+Shift+P` → `Python: Select Interpreter` → `~/anaconda3/envs/flexpark`. Sinon, l'éditeur signale des imports introuvables et les tests lancés depuis l'éditeur échouent.

---

## 2. Lancer le projet

Toutes les commandes se lancent depuis le dossier `flexpark/`, avec l'environnement activé (`conda activate flexpark`).



python scripts/train_horizon.py --config configs/public_10.yaml --timesteps 700000          # ~30 min

python scripts/evaluate_methods.py --config configs/public_10.yaml --episodes 30 \
    --ppo results/models/ppo_sb3_public_10_700000_seed0 \
    --ppo-horizon results/models/ppo_h_public_10_700000_seed0                               # ~3 min

python scripts/evaluate_methods.py --config configs/public_10.yaml --episodes 30 --offer all \
    --ppo results/models/ppo_sb3_public_10_700000_seed0 \
    --ppo-horizon results/models/ppo_h_public_10_700000_seed0



### Comparer les heuristiques

```bash
python scripts/evaluate.py --config configs/public_10.yaml --episodes 30 --out results/heuristics_public.json
```

Les heuristiques sont AFAP, AFAP-cible et ALAP (celles d'EV2Gym), ainsi que PriceAware, chacune avec ou sans offre de contrat. Elles jouent toutes **les mêmes journées** (graines 0 à n−1). Le script affiche un tableau du profit net J par épisode de 28 h (en €) et écrit le détail par journée dans le fichier `--out`. Comptez environ 1 min pour 30 journées.

| Option | Défaut | Rôle |
|---|---|---|
| `--config` | `configs/workplace_10.yaml` | site simulé (`public_10.yaml` = parking public) |
| `--drivers` | `configs/drivers.yaml` | contrat et modèle conducteur |
| `--episodes` | 10 | nombre de journées |
| `--out` | `results/heuristics.json` | fichier de résultats |

### Entraîner l'agent PPO

```bash
python scripts/train.py --config configs/public_10.yaml --timesteps 300000
```

L'entraînement utilise le PPO de Stable-Baselines3, avec la récompense r_t − λ·U_t. Un épisode de 28 heures compte 112 pas : 300 000 pas représentent environ 2 700 épisodes, soit environ 13 min sur CPU. À la fin, le script évalue l'agent face aux heuristiques, sur les mêmes journées.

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

### Le site web interactif (`web/`)

Une page qui **rejoue les vraies simulations** : horloge, lecture pas à pas, véhicules qui arrivent et repartent sur les 10 bornes (énergie, garantie, puissance, contrat), transformateur, journal ; une voiture cliquée est suivie (sa courbe et son bilan). On choisit la politique, celle à laquelle la comparer, l'offre de contrat, l'erreur sur le départ annoncé et le jour, et on voit le profit par épisode et par lots d’épisodes indépendants.

```bash
# 1. exporter les simulations (28 jours consécutifs, ~6 à 10 min) → web/data/results.js
python scripts/export_web.py --model results/models/ppo_sb3_public_10_700000_seed0

# 2. regarder la page en local
xdg-open web/index.html
```

Options de l'export : `--start 2023-03-06` (premier jour), `--days 28` (bilan par épisode ou lot, sans interprétation calendaire continue), `--anim-days 7` (jours rejouables pas à pas).

Publication : le workflow `.github/workflows/pages.yml` publie `web/` sur GitHub Pages à chaque push sur `main`. Il faut l'activer une seule fois dans Settings → Pages → Source : « GitHub Actions ». Penser à commiter `web/data/results.js`.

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
├── EV2Gym-main/            simulateur EV2Gym (copie locale avec correctifs documentés dans le rapport de correction)
├── configs/
│   ├── workplace_10.yaml   parking d'entreprise, 10 bornes
│   ├── public_10.yaml      parking public, 10 bornes
│   ├── workplace_50.yaml   scénario 50 bornes / transformateur 200 kW
│   └── drivers.yaml        contrat (δ, ρ), modèle d'acceptation, bruit sur le départ
├── flexpark/
│   ├── envir/              l'environnement
│   │   ├── contracts.py
│   │   ├── drivers.py
│   │   ├── safety.py
│   │   ├── observation.py
│   │   └── flexpark_env.py
│   ├── agents/           
│   │   ├── networks.py
│   │   ├── ppo_lagrangian.py
│   │   └── imitation.py
│   └── baselines/
│       ├── heuristics.py
│       ├── mpc.py         
│       └── oracle_milp.py  
├── scripts/
│   ├── evaluate.py
│   ├── train.py
│   └── ablations.py        (à venir)
├── tests/                  tests unitaires et de régression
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
| `safety.py` | La projection de sécurité : pas de V2G sans contrat, limitation et compensation réseau avec mesure des violations résiduelles |
| `observation.py` | Ce que l'agent voit à chaque pas : 3 nombres globaux + 5 par prise |
| `flexpark_env.py` | L'assemblage : contrats à l'arrivée, sécurité, récompense r_t, coût U_t, journal d'événements |

### `flexpark/baselines/` : les méthodes de comparaison

| Fichier | Rôle |
|---|---|
| `heuristics.py` | Les heuristiques d'EV2Gym (AFAP, AFAP-cible, ALAP), via un adaptateur, et PriceAware (charge quand c'est bon marché, fait du V2G quand c'est cher) |
| `mpc.py` | Contrôle prédictif PL/MILP avec HiGHS |
| `oracle_milp.py` | Contrôleur clairvoyant HiGHS, avec modèle approximatif (pas une borne certifiée) |



## En résumé

```
configs  →  envir (le monde) + baselines (les concurrents) + agent PPO
         →  scripts/evaluate.py et scripts/train.py (lancer)
         →  results/ et notebooks/ (analyser)
```


## Corrections de l’audit (version v2)

Les prix négatifs sont conservés ; les engagements sont liquidés au dernier pas ;
le V2G dans le planificateur utilise un MILP exclusif charge/décharge. Les rendements
et arrondis internes d’EV2Gym, ses graines réseau et sa métrique de surcharge ont
été corrigés. Les charges fixes excessives déclenchent une compensation simulée
avant exécution ; `info["network_violation_kw"]` rapporte une violation résiduelle
si les ressources ne suffisent pas. La convention comptable reste celle d’EV2Gym
(énergie batterie), sans compteur AC séparé pour les pertes.

Les anciens résultats et modèles sont conservés comme archives. Les modèles
restent chargeables, mais doivent être réentraînés et évalués avec les nouvelles
conventions ; les chiffres historiques ne démontrent pas leurs performances v2.
Les nouveaux entraînements utilisent `gamma=1.0` par défaut, réglable avec `--gamma`.
Ils enregistrent leurs métadonnées et portent `v2` dans leur nom.

```bash
python scripts/train.py --config configs/public_10.yaml --timesteps 700000
python scripts/train_horizon.py --config configs/public_10.yaml --timesteps 700000
python scripts/evaluate_methods.py --config configs/public_10.yaml --offer learned \
  --ppo results/models/ppo_sb3_v2_public_10_700000_seed0 \
  --ppo-horizon results/models/ppo_h_v2_public_10_700000_seed0
```

`--offer learned` conserve les décisions d’offre PPO et affiche des baselines
aucune/toutes séparées. Les modes `none` et `all` restent des ablations avec offre
imposée. Les observations restent partielles : l’horizon de prix n’implique pas
que PPO reçoit toutes les informations physiques du MPC. Le filtre économique
(26) et le PPO-Lagrangien restent des extensions scientifiques, pas des fonctions
implémentées. Un MLP à dix ports ne se transfère pas directement à cinquante.

L’export web espace les débuts d’épisodes d’un nombre entier de jours suffisant
pour éviter le chevauchement (deux jours pour 28 h). Les lots de 7 ou 28 épisodes
ne sont pas des semaines ou mois continus. L’interface reconnaît les anciennes
archives et propose les offres apprises lorsque le nouvel export les contient.
Installer la copie locale corrigée d’EV2Gym via `requirements.txt`, pas une autre
version de PyPI. Le PL/MILP FlexPark utilise SciPy/HiGHS sans licence Gurobi.
