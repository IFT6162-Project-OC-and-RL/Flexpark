# FlexPark

**Apprentissage par renforcement contraint pour l'achat et l'exploitation de la flexibilité V2G**

Ce README décrit l'organisation du projet.

## Structure du projet

```
flexpark/
├── README.md
├── requirements.txt
├── configs/
│   ├── workplace_10.yaml
│   ├── workplace_50.yaml
│   └── drivers.yaml
├── flexpark/
│   ├── env/
│   │   ├── flexpark_env.py
│   │   ├── contracts.py
│   │   ├── drivers.py
│   │   ├── safety.py
│   │   └── observation.py
│   ├── agents/
│   │   ├── networks.py
│   │   ├── ppo_lagrangian.py
│   │   └── imitation.py
│   └── baselines/
│       ├── heuristics.py
│       ├── mpc.py
│       └── oracle_milp.py
├── scripts/
│   ├── train.py
│   ├── evaluate.py
│   └── ablations.py
├── tests/
│   ├── test_safety.py
│   └── test_reward.py
├── notebooks/
├── results/
└── docs/
```

## Rôle de chaque dossier

### `configs/` : les réglages

Ce sont des fichiers texte qui décrivent les expériences sans toucher au code : nombre de bornes, capacité du transformateur, rabais de 15 %, comportement des conducteurs. Pour changer une expérience, on change un fichier ici.

| Fichier | Contenu |
|---|---|
| `workplace_10.yaml` | Cas V2G de l'article EV2Gym (10 bornes) |
| `workplace_50.yaml` | Test de généralisation (50 bornes) |
| `drivers.yaml` | Rabais et paramètres du modèle conducteur |

### `flexpark/` : le cœur du projet

#### `env/` : l'environnement

C'est le monde simulé, construit sur EV2Gym. C'est là que se trouve la modélisation.

| Fichier | Rôle |
|---|---|
| `contracts.py` | Les contrats proposés au conducteur (par défaut ou flexible) |
| `drivers.py` | La réaction des conducteurs : acceptation du contrat, départ déclaré |
| `safety.py` | La protection contre les surcharges et les garanties non tenues |
| `observation.py` | Ce que l'agent voit à chaque instant |
| `flexpark_env.py` | L'assemblage de tout ça et le calcul de la récompense |

#### `agents/` : l'agent RL

C'est le « cerveau » qui apprend.

| Fichier | Rôle |
|---|---|
| `networks.py` | Le réseau de neurones |
| `ppo_lagrangian.py` | L'algorithme d'apprentissage |
| `imitation.py` | Le pré-entraînement en imitant le MPC |

#### `baselines/` : les méthodes de comparaison

Elles servent à montrer que l'agent fait mieux que les méthodes simples, et à mesurer à quelle distance il se trouve de l'optimum.

| Fichier | Rôle |
|---|---|
| `heuristics.py` | Stratégies simples, comme charger à fond dès l'arrivée |
| `mpc.py` | Contrôle prédictif (MPC) |
| `oracle_milp.py` | Solution parfaite avec Gurobi, qui connaît l'avenir |

### `scripts/` : les commandes à lancer

| Fichier | Rôle |
|---|---|
| `train.py` | Entraîne l'agent |
| `evaluate.py` | Compare toutes les méthodes |
| `ablations.py` | Retire un morceau à la fois pour voir ce qui compte vraiment |

### `tests/` : les vérifications automatiques

| Fichier | Rôle |
|---|---|
| `test_safety.py` | Vérifie qu'il n'y a jamais de surcharge |
| `test_reward.py` | Vérifie que la récompense a les bons signes |

### `notebooks/`, `results/`, `docs/` : les sorties

| Dossier | Contenu |
|---|---|
| `results/` | Les chiffres produits par les scripts |
| `notebooks/` | La transformation de ces chiffres en figures pour le rapport |
| `docs/` | La formulation mathématique en PDF |

## En résumé

```
configs  →  env (le monde) + agents (le cerveau) + baselines (les concurrents)
         →  scripts (lancer)
         →  results et notebooks (analyser)
```
