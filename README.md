# EV charging and vehicle-to-grid : FlexPark

**Buying and operating V2G flexibility in a public car park: reinforcement learning vs. optimal control**

Should a car-park operator offer drivers a discount in exchange for the right to use their battery (vehicle-to-grid, V2G)? If so, to whom? FlexPark extends the [EV2Gym](https://github.com/StavrosOrf/EV2Gym) simulator by putting the driver in the loop. When a driver arrives, they accept or refuse a flexibility contract, and they announce a departure time that may be wrong.

<p align="center">
  <a href="https://ift6162-project-oc-and-rl.github.io/Flexpark/"><b>🌐 Project page</b></a> ·
</p>

<p align="center">
  <img src="web/static/images/schema-anime.svg" alt="FlexPark: a transformer feeds 50 bidirectional chargers; arriving drivers accept or refuse the flexible contract" width="85%">
</p>

---

## 1. Problem

Each 15-minute step, the operator decides two things:
1. **Offer.** When an EV arrives, the operator chooses between the default contract **c0** (charge to target, no V2G) and the flexible contract **c**. Contract c gives a 15 % discount (δ = 0.15), guarantees only 80 % of the requested energy (ρ = 0.8) and allows V2G. The driver accepts with a logit probability (β0 = −0.5, β_discount = 1.0, β_risk = 0.2, about 50 % acceptance).
2. **Power.** The operator sets the charging or discharging power of every port, under a ±200 kW transformer limit.

<p align="center">
  <img src="proposol/image.png" alt="FlexPark decision problem: contract offer and charging power at each 15-minute step" width="85%">
</p>

---

## 2. Installation

Requirements: [conda](https://docs.conda.io) and about 3 GB of disk space (mostly PyTorch).

```bash
# from the flexpark/ folder
conda create -n flexpark python=3.12 -y
conda activate flexpark
pip install -r requirements.txt
```

`requirements.txt` also installs two packages in editable mode:
- `EV2Gym-main/`, the local, patched copy of EV2Gym. Use it instead of the PyPI release.
- the project itself (`-e .`), so scripts and notebooks can import `flexpark`.


Check the install:

```bash
python -m pytest tests/ -q
```

The `pkg_resources is deprecated` warning comes from EV2Gym and can be ignored.

**VS Code:** run `Ctrl+Shift+P` → `Python: Select Interpreter` → `~/anaconda3/envs/flexpark`.

---

## 3. Running the code

Run every command from the project root with `conda activate flexpark`.

### 3.1 Full pipeline (one command)

```bash
python scripts/pipeline.py --config configs/public_50.yaml --days 28 --anim-days 7 \
  2>&1 | tee results/pipeline/run.log
```

The pipeline runs these steps in order:
1. **Selects** the trained PPO and PPO-horizon models that match the config and driver files. It picks the longest-trained model, and breaks ties by directory name. With `--train`, it trains the models first.
2. **Simulates** every policy (AFAP, ALAP, PriceAware, MPC, Oracle, PPO, PPO-horizon). Each runs under each offer mode: `none`, `all`, `rule26`, and `learned` (PPO only). Each mode runs at departure noise 0, 30 and 60 min, over 28 independent episodes.
3. **Runs the ablations** `no_v2g` and `full_guarantee`.
4. **Computes** paired differences (same seed and date), with mean ± standard error.
5. **Regenerates** the figures and publishes the results to `web/`.

Work is done in a temporary folder. If a simulation or a check fails, the previous web results stay in place. Only one campaign can run at a time, enforced by a lock file.

Useful variants:

```bash
python scripts/pipeline.py --days 3 --anim-days 1                 # quick smoke test (10 chargers)
python scripts/pipeline.py --config configs/public_50.yaml --train --timesteps 700000 --seed 0
python scripts/pipeline.py --config configs/public_50.yaml --baselines-only   # no PPO
python scripts/pipeline.py --config configs/public_50.yaml --ablations no_v2g # one ablation only
python scripts/pipeline.py --config configs/public_50.yaml --ablations        # no physical ablation
```

**Expected run time on CPU at 50 chargers:**

| Step | Time |
|---|---|
| PPO training, 700k steps (~20 steps/s) | ~12–16 h |
| PPO-horizon training, 700k steps (~260 steps/s) | ~75 min |
| Simulations and ablations | ~3 h |


### 3.2 Training the agents separately

```bash
python scripts/train.py --config configs/public_50.yaml --drivers configs/drivers.yaml \
  --timesteps 700000 --seed 0 --eval-episodes 3 2>&1 | tee results/train_ppo.log
python scripts/train_horizon.py --config configs/public_50.yaml --drivers configs/drivers.yaml \
  --timesteps 700000 --seed 0 --eval-episodes 3 2>&1 | tee results/train_ppoh.log
```

Models are saved to `results/models/ppo_sb3_v2_<config>_<steps>_seed<k>/` and `results/models/ppo_h_v2_<config>_<steps>_seed<k>/`. Each folder holds `model.zip`, `metadata.json` and `evaluation.json`. The same seed and step count give the same model and overwrite its folder; use another `--seed` to train a new one.

PPO settings (Stable-Baselines3 2.x):
- Set in the code: `MlpPolicy`, `n_steps=1120`, `batch_size=112`, `lr=3e-4`, `gamma=1.0`.
- SB3 defaults: 10 epochs, GAE λ = 0.95, clip 0.2, a 2×64 tanh network.
- Reward: `r − λ·cost`, with no observation normalisation.

At 50 chargers, PPO sees 253 inputs and PPO-horizon sees 350 (PPO's inputs plus a price horizon). Both output 100 actions: one offer and one power per port.

### 3.3 Evaluating methods separately

```bash
python scripts/evaluate_methods.py --config configs/public_50.yaml --episodes 30 --offer learned \
  --ppo results/models/ppo_sb3_v2_public_50_700000_seed0 \
  --ppo-horizon results/models/ppo_h_v2_public_50_700000_seed0
python scripts/evaluate_methods.py --config configs/public_50.yaml --offer rule26   # baselines + rule 26
python scripts/make_figures.py                                                      # redraw web figures
```

The `--offer` options are `none`, `all`, `rule26` and `learned`. The MPC also takes `--horizon 48` (steps) and `--margin 2` (steps of safety before the declared departure). `export_web.py` and `evaluate.py` can also be used on their own for diagnosis.

### 3.4 Viewing the results

The published version is online at <https://ift6162-project-oc-and-rl.github.io/Flexpark/>. To view a local run, open `web/index.html` in a browser, or serve the folder:

```bash
python -m http.server 8000 --directory web
```

The site reads all its numbers from `web/data/results.js`, so it updates itself after each pipeline run. Publishing is local only: nothing is pushed to a remote automatically.

### 3.5 Using the environment in your own code

```python
from flexpark.envir.flexpark_env import FlexParkEnv
from flexpark.baselines.heuristics import PriceAware

env = FlexParkEnv("configs/public_50.yaml", "configs/drivers.yaml")
policy = PriceAware(offer="all")
obs, info = env.reset(seed=0)
done = False
while not done:
    obs, reward, done, truncated, info = env.step(policy.act(env))
    for e in info["events"]:            # arrivals, contracts, departures (with each EV's balance)
        print(e)
env.close()
```

---

## 4. Main results (public car park, 50 chargers, 28 paired episodes)

Mean net profit J (€ per episode) with no offer, at 30 min departure noise:

| Policy | J (€) | Share of Oracle |
|---|---:|---:|
| **MPC** (rolling MILP, horizon 12 h) | **149.69** | **99.4 %** |
| PriceAware | 141.53 | 94.0 % |
| AFAP | 141.09 | 93.7 % |
| PPO-horizon | 123.63 | 82.1 % |
| PPO | 97.85 | 65.0 % |
| ALAP | 83.25 | 55.3 % |

Effect of the offer strategy, ΔJ against no offer (paired, mean ± SE):

| Policy | Offer to all | Rule 26 | Learned offer |
|---|---:|---:|---:|
| MPC | −15.98 ± 0.97 | −0.05 ± 0.05 | — |
| AFAP | −15.54 ± 0.89 | −0.05 ± 0.05 | — |
| ALAP | +0.19 ± 1.18 | −0.05 ± 0.05 | — |
| PriceAware | −31.62 ± 2.30 | −0.05 ± 0.05 | — |
| PPO-horizon | −31.70 ± 3.65 | −0.15 ± 0.15 | −8.49 ± 2.09 |
| PPO | −42.33 ± 8.01 | −0.07 ± 0.07 | −14.37 ± 3.20 |

Ablations (ΔJ = variant − reference, paired, mean ± SE). `no_v2g` and `full_guarantee` use offer to all at 30 min noise. `no_departure_noise` uses no offer, against the 30 min noise reference.

| Policy | `no_v2g` (contract without V2G) | `full_guarantee` (ρ = 1) | `no_departure_noise` |
|---|---:|---:|---:|
| MPC | −0.03 ± 0.02 | −5.58 ± 0.56 | +0.56 ± 0.19 |
| AFAP | 0.00 (never discharges) | −6.06 ± 0.56 | 0.00 |
| ALAP | 0.00 | −20.12 ± 1.39 | +38.88 ± 3.64 |
| PriceAware | +16.66 ± 1.68 | −12.08 ± 1.25 | +6.45 ± 1.41 |
| PPO-horizon | +18.92 ± 3.24 | −15.72 ± 3.00 | +1.57 ± 0.80 |
| PPO | +34.39 ± 8.19 | −30.33 ± 5.74 | 0.00 ± 0.12 |

The full ablation table is in `web/data/analysis.csv` and the figure in `web/static/images/res_ablation.png`.

**What we take away:**
- **Optimal control dominates.** The MPC reaches 99.4 % of the clairvoyant oracle, despite noisy departures.
- **Offering the contract to everyone costs money** for almost every policy: from 16 to 42 € per episode, ALAP excepted. At current prices, the 15 % discount outweighs the V2G value. The `no_v2g` ablation confirms this: removing V2G *increases* profit for PriceAware and both PPO agents. For the MPC, removing it changes nothing. V2G mostly adds battery wear; PriceAware's wear cost rises from 27.74 € to 41.90 €.
- **Rule 26 does what it should.** It almost never offers (about 0.2 offers per episode at 30 min noise, 1.0 at 60 min), so it avoids the loss of offering to everyone.
- **PPO learns to offer less** than "offer to all", but it stays below the MPC. The price horizon helps a lot: PPO-horizon earns +26 € over PPO.
- **The MPC is robust to departure noise.** It loses 4.99 € per episode between 0 and 60 min of noise (150.25 → 145.27 €), thanks to its 2-step safety margin. ALAP, which waits until the last moment, is the policy most hurt by noise.
- **A full guarantee (ρ = 1) costs every policy money.** The 80 % guarantee is what gives the contract its value.

---

---

## 6. Project structure

```
flexpark/
├── README.md
├── requirements.txt
├── pyproject.toml            makes `flexpark` installable (pip install -e .)
├── EV2Gym-main/              local, patched EV2Gym
├── configs/
│   ├── public_50.yaml        main scenario: public car park, 50 chargers, 200 kW
│   ├── public_10.yaml        same, 10 chargers / 40 kW (fast tests)
│   ├── workplace_10.yaml     workplace car park, 10 chargers
│   ├── workplace_50.yaml     workplace car park, 50 chargers
│   └── drivers.yaml          contract (δ, ρ), acceptance logit, departure noise
├── flexpark/
│   ├── envir/
│   │   ├── contracts.py          contracts c0 and c, guaranteed energy E*
│   │   ├── drivers.py            acceptance (logit) and noisy declared departure
│   │   ├── safety.py             safety projection: no V2G without contract, grid limit
│   │   ├── observation.py        PPO observation (3 global + 5 per port)
│   │   ├── observation_horizon.py   + price horizon (PPO-horizon)
│   │   ├── flexpark_env.py       Gym wrapper: contracts, safety, reward, cost, event log
│   │   └── flexpark_env_horizon.py
│   ├── baselines/
│   │   ├── heuristics.py         AFAP, ALAP, PriceAware (+ offer modes none/all/rule26)
│   │   ├── lp_model.py           shared MILP model (HiGHS)
│   │   ├── mpc.py                rolling-horizon MPC on declared departures
│   │   ├── oracle_milp.py        clairvoyant MILP (approximate, not a certified bound)
│   │   └── offer_rule.py         rule 26: offer if V > δ·π·E_req
│   └── agents/
│       ├── sb3_horizon.py        PPO-horizon helpers (SB3)
│       └── ppo_lagrangian.py, imitation.py, networks.py   placeholders, not used
├── scripts/
│   ├── pipeline.py           full campaign in one command
│   ├── train.py              train PPO
│   ├── train_horizon.py      train PPO-horizon
│   ├── evaluate_methods.py   evaluate all methods for one offer mode
│   ├── evaluate.py           evaluate the heuristics only
│   ├── export_web.py         simulations exported to web/data/results.js
│   ├── ablations.py          variants and paired statistics
│   └── make_figures.py       figures for the website
├── tests/                    unit, integration and regression tests
├── notebooks/                analysis.ipynb, analysis_methods.ipynb
├── results/                  models and logs (git-ignored)
└── web/                      project page, demo, data and figures
```

### Configuration

The YAML files describe each experiment, so you can change an experiment without touching the code.
- In a scenario file, the `flexpark` section sets the price π, the wear cost κ and the penalty λ.
- `drivers.yaml` sets the flexible contract (δ = 15 %, ρ = 80 %, V2G allowed), the acceptance logit coefficients and the departure-noise model.

### Notes on the protocol

- Episodes are independent 28-hour windows, spaced two days apart so they never overlap. Batches of 7 or 28 episodes are therefore not continuous weeks or months.
- All comparisons are paired: for a given episode, every policy sees the same seed, date and driver demands. The reported error is the standard error of the paired differences.
- Rule 26 decisions, including solver failures (`value: null`, no offer), are logged in the `rule26_log` of each episode.
