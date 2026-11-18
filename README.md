# FlexPark

FlexPark offers every driver a 15% tariff discount in exchange for V2G consent and a departure guarantee of 80% of their requested **additional** energy. Acceptance determines the tariff and consent for the entire session. Drivers who decline retain the full tariff and full request as their departure target. The policy learns signed charging and discharging currents, not who receives an offer. EV2Gym supplies the physical simulation and ElaadNL-derived workplace arrivals through its constructor, `reset()`, and `step()`. No vendor baseline, evaluator, optimizer, or prebuilt RL algorithm is called.

## Run from the repository root

```powershell
python -m pip install -r requirements.txt
python -m scripts.benchmark --stock --episodes 1
python -m scripts.benchmark --episodes 100 --output results/benchmark_table_vii.json
python -m unittest discover -s tests -v
python -m scripts.train --total-steps 8192
python -m scripts.evaluate --episodes 20
python -m scripts.plot_day
```

`results/dispatch_evaluation/summary.json` contains paired bootstrap intervals and episode metrics. In the same directory, `trajectories.jsonl` records observations, contracts, requested and applied dispatch, and realized flows. `day.png` compares dispatch on a matched day (use `--seed` to select a day).

## Model and code

- `flexpark/envir/`: one-time session offers, Bernoulli acceptance, noisy declared departure, and an independent cash ledger. The guarantee shortfall is charged at actual departure. The original request shortfall is reported separately and does not enter the reward.
- `flexpark/envir/dispatch.py`: projects proposed currents against consent, hardware, battery, and separate transformer import/export budgets. Export below the departure target is allowed only when estimated recharge capacity shared across connected EVs permits it. This does not guarantee recovery when drivers leave early or capacity changes. Future planning uses day-ahead prices, persistence for net load, and near-term transformer limits. The projection does not schedule charging for PPO.
- `flexpark/agents/ppo.py`: scratch PPO with a masked tanh-squashed Gaussian actor, critic, finite-horizon GAE, clipped surrogate loss, and entropy bonus. PPO scores policy proposals before the external safety projection. PyTorch supplies network primitives, gradients, and Adam. Training optimizes undiscounted operator profit after shortfall penalties (`gamma=1`).
- `scripts/benchmark.py`: independent AFAP under the original simulator objective, not the FlexPark ledger. `scripts/evaluate.py` compares price-aware charge-only dispatch, heuristic V2G, and PPO; it verifies matching arrivals and acceptances across policies. The legacy offer experiment is still available via `train --policy offers` and is separate from dispatch.

## Initial results

The 100-day AFAP rerun gave **-21.46 EUR/day (sample SD 13.27)**, versus **-23.40 (SD 6.40)** in [EV2Gym Table VII](https://arxiv.org/html/2404.01849#S5.SS2). It matches the published size and horizon but not the original replay sample; the spread differs materially. Per-seed results are in `results/benchmark_table_vii.json`.

For one 8,192-step dispatch PPO run (96 completed training days) and 20 held-out days:

| Dispatch | Profit after penalty (EUR/day) | Guarantee shortfall (kWh/day) | Original-request shortfall (kWh/day) | EV export (kWh/day) | Customer savings (EUR/day) |
|---|---:|---:|---:|---:|---:|
| Charge-only | 18.93 | 1.78 | 11.72 | 0.00 | 2.32 |
| Heuristic V2G | 18.85 | 1.90 | 11.84 | 0.71 | 2.32 |
| Dispatch PPO | -9.41 | 23.85 | 28.51 | 2.93 | 2.10 |

Each policy averaged 7.10 offers and 3.05 acceptances per day. Customer savings compare the actual bill with the standard tariff on the same net energy, not with a counterfactual that delivers more energy. PPO exported more but earned 28.34 EUR/day less than charge-only after penalties (paired 95% bootstrap interval [-33.88, -22.86]). There were no unexpected dispatch violations or transformer power overloads in evaluation; some intervals already violated a limit at idle. This is a single training run, not evidence of convergence. The 50-port scenario, sensitivity sweeps, and a custom perfect-information oracle are not implemented in this pilot.

## Warm-started V2G experiment

```powershell
python -m scripts.train --policy residual --demo-days 32 --total-steps 8192
python -m scripts.evaluate --checkpoint results/residual_ppo.pt --seed-start 2000000 --episodes 24
python -m scripts.plot_day --directory results/residual_evaluation
```

The actor and critic first imitate the charge-only teacher on 32 days. Then PPO fine-tunes the actor relative to its frozen initial mean. A zero residual reproduces the actual charge-only scheduler, instead of relying on the accuracy of the imitation. Negative residuals can add export when the teacher is idle, subject to consent, safety, and either sale of surplus or a price-spread and buffered recharge test. `guarded_full` always takes the maximum allowed residual export, to distinguish the effect of the guard from the effect of learning. The discount, departure guarantee, tariffs, and economic objective are unchanged.

| Dispatch | Profit after penalty (EUR/day) | Contract shortfall (kWh/day) | Original-request shortfall (kWh/day) | EV export (kWh/day) |
|---|---:|---:|---:|---:|
| Charge-only | 14.9755 | 1.67 | 10.62 | 0.000 |
| Heuristic V2G | 15.0439 | 1.67 | 10.62 | 1.614 |
| Guarded full export | 14.9847 | 1.67 | 10.62 | 0.062 |
| Warm-started residual PPO | 14.9771 | 1.67 | 10.62 | 0.011 |

The matched 24-day test used seeds separate from the earlier pilot. PPO earned 0.0016 EUR/day more than charge-only (paired 95% bootstrap interval [0.0000, 0.0047]), but less than the two V2G rules on average. Neither service metric worsened in this test, and no unexpected dispatch violations occurred. This is positive operator profit, not evidence of an economically material V2G gain from PPO. To assess that potential, benchmark the same controllers on prespecified export-price and flexibility scenarios rather than tuning on the test days.
