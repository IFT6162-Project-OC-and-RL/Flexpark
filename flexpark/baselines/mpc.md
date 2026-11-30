# FlexPark’s MPC model

FlexPark decides whether to offer a flexible contract when an electric vehicle (EV) arrives, and how much to charge or discharge each connected EV every 15 minutes. The contract sets the driver’s tariff, the energy guaranteed at departure, and whether the operator may use the battery for vehicle-to-grid power (V2G). Model predictive control (MPC) chooses power by solving a constrained optimization problem over several intervals, applying the first command, and solving again from the new measured state.

## 1. State, decisions, and horizon

At the beginning of interval $t$, the controller reads which EVs are connected, their battery energy, their declared departure times, and their contract status. It also reads the day-ahead electricity prices and the transformer limits. It uses measured background load and solar power for the current interval and EV2Gym forecasts for later intervals.

| Variable | Meaning | Unit |
|---|---|---|
| $E_{i,k}$ | Battery energy of EV $i$ at the start of horizon interval $k$ | kWh |
| $P^{\rm ch}_{i,k}$ | Requested charging power | kW |
| $P^{\rm dis}_{i,k}$ | Requested discharging power, expressed as a nonnegative magnitude | kW |
| $s_i$ | Energy shortfall at predicted departure | kWh |
| $y^{\rm ch}_{i,k}, y^{\rm dis}_{i,k}$ | On/off indicators, introduced when needed | Binary |

Here $k=0$ is the interval being controlled now. If $\hat d_i$ is the EV’s declared departure interval and $T$ is the number of intervals in the episode, the number of intervals planned for the EV is

$$
D_i=\min\bigl(T-t,\ \max(1,\hat d_i-t+1)\bigr).
$$

The $+1$ matters because EV2Gym lets a vehicle charge during its departure interval before unplugging it. If the declared departure has already passed and the EV is still present, MPC gives it one more interval in the current solve. The overall horizon is $\max_i D_i$, and each EV has variables only through its own predicted departure. A vehicle arriving later enters the next solve after it connects.

[Horizon construction](mpc.py#L19)

## 2. Battery dynamics and the next state

The battery state at $k=0$ is fixed to the measured energy:

$$
E_{i,0}=E_i^{\rm measured}.
$$

Let $g_i^{\rm ch}$ and $g_i^{\rm dis}$ be the conversion factors from requested charger power in kW to battery energy exchanged in kWh during one interval. Each factor includes the step duration ($\Delta t=0.25$ hours in the standard configurations), the phase adjustment, and the efficiency for that direction. The model defines

$$
e^{\rm ch}_{i,k}=g_i^{\rm ch}P^{\rm ch}_{i,k},
\qquad
e^{\rm dis}_{i,k}=g_i^{\rm dis}P^{\rm dis}_{i,k}.
$$

The predicted next-state equation is

$$
E_{i,k+1}=E_{i,k}+e^{\rm ch}_{i,k}-e^{\rm dis}_{i,k}.
$$

In `_dispatch()`, `previous_energy` represents $E_{i,k}$ and `energy` represents $E_{i,k+1}$. The solver enforces the equation by setting

$$
E_{i,k+1}-E_{i,k}-g_i^{\rm ch}P^{\rm ch}_{i,k}
+g_i^{\rm dis}P^{\rm dis}_{i,k}=0.
$$

The predicted battery energy is bounded by the battery’s operating minimum and capacity. If an EV arrives below its operating minimum, MPC starts from that measured energy and disables discharge for that solve. At execution, EV2Gym applies its own battery physics, including charging taper, current-dependent efficiency where available, and state-of-charge rounding. MPC reinitializes the next solve from the energy EV2Gym actually delivers.

[Battery conversion and state bounds](mpc.py#L145) · [Dynamics constraint](mpc.py#L179)

## 3. How the contract changes the optimization

The energy requested by the driver is

$$
E_i^{\rm req}=\max(0,E_i^{\rm desired}-E_i^{\rm arrival}).
$$

Let $o_i$ indicate that MPC made an offer and $a_i$ indicate that the driver accepts it. The flexible contract is active when $v_i=o_i a_i=1$. With base tariff $\pi$, discount $\delta$, and guaranteed fraction $\rho$, the contract sets

$$
p_i=\pi(1-\delta v_i),
\qquad
E_i^\star=E_i^{\rm arrival}
+\bigl[1-(1-\rho)v_i\bigr]E_i^{\rm req}.
$$

| Contract | Driver tariff in the standard configuration | Guaranteed departure energy | V2G |
|---|---:|---|---|
| Default $c_0$ | €0.40/kWh | Arrival energy + 100% of requested energy | Disabled |
| Flexible $c$ | €0.34/kWh | Arrival energy + 80% of requested energy | Allowed |

If an EV arrives with **30 kWh** and requests **20 kWh more**, its guarantee is **50 kWh** under the default contract and **46 kWh** under the flexible contract. The 80% applies to the requested additional energy.

[Contract definitions](../envir/contracts.py#L28) · [Driver configuration](../../configs/drivers.yaml)

The departure guarantee is soft. The solver enforces

$$
s_i\ge 0,\qquad E_{i,D_i}+s_i\ge E_i^\star.
$$

Because the objective charges $\lambda$ per kWh of shortfall, the optimizer uses the smallest feasible value, $s_i=\max(0,E_i^\star-E_{i,D_i})$. This lets MPC produce a feasible plan even when several cars need more energy than the transformer can supply before they leave. The configured penalty is €1 per unmet kWh.

[Departure shortfall constraint](mpc.py#L215) · [Penalty configuration](../../configs/workplace_10.yaml#L160)

## 4. The stage cost and full objective

Let $c^{\rm buy}_{i,t+k}$ and $c^{\rm sell}_{i,t+k}$ be the grid buying and selling tariffs, and let $\kappa$ be the battery wear cost per kWh. For one EV in one interval, the running profit is

$$
\begin{aligned}
r_{i,k}
={}&
\underbrace{p_i(e^{\rm ch}_{i,k}-e^{\rm dis}_{i,k})}_{\text{driver payment minus refund}}\\
&-\underbrace{c^{\rm buy}_{i,t+k}e^{\rm ch}_{i,k}}_{\text{grid purchase}}
+\underbrace{c^{\rm sell}_{i,t+k}e^{\rm dis}_{i,k}}_{\text{grid sale}}\\
&-\underbrace{\kappa(e^{\rm ch}_{i,k}+e^{\rm dis}_{i,k})}_{\text{battery wear}}.
\end{aligned}
$$

SciPy minimizes, so the stage cost is $\ell_{i,k}=-r_{i,k}$. Collecting the coefficients gives

$$
\ell_{i,k}=
(\kappa-p_i+c^{\rm buy}_{i,t+k})e^{\rm ch}_{i,k}
+
(\kappa+p_i-c^{\rm sell}_{i,t+k})e^{\rm dis}_{i,k}.
$$

The total cost minimized in a solve is

$$
L_t=
\sum_{i\text{ connected}}\;\sum_{k=0}^{D_i-1}\ell_{i,k}
+\lambda\sum_{i\text{ connected}}s_i.
$$

The exchanged energy variables already include $\Delta t$. In the code, `sim.charge_prices` stores the signed purchase contribution $-c^{\rm buy}$. The solver’s `charge_cost` and `discharge_cost` are per kWh. Multiplying each by its conversion factor gives the coefficient on the corresponding power variable.

For a flexible EV, the driver refund plus wear is $0.34+0.05=\text{€}0.39$ per kWh. Selling above €0.39/kWh makes the discharge interval profitable on its own. An export can still make sense below that price if the energy can be replenished cheaply and the contract and departure economics justify it. A lucrative sale can also create a costly departure shortfall. MPC evaluates these effects over the horizon.

[Objective coefficients](mpc.py#L172)

## 5. Power and grid constraints

### Individual EV and charger

In each direction, the maximum power is the smaller of the EV’s limit and the charger’s limit. A default contract sets the discharge maximum to zero. When the hardware has a minimum active power, the solver represents the choice as off or between the minimum and maximum:

$$
P_{\min}y\le P\le P_{\max}y,\qquad y\in\{0,1\}.
$$

When both direction indicators are present, the solver enforces $y^{\rm ch}+y^{\rm dis}\le 1$. With zero minimum powers and a strictly costly same-interval charge/discharge cycle, the solver can omit the binaries. Removing equal battery kWh from both directions leaves the next battery state unchanged, frees power capacity, and improves the objective. The same code handles linear dispatch and cases that require mixed-integer decisions.

[EV and charger bounds](mpc.py#L121) · [Mode constraints](mpc.py#L186)

### Shared charger and transformer

If several ports share a charger, MPC limits their total charging and total discharging power separately. The transformer works similarly. Let $F_{w,k}$ be the background load plus signed solar power at transformer $w$ and $[\underline P_{w,k},\overline P_{w,k}]$ its allowed power range. The directional budgets are

$$
\begin{aligned}
\sum_{i\in w}P^{\rm ch}_{i,k}
&\le (1-\epsilon)\max(0,\overline P_{w,k}-F_{w,k}),\\
\sum_{i\in w}P^{\rm dis}_{i,k}
&\le (1-\epsilon)\max(0,F_{w,k}-\underline P_{w,k}).
\end{aligned}
$$

These budgets include a safety margin and let each direction operate within its headroom independently. With zero background load in the standard scenarios, the nominal $\pm40$ kW transformer limit gives 39.96 kW of modeled headroom in each direction after the margin.

[Headroom forecast](mpc.py#L41) · [Aggregate constraints](mpc.py#L219)

## 6. How MPC decides whether to make an offer

The simulator models acceptance with a logistic probability. The driver’s utility increases with the euro value of the discount and decreases with the number of kWh removed from their guarantee:

$$
q_i=
\sigma\!\left(
\beta_0+
\beta_{\rm discount}\,\delta\pi E_i^{\rm req}
-\beta_{\rm risk}\,(1-\rho)E_i^{\rm req}
\right),
\qquad
\sigma(z)=\frac{1}{1+e^{-z}}.
$$

If offered, the driver accepts when their simulated uniform draw is below $q_i$. MPC has the probability model. FlexPark handles the driver’s draw and applies the resulting contract.

[Acceptance model](../envir/drivers.py#L45) · [Contract assignment](../envir/flexpark_env.py#L166)

The offer and first power command go to the environment together, so the controller chooses that command before it knows the response. The implementation makes two passes:

1. **Solve the joint dispatch.** Honor confirmed contracts and treat pending vehicles as default-contract EVs. This gives each pending EV a first command it can execute even if it declines.
2. **Screen each pending offer.** Hold that first command fixed and solve two single-EV plans, one under each contract. Let their optimized predicted profits be $V_i(c)$ and $V_i(c_0)$. The controller makes the offer when $q_i>0$ and the estimated profit gain clears the threshold:

$$
V_i(c)-V_i(c_0)>\delta\pi E_i^{\rm req}.
$$

The two plans already use their respective tariffs and energy guarantees. The right-hand side is the proposal’s additional offer threshold based on requested energy. Rejection returns the EV to $c_0$, so the expected gain above the threshold is $q_i[V_i(c)-V_i(c_0)-\delta\pi E_i^{\rm req}]$. For positive $q_i$, multiplying by it leaves the sign unchanged. The offer valuation is a single-EV approximation. The main dispatch optimizes all connected EVs jointly under the shared power constraints.

[Offer screening](mpc.py#L59)

## 7. How one MPC step becomes a full episode

The solver produces a schedule for every connected vehicle. The implementation extracts $k=0$, divides the power by the charger’s rating in the corresponding direction, and returns a signed command in $[-1,1]$ along with the offers. FlexPark assigns the contracts, applies its safety projection, and advances EV2Gym by one interval. EV2Gym updates battery energy and processes arrivals and departures. That new state starts the next optimization.

[First-command conversion](mpc.py#L243) · [Environment execution](../envir/flexpark_env.py#L213)

The forecast objective and the benchmark objective use the same economics at different points in the loop. The solve prices predicted battery exchanges and shortfalls at declared departures. The evaluator scores actual exchanges and actual departures across the whole episode:

$$
J_{\rm episode}
=\sum_t\bigl[\text{driver payments}_t+\text{net grid revenue}_t
-\text{wear}_t-\lambda U_t\bigr].
$$

Here $U_t$ is the total unmet guaranteed energy of vehicles leaving at $t$. A driver leaving earlier than declared can therefore incur a penalty even when the predicted schedule would have met the guarantee.

[Episode scoring](../../scripts/evaluate.py#L21)
