# Cyclic Dual-Sourcing Controllers

This module implements multi-period (cyclic) controllers for dual-sourcing inventory problems. Instead of making one decision per period, a cyclic controller makes a single forward pass per **cycle** of `n_cycles` periods, determining all order quantities for the entire cycle at once.

## Contents

| File | Description |
|---|---|
| `base.py` | Abstract base classes (`BaseDPController`, `BaseNeuralController`) |
| `cyclic_dual_neural.py` | `CyclicDualNeuralController` — neural network cyclic policy |
| `dynamic_programming.py` | `DynamicProgrammingController` — optimal cyclic policy via value iteration |
| `dynamic_programming_parity.py` | `DynamicProgrammingParityController` — period-aware optimal policy via value iteration |
| `parity_dual_neural.py` | `ParityDualNeuralController` — N separate networks, one per period, trained jointly |

---

## Cyclic Decision Structure

For a cycle of length `n_cycles = 2`:

| Period in cycle | Regular order | Expedited order |
|---|---|---|
| 0 | `q_r_0` | `q_e_0` |
| 1 | — | `q_e_1` |

The network outputs `n_cycles + 1` values: `(q_r_0, q_e_0, q_e_1, ...)`. The regular order is placed only once (period 0); expedited orders are placed in every period of the cycle.

---

## `CyclicDualNeuralController`

### Constructor

```python
from idinn.cyclic_dual_controller import CyclicDualNeuralController
import torch

controller = CyclicDualNeuralController(
    hidden_layers=[64, 32, 16, 8],   # hidden layer sizes
    activation=torch.nn.CELU(alpha=1.0),
    n_cycles=2,                       # cycle length (must be > 1)
)
```

| Parameter | Default | Description |
|---|---|---|
| `hidden_layers` | `[128, 64, 32, 16, 8]` | Number of neurons per hidden layer |
| `activation` | `CELU(alpha=1.0)` | Activation function between layers |
| `n_cycles` | `2` | Number of periods per cycle |

> `n_cycles` must be greater than 1.

### Network Architecture

- **Input:** `regular_lead_time + expedited_lead_time + 1` features (current inventory + pipeline state)
- **Hidden:** configurable via `hidden_layers`
- **Output:** `n_cycles + 1` units with ReLU, clamped to `[0, 20]`

### Training

```python
from idinn.sourcing_model import DualSourcingModel
from idinn.demand import UniformDemand

sourcing_model = DualSourcingModel(
    regular_lead_time=2,
    expedited_lead_time=0,
    regular_order_cost=0,
    expedited_order_cost=20,
    holding_cost=5,
    shortage_cost=495,
    init_inventory=6,
    demand_generator=UniformDemand(low=0, high=4),
    batch_size=1,
)

controller.fit(
    sourcing_model=sourcing_model,
    sourcing_periods=100,
    epochs=8500,
    validation_sourcing_periods=1000,
    validation_freq=50,
    log_freq=10,
    init_inventory_lr=1e-1,
    init_inventory_freq=4,
    parameters_lr=3e-4,
    seed=42,
    checkpoint_path="models/trained/best_model.pt",  # optional; saves best by val cost
)
```

| Parameter | Default | Description |
|---|---|---|
| `sourcing_periods` | — | Periods per training epoch (scaled by `n_cycles` internally) |
| `epochs` | — | Number of training epochs |
| `validation_sourcing_periods` | `1000` | Periods for validation evaluation |
| `validation_freq` | `50` | Evaluate validation every N epochs |
| `log_freq` | `10` | Log training cost every N epochs |
| `init_inventory_lr` | `1e-1` | Learning rate for `init_inventory` optimizer |
| `init_inventory_freq` | `4` | Update `init_inventory` every N epochs (else update NN weights) |
| `parameters_lr` | `1e-4` | Learning rate for NN parameters |
| `seed` | `None` | Random seed for reproducibility |
| `checkpoint_path` | `None` | If set, saves the best checkpoint here during training |

**Optimizer:** Adam with cosine annealing LR schedule and gradient clipping (`max_norm=1.0`).

### Inference

```python
orders = controller.predict(
    current_inventory=6,
    past_regular_orders=[2, 3],
    past_expedited_orders=[1],
)
# returns (q_r_0, q_e_0, q_e_1, ...) as a tuple of tensors
```

### Evaluation

```python
import torch

costs = []
with torch.no_grad():
    for seed in range(100):
        cost = controller.get_average_cost(
            sourcing_model=sourcing_model,
            sourcing_periods=1000,
            seed=seed,
        )
        costs.append(cost)

mean_cost = torch.mean(torch.stack(costs)).item()
std_cost  = torch.std(torch.stack(costs)).item()
```

---

## Checkpoint Management

### Saving

Checkpoints are saved automatically during `fit()` whenever validation cost improves (if `checkpoint_path` is provided). To save manually:

```python
controller.save_checkpoint("models/trained/best_model.pt")
```

The checkpoint dict contains: `model_state_dict`, `hidden_layers`, `n_cycles`, `init_inventory`.

### Loading

```python
sourcing_model = DualSourcingModel(...)   # must match training config

controller = CyclicDualNeuralController.load_checkpoint(
    path="models/trained/best_model.pt",
    sourcing_model=sourcing_model,
)
```

`load_checkpoint` restores `hidden_layers`, `n_cycles`, and `init_inventory` from the file. The `sourcing_model` must have the same `regular_lead_time` and `expedited_lead_time` as during training.

> **Backward compatibility:** Checkpoints saved before `n_cycles` was added to the checkpoint format will default to `n_cycles=2` on load.

---

## Seed Tuning CLI

`src/idinn/finetuning/pre_training.py` automates training and evaluation of `CyclicDualNeuralController` across multiple random seeds. **Run from the repository root.**

```bash
# Train a single model (seed=42) → saves to models/trained/best_model.pt
python src/idinn/finetuning/pre_training.py --train

# Train 10 models (seeds 0–9), evaluate each, keep the best
python src/idinn/finetuning/pre_training.py --seed_train

# Load best_model.pt and run inference over 100 seeds
python src/idinn/finetuning/pre_training.py --infer
```

### Checkpoint layout

```
models/
└── trained/
    ├── best_model.pt          ← best model across all seeds (used by --infer)
    └── seeded/
        ├── model1.pt          ← seed 0
        ├── model2.pt          ← seed 1
        ├── ...
        └── model10.pt         ← seed 9
```

### `--infer` prerequisite

`--infer` loads `models/trained/best_model.pt`. This file must exist before running inference — create it with `--train` or `--seed_train` first:

```bash
python src/idinn/finetuning/pre_training.py --train   # or --seed_train
python src/idinn/finetuning/pre_training.py --infer
```

Training logs are written to `src/idinn/finetuning/tune_cyclic_neural.log`.

---

## `DynamicProgrammingController` (cyclic)

Computes the optimal cyclic policy via value iteration using Numba JIT. Supports cycle lengths 1, 2, and 3. Requires `UniformDemand` and `expedited_lead_time=0`.

```python
from idinn.cyclic_dual_controller import DynamicProgrammingController

controller = DynamicProgrammingController(cycle_length=2)
controller.fit(sourcing_model=sourcing_model, max_iterations=1000000, tolerance=1e-7)

orders = controller.predict(
    current_inventory=6,
    past_regular_orders=[2, 3],
    past_expedited_orders=[1],
)
```

`predict` returns all `cycle_length + 1` actions at once — `(qr0, qe0, qe1, ...)` — because the policy is determined per-cycle, not per-period.

---

## `DynamicProgrammingParityController` (period-aware)

An improved DP controller that extends the state with a **parity index** `t ∈ {0, ..., N-1}` tracking the current position within the cycle. This makes the value function strictly period-aware: the same `(ip, pipeline)` can have a different optimal action depending on whether a regular order can be placed (`t=0`) or not (`t>0`).

### Key differences from `DynamicProgrammingController`

| Aspect | `DynamicProgrammingController` | `DynamicProgrammingParityController` |
|---|---|---|
| State | `(ip, pipeline...)` | `(t, ip, pipeline...)` |
| Bellman update | N-period unrolled (one per cycle length) | Single-period, unified for all N |
| Actions at t=0 | `(qr, qe)` bundled with future `qe_t` | `(qr, qe)` only |
| Actions at t>0 | bundled in cycle | `(0, qe)` only |
| `predict` returns | all N actions at once | one `(qr, qe)` per call |
| Period tracking | external (caller loops over cycle) | internal (`_period` auto-increments) |
| State space size | S | N × S |

### Usage

```python
from idinn.cyclic_dual_controller import DynamicProgrammingParityController

controller = DynamicProgrammingParityController(cycle_length=2)
controller.fit(sourcing_model=sourcing_model, max_iterations=1000000, tolerance=1e-7)

# Each predict call returns (qr, qe) for the current period and advances _period
order = controller.predict(
    current_inventory=6,
    past_regular_orders=[2, 3],
)
# order = (qr, qe) — qr > 0 only on period 0 of each cycle
```

> `_period` is automatically reset to 0 at the start of `get_total_cost`. If calling `predict` standalone across multiple periods, `_period` persists across calls — reset it via `controller.reset()` if needed.

---

## `ParityDualNeuralController` (period-aware NN)

Neural network counterpart to `DynamicProgrammingParityController`. Uses **N separate networks** — one per period in the cycle — trained jointly with a single Adam optimizer. Each network receives the actual realized state at its period, so decisions at period t > 0 respond to demand that occurred in earlier periods of the same cycle.

### Network structure

| Period | Network | Output heads | Decision |
|---|---|---|---|
| t = 0 | `networks[0]` | 2 — (qr, qe) | regular + expedited order |
| t > 0 | `networks[t]` | 1 — (qe,) | expedited only; qr forced to 0 |

All networks share the same hidden-layer architecture and input features but have **independent weights**.

### Key differences from `CyclicDualNeuralController`

| Aspect | `CyclicDualNeuralController` | `ParityDualNeuralController` |
|---|---|---|
| Networks | 1 | N (one per period) |
| Output heads | N + 1 | 2 (period 0) / 1 (period t > 0) |
| Decision cadence | once per cycle | once per real period |
| State at decision time | period-0 state only | actual realized state at each period |
| `predict` returns | all N actions at once | `(qr, qe)` for current period |
| Period tracking | external | internal (`_period` auto-increments) |

### Constructor

```python
from idinn.cyclic_dual_controller.parity_dual_neural import ParityDualNeuralController
import torch

controller = ParityDualNeuralController(
    hidden_layers=[64, 32, 16, 8],
    activation=torch.nn.CELU(alpha=1.0),
    n_cycles=2,
)
```

### Training

```python
controller.fit(
    sourcing_model=sourcing_model,
    sourcing_periods=100,
    epochs=3000,
    validation_sourcing_periods=500,
    parameters_lr=3e-4,
    init_inventory_lr=1e-1,
    seed=42,
    checkpoint_path="models/trained/parity/best_model.pt",
)
```

The best checkpoint stores the `(NN weights, init_inventory)` pair that achieved the lowest validation cost — both are snapshotted together at the same epoch, so inference cost matches the reported validation cost.

### Inference

```python
# Each predict call handles one real period and auto-increments _period
qr, qe = controller.predict(
    current_inventory=6,
    past_regular_orders=[2, 3],
    output_tensor=True,
)
```

### Checkpoint management

```python
# Save
controller.save_checkpoint("models/trained/parity/best_model.pt")

# Load
controller = ParityDualNeuralController.load_checkpoint(
    path="models/trained/parity/best_model.pt",
    sourcing_model=sourcing_model,
)
```

### Pretraining CLI

`src/idinn/finetuning/parity_pre_training.py` mirrors the `pre_training.py` workflow for `ParityDualNeuralController`. **Run from the repository root.**

```bash
# Train a single model (seed=42)
python src/idinn/finetuning/parity_pre_training.py --train

# Train N_SEEDS models, evaluate each, keep the best
python src/idinn/finetuning/parity_pre_training.py --seed_train

# Load best model and run inference over 100 seeds
python src/idinn/finetuning/parity_pre_training.py --infer
```

Checkpoints are saved under `models/trained/parity/`. Training logs are written to `src/idinn/finetuning/tune_parity_neural.log`.
