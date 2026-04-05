import logging
import argparse
import shutil
import os

import torch
from tqdm import tqdm

from src.idinn.cyclic_dual_controller.parity_dual_neural import ParityDualNeuralController
from src.idinn.sourcing_model import DualSourcingModel
from src.idinn.demand import UniformDemand

# ---------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------
logging.basicConfig(
    filename="src/idinn/finetuning/tune_parity_neural.log",
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------
CHECKPOINT_DIR  = "models/trained/parity"
CHECKPOINT_PATH = os.path.join(CHECKPOINT_DIR, "best_model.pt")
SEEDED_DIR      = os.path.join(CHECKPOINT_DIR, "seeded")

# ---------------------------------------------------------------------
# Training hyperparameters
# ---------------------------------------------------------------------
N_SEEDS                   = 10
HIDDEN_LAYERS             = [64, 32, 16, 8]
N_CYCLES                  = 2
TRAIN_EPOCHS              = 1500
TRAIN_SOURCING_PERIODS    = 100
VALIDATION_SOURCING_PERIODS = 500
PARAMETERS_LR             = 3e-4
INIT_INVENTORY_LR         = 1e-1

# ---------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------
EVAL_PERIODS = 500
EVAL_SEEDS   = 50


def get_sourcing_model() -> DualSourcingModel:
    """Base sourcing model used for pretraining."""
    return DualSourcingModel(
        regular_lead_time=2,
        expedited_lead_time=0,
        regular_order_cost=0,
        expedited_order_cost=20,
        holding_cost=5,
        shortage_cost=495,
        init_inventory=6,
        demand_generator=UniformDemand(0, 4),
        batch_size=1,
    )


def _evaluate(controller: ParityDualNeuralController, sourcing_model: DualSourcingModel) -> tuple:
    """Return (mean_cost, std_cost) averaged over EVAL_SEEDS independent seeds."""
    costs = []
    with torch.no_grad():
        for seed in range(EVAL_SEEDS):
            cost = controller.get_average_cost(
                sourcing_model=sourcing_model,
                sourcing_periods=EVAL_PERIODS,
                seed=seed,
            )
            costs.append(cost)
    stacked = torch.stack(costs)
    return torch.mean(stacked).item(), torch.std(stacked).item()


def train():
    """Train a single model with seed=42 and save to CHECKPOINT_PATH."""
    if os.path.exists(CHECKPOINT_PATH):
        raise RuntimeError(
            f"Checkpoint already exists at '{CHECKPOINT_PATH}'. "
            "Move or delete it before retraining."
        )

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    sourcing_model = get_sourcing_model()
    controller = ParityDualNeuralController(
        hidden_layers=HIDDEN_LAYERS,
        n_cycles=N_CYCLES,
    )
    controller.fit(
        sourcing_model=sourcing_model,
        sourcing_periods=TRAIN_SOURCING_PERIODS,
        epochs=TRAIN_EPOCHS,
        validation_sourcing_periods=VALIDATION_SOURCING_PERIODS,
        parameters_lr=PARAMETERS_LR,
        init_inventory_lr=INIT_INVENTORY_LR,
        seed=42,
        checkpoint_path=CHECKPOINT_PATH,
    )
    print(f"Training complete. Checkpoint saved to {CHECKPOINT_PATH}")
    logger.info(f"Single-seed training complete. Checkpoint: {CHECKPOINT_PATH}")


def seed_train():
    """
    Train N_SEEDS models independently (seeds 0..N_SEEDS-1), evaluate each,
    and copy the best to CHECKPOINT_PATH.

    Skips training for a seed if its checkpoint already exists, so the run
    can be safely resumed after interruption.
    """
    os.makedirs(SEEDED_DIR, exist_ok=True)

    best_cost = float("inf")
    best_seed = None

    for i in range(1, N_SEEDS + 1):
        seed = i - 1
        checkpoint_path = os.path.join(SEEDED_DIR, f"model{i}.pt")

        # --- training ---
        if os.path.exists(checkpoint_path):
            logger.info(f"Seed {seed} — checkpoint exists at {checkpoint_path}, skipping training.")
            print(f"[Seed {seed}] Checkpoint exists, skipping training.")
        else:
            print(f"\n[Seed {seed}] Training model {i}/{N_SEEDS} ...")
            logger.info(f"Seed {seed} — starting training → {checkpoint_path}")
            sourcing_model = get_sourcing_model()
            controller = ParityDualNeuralController(
                hidden_layers=HIDDEN_LAYERS,
                n_cycles=N_CYCLES,
            )
            controller.fit(
                sourcing_model=sourcing_model,
                sourcing_periods=TRAIN_SOURCING_PERIODS,
                epochs=TRAIN_EPOCHS,
                validation_sourcing_periods=VALIDATION_SOURCING_PERIODS,
                parameters_lr=PARAMETERS_LR,
                init_inventory_lr=INIT_INVENTORY_LR,
                seed=seed,
                checkpoint_path=checkpoint_path,
            )

        # --- evaluation ---
        print(f"[Seed {seed}] Evaluating ...")
        sourcing_model = get_sourcing_model()
        controller = ParityDualNeuralController.load_checkpoint(
            path=checkpoint_path,
            sourcing_model=sourcing_model,
        )
        mean_cost, std_cost = _evaluate(controller, sourcing_model)

        logger.info(f"Seed {seed} — mean: {mean_cost:.4f}, std: {std_cost:.4f}")
        print(f"[Seed {seed}] Mean: {mean_cost:.4f}, Std: {std_cost:.4f}")

        if mean_cost < best_cost:
            best_cost = mean_cost
            best_seed = seed
            shutil.copy(checkpoint_path, CHECKPOINT_PATH)
            logger.info(
                f"New best model — seed {seed}, mean cost {mean_cost:.4f} → {CHECKPOINT_PATH}"
            )
            print(f"[Seed {seed}] New best! Saved to {CHECKPOINT_PATH}")

    print(f"\nSeed training complete.")
    print(f"Best seed: {best_seed}, Best mean cost: {best_cost:.4f}")
    print(f"Best model saved to {CHECKPOINT_PATH}")
    logger.info(
        f"Seed training complete. Best seed: {best_seed}, best cost: {best_cost:.4f}"
    )


def infer():
    """Load CHECKPOINT_PATH and run inference over 100 seeds."""
    if not os.path.exists(CHECKPOINT_PATH):
        raise FileNotFoundError(
            f"Checkpoint not found at '{CHECKPOINT_PATH}'. "
            "Run with --train or --seed_train first."
        )

    sourcing_model = get_sourcing_model()
    controller = ParityDualNeuralController.load_checkpoint(
        path=CHECKPOINT_PATH,
        sourcing_model=sourcing_model,
    )

    costs = []
    with torch.no_grad():
        for seed in tqdm(range(100)):
            cost = controller.get_average_cost(
                sourcing_model=sourcing_model,
                sourcing_periods=EVAL_PERIODS,
                seed=seed,
            )
            costs.append(cost)
            logger.info(f"Inference seed {seed} cost: {cost:.4f}")

    mean_cost = torch.mean(torch.stack(costs))
    std_cost  = torch.std(torch.stack(costs))

    logger.info(f"Final mean: {mean_cost:.4f}, std: {std_cost:.4f}")
    print(f"Final mean: {mean_cost.item():.4f}")
    print(f"Final std:  {std_cost.item():.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Pretrain ParityDualNeuralController on the base sourcing model."
    )
    parser.add_argument(
        "--train",
        action="store_true",
        help="Train a single model (seed=42) and save to CHECKPOINT_PATH",
    )
    parser.add_argument(
        "--seed_train",
        action="store_true",
        help=f"Train {N_SEEDS} models across seeds 0..{N_SEEDS - 1}, keep the best",
    )
    parser.add_argument(
        "--infer",
        action="store_true",
        help="Load CHECKPOINT_PATH and run inference over 100 seeds",
    )
    args = parser.parse_args()

    if args.train:
        train()
    elif args.seed_train:
        seed_train()
    elif args.infer:
        infer()
    else:
        parser.print_help()
