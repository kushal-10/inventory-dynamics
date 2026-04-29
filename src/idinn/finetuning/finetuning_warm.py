import logging
import argparse
import torch
from tqdm import tqdm
import os

from src.idinn.cyclic_dual_controller.cyclic_dual_neural import CyclicDualNeuralController
from src.idinn.sourcing_model import DualSourcingModel
from src.idinn.demand import UniformDemand
import itertools

# ---------------------------------------------------------------------
# Sourcing model parameters — edit these to configure the finetuning run
# ---------------------------------------------------------------------
REGULAR_LEAD_TIME     = 2      # options: 2, 3, 4
EXPEDITED_LEAD_TIME   = 0
REGULAR_ORDER_COST    = 0
EXPEDITED_ORDER_COST  = 20     # e.g. 5, 10, 20
HOLDING_COST          = 5
SHORTAGE_COST         = 95    # e.g. 95, 495
INIT_INVENTORY        = 0
DEMAND_LOW            = 0
DEMAND_HIGH           = 8      # options: 4, 8
N_CYCLES              = 3     # options: 2, 3  (controls output heads)

# ---------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------
PRETRAINED_PATH = "models/trained/best_model.pt"
FINETUNED_DIR   = "models/trained/finetuned"


# Auto-generated name encodes the key parameters
_model_name = (
    f"finetuned"
    f"_lt{REGULAR_LEAD_TIME}"
    f"_nc{N_CYCLES}"
    f"_sc{SHORTAGE_COST}"
    f"_ec{EXPEDITED_ORDER_COST}"
    f"_d{DEMAND_LOW}-{DEMAND_HIGH}.pt"
)
FINETUNED_PATH = os.path.join(FINETUNED_DIR, _model_name)
#FINETUNED_PATH="models/trained/finetuned_lt4_nc2_sc95_ec20_d0-4.pt"
# ---------------------------------------------------------------------
# Training hyperparameters
# ---------------------------------------------------------------------
FINETUNE_EPOCHS               = 200
FINETUNE_SOURCING_PERIODS     = 100
FINETUNE_VALIDATION_PERIODS   = 1000
FINETUNE_PARAMETERS_LR        = 4e-4   # lower LR to preserve pretrained features
FINETUNE_INIT_INVENTORY_LR    = 1e-1
FINETUNE_SEED                 = 7

EVAL_PERIODS = 1000
EVAL_SEEDS   = 500

# ---------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------
logging.basicConfig(
    filename="src/idinn/finetuning/finetuning.log",
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


def get_sourcing_model() -> DualSourcingModel:
    return DualSourcingModel(
        regular_lead_time=REGULAR_LEAD_TIME,
        expedited_lead_time=EXPEDITED_LEAD_TIME,
        regular_order_cost=REGULAR_ORDER_COST,
        expedited_order_cost=EXPEDITED_ORDER_COST,
        holding_cost=HOLDING_COST,
        shortage_cost=SHORTAGE_COST,
        init_inventory=INIT_INVENTORY,
        demand_generator=UniformDemand(DEMAND_LOW, DEMAND_HIGH),
        batch_size=256,
    )


def _output_layer_key(hidden_layers: list) -> str:
    """
    Return the state-dict key prefix for the output Linear layer.

    The Sequential is built as:
      [0] Linear(in, h0), [1] act,
      [2] Linear(h0, h1), [3] act, ...
      [2*n] Linear(h_{n-1}, out), [2*n+1] ReLU
    so the output layer index is 2 * len(hidden_layers).
    """
    return f"model.{2 * len(hidden_layers)}"


def _load_pretrained(sourcing_model: DualSourcingModel):
    if not os.path.exists(PRETRAINED_PATH):
        raise FileNotFoundError(
            f"Pretrained checkpoint not found at '{PRETRAINED_PATH}'. "
            "Run pre_training.py --train or --seed_train first."
        )

    checkpoint = torch.load(PRETRAINED_PATH, map_location='cpu')
    pretrained_state  = checkpoint['model_state_dict']
    pretrained_hidden = checkpoint['hidden_layers']
    pretrained_cycles = checkpoint.get('n_cycles', 2)

    controller = CyclicDualNeuralController(
        hidden_layers=pretrained_hidden,
        n_cycles=N_CYCLES,
    )
    controller.init_layers(
        regular_lead_time=sourcing_model.get_regular_lead_time(),
        expedited_lead_time=sourcing_model.get_expedited_lead_time(),
    )
    controller.sourcing_model = sourcing_model
    sourcing_model.init_inventory.data.fill_(checkpoint['init_inventory'])

    current_state = controller.state_dict()

    skip_keys = set()

    # Check input layer
    pretrained_input_dim = pretrained_state['model.0.weight'].shape[1]
    current_input_dim    = current_state['model.0.weight'].shape[1]
    if pretrained_input_dim != current_input_dim:
        skip_keys.update({'model.0.weight', 'model.0.bias'})
        logger.info(
            f"Input dimension changed ({pretrained_input_dim} → {current_input_dim}): "
            "input layer re-initialized."
        )

    # Check output layer
    out_key = _output_layer_key(pretrained_hidden)
    pretrained_output_dim = pretrained_state[f'{out_key}.weight'].shape[0]
    current_output_dim    = current_state[f'{out_key}.weight'].shape[0]
    if pretrained_output_dim != current_output_dim:
        skip_keys.update({f'{out_key}.weight', f'{out_key}.bias'})
        logger.info(
            f"Output dimension changed ({pretrained_output_dim} → {current_output_dim}): "
            "output layer re-initialized."
        )

    if skip_keys:
        compatible = {k: v for k, v in pretrained_state.items() if k not in skip_keys}
        current_state.update(compatible)
        controller.load_state_dict(current_state)
    else:
        controller.load_state_dict(pretrained_state)
        logger.info("All dimensions match — loaded all pretrained weights.")

    return controller, skip_keys


def finetune():
    sourcing_model = get_sourcing_model()

    print(f"Loading pretrained weights from {PRETRAINED_PATH} ...")
    controller, skip_keys = _load_pretrained(sourcing_model)

    os.makedirs(FINETUNED_DIR, exist_ok=True)
    print(f"Fine-tuning → will save best checkpoint to {FINETUNED_PATH}")

    if skip_keys:
        # ─── Phase 1: freeze pretrained, train only re-initialized layers ───
        for name, param in controller.named_parameters():
            if name not in skip_keys:
                param.requires_grad = False

        trainable = sum(p.numel() for p in controller.parameters() if p.requires_grad)
        frozen = sum(p.numel() for p in controller.parameters() if not p.requires_grad)
        logger.info(f"Phase 1: {trainable} trainable params, {frozen} frozen params")
        print(f"Phase 1: Training {trainable} params (frozen: {frozen})")

        phase1_epochs = FINETUNE_EPOCHS // 4
        phase1_path = FINETUNED_PATH.replace(".pt", "_phase1.pt")

        # Phase 1 saves its best checkpoint to phase1_path
        controller.fit(
            sourcing_model=sourcing_model,
            sourcing_periods=FINETUNE_SOURCING_PERIODS,
            epochs=phase1_epochs,
            validation_sourcing_periods=FINETUNE_VALIDATION_PERIODS,
            parameters_lr=FINETUNE_PARAMETERS_LR * 10,
            init_inventory_lr=FINETUNE_INIT_INVENTORY_LR,
            seed=FINETUNE_SEED,
            checkpoint_path=phase1_path,
        )

        # ─── Reload Phase 1's best state from disk ───
        # This guarantees we get the actual best snapshot, immune to any
        # in-memory mutation issues with state_dict() references.
        logger.info(f"Reloading Phase 1 best state from {phase1_path}")
        print(f"Reloading Phase 1 best state from {phase1_path}")

        phase1_checkpoint = torch.load(phase1_path, map_location='cpu')
        controller.load_state_dict(phase1_checkpoint['model_state_dict'])
        sourcing_model.init_inventory.data.fill_(phase1_checkpoint['init_inventory'])

        # ─── Phase 2: unfreeze all, fine-tune end-to-end ───
        for param in controller.parameters():
            param.requires_grad = True

        trainable = sum(p.numel() for p in controller.parameters() if p.requires_grad)
        logger.info(f"Phase 2: All {trainable} params unfrozen, starting from Phase 1 best")
        print(f"Phase 2: Fine-tuning all {trainable} params end-to-end")

        # Phase 2 saves its best checkpoint to FINETUNED_PATH
        controller.fit(
            sourcing_model=sourcing_model,
            sourcing_periods=FINETUNE_SOURCING_PERIODS,
            epochs=FINETUNE_EPOCHS,
            validation_sourcing_periods=FINETUNE_VALIDATION_PERIODS,
            parameters_lr=FINETUNE_PARAMETERS_LR,
            init_inventory_lr=FINETUNE_INIT_INVENTORY_LR,
            seed=FINETUNE_SEED,
            checkpoint_path=FINETUNED_PATH,
        )

        # Optional: clean up the Phase 1 checkpoint file
        # Comment out if you want to keep it for inspection
        try:
            os.remove(phase1_path)
            logger.info(f"Removed intermediate Phase 1 checkpoint {phase1_path}")
        except OSError:
            pass

    else:
        # No dimension changes — all weights loaded, just fine-tune everything
        print("No dimension mismatches — fine-tuning all layers directly")

        controller.fit(
            sourcing_model=sourcing_model,
            sourcing_periods=FINETUNE_SOURCING_PERIODS,
            epochs=FINETUNE_EPOCHS,
            validation_sourcing_periods=FINETUNE_VALIDATION_PERIODS,
            parameters_lr=FINETUNE_PARAMETERS_LR,
            init_inventory_lr=FINETUNE_INIT_INVENTORY_LR,
            seed=FINETUNE_SEED,
            checkpoint_path=FINETUNED_PATH,
        )

    print(f"Fine-tuning complete. Checkpoint saved to {FINETUNED_PATH}")
    logger.info(f"Fine-tuning complete. Checkpoint saved to {FINETUNED_PATH}")

def infer():
    if not os.path.exists(FINETUNED_PATH):
        raise FileNotFoundError(
            f"Fine-tuned checkpoint not found at '{FINETUNED_PATH}'. "
            "Run with --finetune first."
        )

    logger.info(f"Inferring from finetuned model - {FINETUNED_PATH}")
    sourcing_model = get_sourcing_model()
    controller = CyclicDualNeuralController.load_checkpoint(
        path=FINETUNED_PATH,
        sourcing_model=sourcing_model,
    )

    costs = []
    with torch.no_grad():
        for seed in tqdm(range(EVAL_SEEDS)):
            cost = controller.get_average_cost(
                sourcing_model=sourcing_model,
                sourcing_periods=EVAL_PERIODS,
                seed=seed,
            )
            costs.append(cost)
            logger.info(f"Inference seed {seed} cost: {cost:.4f}")

    mean_cost = torch.mean(torch.stack(costs))
    std_cost  = torch.std(torch.stack(costs))

    logger.info(f"Final mean cost: {mean_cost:.4f}, std: {std_cost:.4f}")
    print(f"Final mean: {mean_cost.item():.4f}")
    print(f"Final std:  {std_cost.item():.4f}")

def run_all() -> None:
    global REGULAR_LEAD_TIME, SHORTAGE_COST, DEMAND_HIGH, N_CYCLES, FINETUNED_PATH, _model_name

    grid = {
        "REGULAR_LEAD_TIME": [2, 3, 4],
        "SHORTAGE_COST":     [95, 495],
        "DEMAND_HIGH":       [4, 8],
        "N_CYCLES":          [3, 4],
    }

    combos = list(itertools.product(*grid.values()))
    total  = len(combos)
    print(f"\nrun_all: {total} combinations\n{'='*60}")

    for idx, (lt, sc, dh, nc) in enumerate(combos, 1):
        REGULAR_LEAD_TIME, SHORTAGE_COST, DEMAND_HIGH, N_CYCLES = lt, sc, dh, nc

        _model_name    = f"finetuned_lt{lt}_nc{nc}_sc{sc}_ec{EXPEDITED_ORDER_COST}_d{DEMAND_LOW}-{dh}.pt"
        FINETUNED_PATH = os.path.join(FINETUNED_DIR, _model_name)

        print(f"\n[{idx}/{total}] lt={lt}, nc={nc}, sc={sc}, dh={dh}")

        try:
            finetune()
        except Exception as e:
            print(f"  ERROR during finetune: {e} — skipping."); continue

        try:
            infer()
        except Exception as e:
            print(f"  ERROR during infer: {e} — skipping.")

    print(f"\n{'='*60}\nrun_all complete.")



def run_all_new(combos=None, retrain=False) -> None:
    """
    Run finetune+infer over an explicit list of parameter tuples.
    Each tuple is (REGULAR_LEAD_TIME, SHORTAGE_COST, DEMAND_HIGH, N_CYCLES)
                = (l_s,               b,             demand high,  cycle length).
    retrain=False reuses any saved model and only re-runs infer().
    """
    global REGULAR_LEAD_TIME, SHORTAGE_COST, DEMAND_HIGH, N_CYCLES, FINETUNED_PATH, _model_name

    if combos is None:
        combos = [
            # --- Group A: cells currently missing an NN value -------------------
            (4, 95,  4, 2),                     # n=2, l_s=4, b=95,  U(0,4)   [cyc-2 Model 9]
            (2, 495, 8, 3), (2, 95, 8, 3),      # n=3, l_s=2,        U(0,8)   [cyc-3 Models 3,4]
            (3, 495, 8, 3), (3, 95, 8, 3),      # n=3, l_s=3,        U(0,8)   [cyc-3 Models 7,8]

            # --- Group B: new rows you asked for: l_s=2, cycle length 5 and 6 ---
            *[(2, b, dh, n) for n in (5, 6) for b in (95, 495) for dh in (4, 8)],

            # --- Group C: extend l_s at fixed n to trace the phase sawtooth -----
            *[(ls, b, 4, 2) for ls in (5, 6, 7) for b in (95, 495)],   # n=2 sweep
            *[(ls, b, 4, 3) for ls in (4, 6)    for b in (95, 495)],   # n=3 sweep
        ]

    total = len(combos)
    print(f"\nrun_all: {total} combinations\n{'='*60}")

    for idx, (lt, sc, dh, nc) in enumerate(combos, 1):
        REGULAR_LEAD_TIME, SHORTAGE_COST, DEMAND_HIGH, N_CYCLES = lt, sc, dh, nc

        _model_name    = f"finetuned_lt{lt}_nc{nc}_sc{sc}_ec{EXPEDITED_ORDER_COST}_d{DEMAND_LOW}-{dh}.pt"
        FINETUNED_PATH = os.path.join(FINETUNED_DIR, _model_name)

        print(f"\n[{idx}/{total}] lt={lt}, nc={nc}, sc={sc}, dh={dh}")

        if not retrain and os.path.exists(FINETUNED_PATH):
            print(f"  model exists — skipping finetune: {_model_name}")
        else:
            try:
                finetune()
            except Exception as e:
                print(f"  ERROR during finetune: {e} — skipping."); continue

        try:
            infer()
        except Exception as e:
            print(f"  ERROR during infer: {e} — skipping.")

    print(f"\n{'='*60}\nrun_all complete.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Fine-tune CyclicDualNeuralController on a new cost/demand/cycle configuration"
    )
    parser.add_argument(
        "--finetune",
        action="store_true",
        help=f"Load {PRETRAINED_PATH} and fine-tune on the configured sourcing model",
    )
    parser.add_argument(
        "--infer",
        action="store_true",
        help=f"Load the finetuned checkpoint and run inference",
    )
    parser.add_argument("--run_all", action="store_true", help="Run finetune+infer for all parameter combinations")
    parser.add_argument("--run_all_new", action="store_true", help="Run finetune+infer for all parameter new combinations")
    args = parser.parse_args()

    if args.finetune:
        finetune()
    elif args.infer:
        infer()
    elif args.run_all:
        run_all()
    elif args.run_all_new:
        run_all_new()
    else:
        parser.print_help()
