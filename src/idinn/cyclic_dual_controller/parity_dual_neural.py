import copy
import logging
from datetime import datetime
from typing import List, Optional, Tuple, Union

import numpy as np
import torch
from tqdm import tqdm

from .base import BaseNeuralController
from ..sourcing_model import DualSourcingModel

logger = logging.getLogger()


class ParityDualNeuralController(torch.nn.Module, BaseNeuralController):
    """
    Period-aware neural network controller for cyclic dual-sourcing.

    Implements N separate networks — one per period in the cycle — trained
    jointly with a single optimizer. Each network receives the *actual
    realized state* at its period, so decisions at period t > 0 respond to
    demand that occurred in earlier periods of the same cycle.

    Network responsibilities
    ------------------------
    - ``network_0``   : state → (qr, qe)   2 heads, regular + expedited
    - ``network_t>0`` : state → (qe,)      1 head,  expedited only

    All networks share the same input features and hidden-layer architecture
    but have independent weights. The current cycle period is tracked
    internally via ``_period``, which auto-increments on each call to
    :meth:`predict` and resets to 0 at the start of :meth:`get_total_cost`.
    """

    def __init__(
        self,
        hidden_layers: List[int] = [128, 64, 32, 16, 8],
        activation: torch.nn.Module = torch.nn.CELU(alpha=1.0),
        n_cycles: int = 2,
    ) -> None:
        """
        Parameters
        ----------
        hidden_layers : list of int
            Number of neurons per hidden layer, shared across all period networks.
        activation : torch.nn.Module
            Activation function between hidden layers.
        n_cycles : int
            Number of periods per cycle. Must be >= 1.
        """
        super().__init__()

        assert n_cycles >= 1, "n_cycles must be >= 1"

        self.hidden_layers = hidden_layers
        self.activation = activation
        self.n_cycles = n_cycles
        self.networks: Optional[torch.nn.ModuleList] = None
        self.sourcing_model: Optional[DualSourcingModel] = None
        self._period: int = 0

    # ------------------------------------------------------------------
    # Architecture
    # ------------------------------------------------------------------

    def init_layers(self, regular_lead_time: int, expedited_lead_time: int) -> None:
        """
        Build one network per period in the cycle.

        All networks share the same ``hidden_layers`` architecture and input
        size. ``network_0`` has 2 output heads (qr, qe); all others have 1
        (qe only).

        Parameters
        ----------
        regular_lead_time : int
        expedited_lead_time : int
        """
        input_length = regular_lead_time + expedited_lead_time + 1

        def build_network(n_heads: int) -> torch.nn.Sequential:
            arch: List[torch.nn.Module] = [
                torch.nn.Linear(input_length, self.hidden_layers[0]),
                copy.deepcopy(self.activation),
            ]
            for i in range(len(self.hidden_layers) - 1):
                arch += [
                    torch.nn.Linear(self.hidden_layers[i], self.hidden_layers[i + 1]),
                    copy.deepcopy(self.activation),
                ]
            arch += [
                torch.nn.Linear(self.hidden_layers[-1], n_heads),
                torch.nn.ReLU(),
            ]
            return torch.nn.Sequential(*arch)

        networks = []
        for t in range(self.n_cycles):
            n_heads = 2 if t == 0 else 1
            networks.append(build_network(n_heads))

        self.networks = torch.nn.ModuleList(networks)

        logger.info(
            f"Initialized {self.n_cycles} period networks — "
            f"network_0: 2 heads (qr, qe); "
            f"networks 1..{self.n_cycles - 1}: 1 head (qe). "
            f"Input size: {input_length}."
        )

    # ------------------------------------------------------------------
    # Input preparation
    # ------------------------------------------------------------------

    def prepare_inputs(
        self,
        current_inventory: torch.Tensor,
        past_regular_orders: torch.Tensor,
        past_expedited_orders: torch.Tensor,
        sourcing_model: DualSourcingModel,
    ) -> torch.Tensor:
        """Assemble the input tensor from inventory and pipeline state."""
        regular_lead_time = sourcing_model.get_regular_lead_time()
        expedited_lead_time = sourcing_model.get_expedited_lead_time()

        current_inventory = self._check_current_inventory(current_inventory)
        past_regular_orders = self._check_past_orders(past_regular_orders, regular_lead_time)
        past_expedited_orders = self._check_past_orders(past_expedited_orders, expedited_lead_time)

        if expedited_lead_time > 0:
            inputs = torch.cat(
                [current_inventory, past_expedited_orders[:, -expedited_lead_time:]], dim=1
            )
        else:
            inputs = current_inventory

        if regular_lead_time > 0:
            inputs = torch.cat(
                [inputs, past_regular_orders[:, -regular_lead_time:]], dim=1
            )

        return inputs

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self, inputs: torch.Tensor, t: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Run the network for period ``t``.

        Uses a straight-through estimator to keep outputs integer-valued
        while preserving gradients for training.

        Parameters
        ----------
        inputs : torch.Tensor
            Input features, shape ``(batch, input_length)``.
        t : int
            Current period within the cycle.

        Returns
        -------
        qr : torch.Tensor  shape (batch, 1)  — zero for t > 0
        qe : torch.Tensor  shape (batch, 1)
        """
        if self.networks is None:
            raise AttributeError("Networks not initialized. Call `init_layers()` first.")

        h = self.networks[t](inputs)
        q = h - torch.frac(h).detach()  # straight-through estimator

        if t == 0:
            return q[:, [0]], q[:, [1]]
        else:
            return torch.zeros(q.shape[0], 1, device=q.device), q[:, [0]]

    # ------------------------------------------------------------------
    # Predict
    # ------------------------------------------------------------------

    def predict(
        self,
        current_inventory: Union[int, torch.Tensor],
        past_regular_orders: Optional[Union[List[int], torch.Tensor]] = None,
        past_expedited_orders: Optional[Union[List[int], torch.Tensor]] = None,
        output_tensor: bool = False,
    ) -> Union[Tuple[torch.Tensor, torch.Tensor], Tuple[int, int]]:
        """
        Return ``(qr, qe)`` for the current period and advance ``_period``.

        ``qr > 0`` only when ``_period == 0``; zero otherwise.

        Parameters
        ----------
        current_inventory : int or torch.Tensor
        past_regular_orders : list or torch.Tensor, optional
            Padded with zeros if shorter than ``regular_lead_time``.
        past_expedited_orders : list or torch.Tensor, optional
            Padded with zeros if shorter than ``expedited_lead_time``.
        output_tensor : bool, default False
            If True, return tensors; otherwise return ints.
        """
        if self.sourcing_model is None:
            raise AttributeError("The controller is not trained.")

        t = self._period
        inputs = self.prepare_inputs(
            current_inventory,
            past_regular_orders,
            past_expedited_orders,
            sourcing_model=self.sourcing_model,
        )
        qr, qe = self.forward(inputs, t)
        self._period = (self._period + 1) % self.n_cycles

        if output_tensor:
            return qr, qe
        return int(qr.item()), int(qe.item())

    # ------------------------------------------------------------------
    # Cost
    # ------------------------------------------------------------------

    def get_last_cost(self, sourcing_model: DualSourcingModel) -> torch.Tensor:
        """Calculate the cost for the latest period."""
        current_inventory = sourcing_model.get_current_inventory()
        return (
            sourcing_model.get_regular_order_cost() * sourcing_model.get_last_regular_order()
            + sourcing_model.get_expedited_order_cost() * sourcing_model.get_last_expedited_order()
            + sourcing_model.get_holding_cost() * torch.relu(current_inventory)
            + sourcing_model.get_shortage_cost() * torch.relu(-current_inventory)
        )

    def get_total_cost(
        self,
        sourcing_model: DualSourcingModel,
        sourcing_periods: int,
        seed: Optional[int] = None,
    ) -> torch.Tensor:
        """
        Total cost over ``sourcing_periods`` cycles (``n_cycles`` real periods each).

        Resets ``_period`` to 0 and calls ``predict`` once per real period,
        so each network sees the actual post-demand state at its period.

        Parameters
        ----------
        sourcing_model : DualSourcingModel
        sourcing_periods : int
            Number of cycles to simulate.
        seed : int, optional
        """
        sourcing_model.reset()
        self._period = 0

        if seed is not None:
            torch.manual_seed(seed)

        total_cost = torch.tensor(0.0)
        for _ in range(sourcing_periods):
            for _ in range(self.n_cycles):
                current_inventory = sourcing_model.get_current_inventory()
                past_regular_orders = sourcing_model.get_past_regular_orders()
                past_expedited_orders = sourcing_model.get_past_expedited_orders()

                qr, qe = self.predict(
                    current_inventory,
                    past_regular_orders,
                    past_expedited_orders,
                    output_tensor=True,
                )
                sourcing_model.order(qr, qe)
                total_cost += self.get_last_cost(sourcing_model).mean()

        return total_cost

    def get_average_cost(
        self,
        sourcing_model: DualSourcingModel,
        sourcing_periods: int,
        seed: Optional[int] = None,
    ) -> torch.Tensor:
        """Average per-period cost over ``sourcing_periods`` cycles."""
        return (
            self.get_total_cost(sourcing_model, sourcing_periods, seed)
            / (sourcing_periods * self.n_cycles)
        )

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def fit(
        self,
        sourcing_model: DualSourcingModel,
        sourcing_periods: int,
        epochs: int,
        validation_sourcing_periods: int = 1000,
        validation_freq: int = 50,
        log_freq: int = 10,
        init_inventory_freq: int = 4,
        init_inventory_lr: float = 1e-1,
        parameters_lr: float = 1e-4,
        seed: Optional[int] = None,
        checkpoint_path: Optional[str] = None,
    ) -> None:
        """
        Train all N period networks jointly using a single Adam optimizer.

        Gradients from the full-cycle cost flow back through all networks
        that participated in that cycle, so each network is updated with
        awareness of downstream period costs.

        Parameters
        ----------
        sourcing_model : DualSourcingModel
        sourcing_periods : int
            Number of cycles per training epoch.
        epochs : int
            Number of training epochs.
        validation_sourcing_periods : int, default 1000
            Cycles used per validation run.
        validation_freq : int, default 50
            Run validation every N epochs.
        log_freq : int, default 10
            Log training cost every N epochs.
        init_inventory_freq : int, default 4
            Update ``init_inventory`` every N epochs; update NN weights otherwise.
        init_inventory_lr : float, default 1e-1
            Learning rate for the ``init_inventory`` parameter.
        parameters_lr : float, default 1e-4
            Learning rate for the NN parameters (all N networks).
        seed : int, optional
        checkpoint_path : str, optional
            If provided, saves the best checkpoint here after training.
        """
        assert validation_freq is not None, "validation_freq cannot be None"
        assert validation_freq <= epochs, "validation_freq must be <= epochs"

        self.sourcing_model = sourcing_model

        if seed is not None:
            torch.manual_seed(seed)

        if self.networks is None:
            self.init_layers(
                regular_lead_time=sourcing_model.get_regular_lead_time(),
                expedited_lead_time=sourcing_model.get_expedited_lead_time(),
            )

        start_time = datetime.now()
        logger.info(f"Starting ParityDualNeuralController training at {start_time}")
        logger.info(
            f"n_cycles={self.n_cycles} — {self.n_cycles} networks trained jointly. "
            f"batch_size={sourcing_model.batch_size}, "
            f"demand={sourcing_model.demand_generator.__class__.__name__}"
        )
        logger.info(
            f"epochs={epochs}, sourcing_periods={sourcing_periods}, "
            f"parameters_lr={parameters_lr}, init_inventory_lr={init_inventory_lr}"
        )

        # Single optimizer covers all N networks via self.parameters() (ModuleList)
        optimizer_parameters = torch.optim.Adam(self.parameters(), lr=parameters_lr)
        optimizer_init_inventory = torch.optim.RMSprop(
            [sourcing_model.init_inventory], lr=init_inventory_lr
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer_parameters, T_max=epochs, eta_min=1e-5
        )

        N_VAL_SEEDS = 10
        min_loss = np.inf
        best_state = None
        best_init_inventory = sourcing_model.init_inventory.item()

        for epoch in tqdm(range(epochs)):
            optimizer_parameters.zero_grad()
            optimizer_init_inventory.zero_grad()
            sourcing_model.reset()

            train_loss = self.get_total_cost(sourcing_model, sourcing_periods)
            train_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)

            optimizer_parameters.step()
            optimizer_init_inventory.step()
            scheduler.step()

            if epoch % validation_freq == 0:
                with torch.no_grad():
                    val_losses = [
                        self.get_total_cost(sourcing_model, validation_sourcing_periods, seed=s)
                        for s in range(N_VAL_SEEDS)
                    ]
                eval_loss = torch.stack(val_losses).mean()
                logger.info(
                    f"Epoch {epoch}/{epochs}"
                    f" - Validation cost: {eval_loss / (validation_sourcing_periods * self.n_cycles):.4f}"
                )
                if eval_loss < min_loss:
                    min_loss = eval_loss
                    best_state = self.state_dict()
                    # Snapshot init_inventory at the same epoch as the best NN weights,
                    # so the checkpoint always stores a validated (weights, init_inventory) pair.
                    best_init_inventory = sourcing_model.init_inventory.item()

            if epoch % log_freq == 0:
                end_time = datetime.now()
                per_epoch_time = (end_time - start_time).total_seconds() / (epoch + 1)
                remaining = (epochs - epoch) * per_epoch_time
                logger.info(
                    f"Epoch {epoch}/{epochs}"
                    f" - Training cost: {train_loss / (sourcing_periods * self.n_cycles):.4f}"
                    f" - Per epoch: {per_epoch_time:.2f}s"
                    f" - Est. remaining: {int(remaining)}s"
                )

        if best_state is not None:
            self.load_state_dict(best_state)
            sourcing_model.init_inventory.data.fill_(best_init_inventory)

        end_time = datetime.now()
        logger.info(f"Training completed at {end_time}, duration: {end_time - start_time}")
        logger.info(
            f"Final best cost (avg over {N_VAL_SEEDS} seeds): "
            f"{min_loss / (validation_sourcing_periods * self.n_cycles):.4f}"
        )

        if checkpoint_path:
            self.save_checkpoint(checkpoint_path)

    # ------------------------------------------------------------------
    # Checkpoint
    # ------------------------------------------------------------------

    def save_checkpoint(self, path: str) -> None:
        """
        Save model checkpoint.

        Stores ``model_state_dict`` (all N networks via ``ModuleList``),
        ``hidden_layers``, ``n_cycles``, and ``init_inventory``.
        """
        import os
        if os.path.dirname(path):
            os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(
            {
                "model_state_dict": self.state_dict(),
                "hidden_layers": self.hidden_layers,
                "n_cycles": self.n_cycles,
                "init_inventory": self.sourcing_model.init_inventory.item(),
            },
            path,
        )
        logger.info(f"Checkpoint saved to {path}")

    @classmethod
    def load_checkpoint(
        cls, path: str, sourcing_model: DualSourcingModel
    ) -> "ParityDualNeuralController":
        """
        Load a saved checkpoint for inference.

        The ``sourcing_model`` must have the same ``regular_lead_time`` and
        ``expedited_lead_time`` as during training.
        """
        checkpoint = torch.load(path, map_location="cpu")
        controller = cls(
            hidden_layers=checkpoint["hidden_layers"],
            n_cycles=checkpoint["n_cycles"],
        )
        controller.init_layers(
            regular_lead_time=sourcing_model.get_regular_lead_time(),
            expedited_lead_time=sourcing_model.get_expedited_lead_time(),
        )
        controller.load_state_dict(checkpoint["model_state_dict"])
        controller.sourcing_model = sourcing_model
        sourcing_model.init_inventory.data.fill_(checkpoint["init_inventory"])
        logger.info(f"Checkpoint loaded from {path}")
        return controller

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------

    def reset(self) -> None:
        """Reset weights, sourcing model reference, and period counter."""
        self.networks = None
        self.sourcing_model = None
        self._period = 0
