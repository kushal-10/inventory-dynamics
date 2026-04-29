import logging
from datetime import datetime
from itertools import product
from typing import Dict as TypingDict
from typing import List as TypingList
from typing import Optional, Tuple, Union, no_type_check

import numpy as np
import torch
from numba import njit, types  # type: ignore
from numba.typed import Dict, List
from tqdm import tqdm

from ..demand import UniformDemand
from ..sourcing_model import DualSourcingModel
from .base import BaseDPController

logger = logging.getLogger()


class DynamicProgrammingParityController(BaseDPController):
    """
    Dynamic programming controller with a period-aware (parity) state.

    The state includes a parity index t ∈ {0, ..., N-1} tracking the current
    position within the N-period cycle. This lets the value function assign
    distinct costs to the same (ip, pipeline) depending on whether a regular
    order can be placed (t=0) or not (t>0), making the policy strictly more
    accurate than the cycle-unrolled formulation.

    State layout : (t, ip, pipeline[0], ..., pipeline[dim-1])
    Action layout: (qr, qe)  —  qr > 0 only when t == 0; qr = 0 for t > 0.

    The controller tracks the current period internally via ``_period``, which
    is auto-incremented on every call to :meth:`predict` and reset to 0 at
    the start of :meth:`get_total_cost`.
    """

    def __init__(self, cycle_length: int = 2) -> None:
        if cycle_length not in (1, 2, 3):
            raise ValueError("cycle_length must be 1, 2, or 3")
        self.cycle_length = cycle_length
        self.sourcing_model = None
        self.qf = None
        self.vf = None
        self._period: int = 0
        logger.info(
            f"Initialized DynamicProgrammingParityController with cycle_length={cycle_length}"
        )

    # ------------------------------------------------------------------
    # Single unified Bellman update (period-aware)
    # ------------------------------------------------------------------

    @staticmethod
    @njit
    def _vf_update(
        n: int,
        demand_prob: TypingDict[int, float],
        min_demand: int,
        max_demand: int,
        ce: float,
        h: float,
        b: float,
        state: Tuple[int, ...],
        vf: TypingDict[Tuple[int, ...], float],
        actions: TypingList[Tuple[int, int]],
    ) -> Tuple[float, Optional[Tuple[int, int]]]:
        """
        Single-period Bellman update for any period t within an N-period cycle.

        The current period t is read from ``state[0]``. The caller is responsible
        for passing the correct ``actions`` list:
        - period 0  → (qr, qe) pairs where qr ≥ 0
        - period t>0 → (0, qe) pairs only

        State layout: (t, ip, pipeline[0], ..., pipeline[dim-1])
        Next state  : ((t+1) % n, ipe, pipeline[1:], qr)

        The inventory cost follows the same convention as the cycle-unrolled DP:
        it is applied to ``ipe - pipeline[0]``, i.e. inventory after expedited
        arrival and demand but before the regular pipeline arrival.

        Parameters
        ----------
        n : int
            Cycle length.
        demand_prob : numba Dict[int, float]
            Probability mass for each demand realisation.
        min_demand, max_demand : int
            Support bounds of the demand distribution.
        ce : float
            Per-unit cost of an expedited order.
        h : float
            Per-unit holding cost.
        b : float
            Per-unit shortage (backlog) cost.
        state : tuple of int
            Current state (t, ip, pipeline...) of length lr + 1.
        vf : numba Dict[tuple, float]
            Current value function estimate.
        actions : numba List of (int, int)
            Candidate (qr, qe) action pairs for this period.

        Returns
        -------
        best_cost : float
        best_action : (qr, qe) or None
        """
        t = state[0]
        t_next = (t + 1) % n

        best_cost = 10e9
        best_action = None

        for qr, qe in actions:
            immediate_cost = qe * ce
            expected_cost = 0.0
            valid = True

            # state[1] = ip, state[2] = pipeline[0] (arrives this period)
            ip_new = state[1] + qe + state[2]

            for dem in range(int(min_demand), int(max_demand) + 1):
                ipe = int(ip_new) - dem

                # Shift pipeline: drop pipeline[0], append new regular order
                state_next = (t_next, ipe) + state[3:] + (qr,)

                if state_next not in vf:
                    valid = False
                    break

                inv = ipe - state[2]
                inv_cost = inv * h if inv >= 0 else -inv * b
                expected_cost += demand_prob[dem] * (inv_cost + vf[state_next])

            if valid and (immediate_cost + expected_cost) < best_cost:
                best_cost = immediate_cost + expected_cost
                best_action = (qr, qe)

        return best_cost, best_action

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _get_basestock_ub(
        exp_demand: float, lead_time: int, support: float, h: float, b: float
    ) -> float:
        """Upper bound on the base-stock level via Hoeffding's inequality."""
        n = lead_time + 1
        base_stock_ub = n * exp_demand + support * np.sqrt(n * np.log(1 + b / h) / 2)
        return np.ceil(base_stock_ub)

    # ------------------------------------------------------------------
    # Fit
    # ------------------------------------------------------------------

    @no_type_check
    def fit(
        self,
        sourcing_model: DualSourcingModel,
        max_iterations: int = 1000000,
        tolerance: float = 10e-8,
        validation_freq: int = 100,
        log_freq: int = 100,
    ) -> None:
        """
        Fit the controller to the given sourcing model.

        Parameters
        ----------
        sourcing_model : DualSourcingModel
            The sourcing model to fit the controller to.
        max_iterations : int, default 1000000
            Maximum number of value-iteration sweeps.
        tolerance : float, default 10e-8
            Convergence threshold on the change in average value.
        validation_freq : int, default 100
            How often (in iterations) to check the convergence criterion.
        log_freq : int, default 100
            How often (in iterations) to log the current value.
        """
        self.sourcing_model = sourcing_model

        if not isinstance(sourcing_model.demand_generator, UniformDemand):
            raise ValueError(
                "DynamicProgrammingParityController only supports uniform demand."
            )
        if sourcing_model.expedited_lead_time != 0:
            raise ValueError(
                "DynamicProgrammingParityController only supports expedited_lead_time = 0."
            )

        start_time = datetime.now()
        logger.info(f"Starting parity DP at {start_time}")
        logger.info(
            f"Sourcing model: batch_size={sourcing_model.batch_size}, "
            f"lead_time={sourcing_model.lead_time}, "
            f"demand={sourcing_model.demand_generator.__class__.__name__}"
        )
        logger.info(
            f"Training: max_iterations={max_iterations}, tolerance={tolerance}, "
            f"cycle_length={self.cycle_length}"
        )

        min_demand = int(sourcing_model.demand_generator.get_min_demand())
        max_demand = int(sourcing_model.demand_generator.get_max_demand())
        exp_demand = (max_demand + min_demand) / 2.0
        support = max_demand - min_demand
        h = sourcing_model.get_holding_cost()
        b = sourcing_model.get_shortage_cost()
        ce = sourcing_model.get_expedited_order_cost()
        le = sourcing_model.get_expedited_lead_time()
        lr = sourcing_model.get_regular_lead_time()
        n = self.cycle_length

        base_e = DynamicProgrammingParityController._get_basestock_ub(
            exp_demand, le, support, h, b
        )
        base_r = DynamicProgrammingParityController._get_basestock_ub(
            exp_demand, lr, support, h, b
        )
        min_ip = int(min(base_r, base_e) - max_demand)
        max_ip = int(max(n*base_r, base_e))
        max_order = max_ip + min_ip

        dim_pipeline = lr - le - 1

        demand_prob = Dict.empty(key_type=types.int64, value_type=types.float64)
        for k, v in sourcing_model.demand_generator.enumerate_support().items():
            demand_prob[k] = v

        # State space: (t, ip, pipeline...) — N times larger than the period-agnostic DP
        states_ = list(
            product(
                range(n),                                              # t ∈ {0, ..., N-1}
                range(-abs(min_ip), max_ip + 1),                          # ip
                *(range(int(max_demand) + 1),) * int(dim_pipeline),  # pipeline entries
            )
        )
        states = List()
        for s in states_:
            states.append(s)

        # Period-0 actions: qr can be non-zero
        actions_0_ = list(product(range(max_order), repeat=2))
        actions_0 = List()
        for a in actions_0_:
            actions_0.append(a)

        # Period t>0 actions: qr is always 0, only qe varies
        actions_t_ = [(0, qe) for qe in range(max_order)]
        actions_t = List()
        for a in actions_t_:
            actions_t.append(a)

        # Value function keyed on states of length lr + 1
        vf_ = {s: 1.0 for s in states_}
        vf = Dict.empty(
            key_type=types.UniTuple(types.int64, lr + 1), value_type=types.float64
        )
        for k, v in vf_.items():
            vf[k] = v

        all_values = np.zeros(max_iterations, dtype=float)
        these_values = np.zeros(len(states))
        iteration_arr = []
        value_arr = []
        qf = {}
        val = 0

        for iteration in tqdm(range(max_iterations)):
            for idx, state in enumerate(states):
                acts = actions_0 if state[0] == 0 else actions_t
                these_values[idx] = DynamicProgrammingParityController._vf_update(
                    n, demand_prob, min_demand, max_demand, ce, h, b, state, vf, acts
                )[0]
            for idx, state in enumerate(states):
                vf[state] = these_values[idx]

            iter_vals = np.array([v for v in vf.values() if v < 10e8])
            this_average = np.mean(iter_vals)
            val = this_average / (iteration + 1)
            all_values[iteration] = val

            if iteration > 1 and iteration % log_freq == 0:
                logger.info(
                    f"Epoch {iteration}/{max_iterations} - Value: {all_values[iteration]:.4f}"
                )

            if iteration > 1 and iteration % validation_freq == 0:
                iteration_arr.append(iteration)
                value_arr.append(all_values[iteration])
                delta = all_values[iteration - 1] - all_values[iteration]
                if delta <= tolerance:
                    for state in states:
                        acts = actions_0 if state[0] == 0 else actions_t
                        qa = DynamicProgrammingParityController._vf_update(
                            n, demand_prob, min_demand, max_demand, ce, h, b, state, vf, acts
                        )[1]
                        if qa is not None:
                            qf[state] = qa
                    break

        self.qf = qf
        self.vf = val
        self._period = 0

        end_time = datetime.now()
        logger.info(f"Parity DP completed at {end_time}, duration: {end_time - start_time}")
        logger.info(
            f"Final best cost: "
            f"{self.get_average_cost(self.sourcing_model, sourcing_periods=1000, seed=42):.4f}"
        )

    # ------------------------------------------------------------------
    # Predict
    # ------------------------------------------------------------------

    def predict(
        self,
        current_inventory: Union[int, torch.Tensor],
        past_regular_orders: Optional[Union[TypingList[int], torch.Tensor]] = None,
        past_expedited_orders: Optional[Union[TypingList[int], torch.Tensor]] = None,
        output_tensor: bool = False,
    ) -> Union[Tuple[torch.Tensor, torch.Tensor], Tuple[int, int]]:
        """
        Return the action for the current period and advance the internal period counter.

        The key into the policy table is ``(t, ip + pipeline[0], pipeline[1:])``,
        where ``t = self._period``. After each call ``_period`` increments
        mod ``cycle_length``.

        Parameters
        ----------
        current_inventory : int or torch.Tensor
            Current on-hand inventory.
        past_regular_orders : list or torch.Tensor, optional
            Past regular orders. Padded with zeros if shorter than ``regular_lead_time``.
        past_expedited_orders : list or torch.Tensor, optional
            Ignored. Expedited lead time is assumed to be 0.
        output_tensor : bool, default False
            If True, return a 2-tuple of ``torch.Tensor`` objects ``(qr, qe)``.

        Returns
        -------
        (qr, qe) : tuple of int or torch.Tensor
        """
        if self.sourcing_model is None:
            raise AttributeError("The controller is not trained.")

        lr = self.sourcing_model.get_regular_lead_time()
        t = self._period

        current_inventory = self._check_current_inventory(current_inventory)
        past_regular_orders = self._check_past_orders(past_regular_orders, lr)

        first = (
            current_inventory.squeeze()
            + past_regular_orders.squeeze()[-lr]
        )
        second = past_regular_orders.squeeze()[-lr + 1:]
        key = tuple([t, int(first)] + second.int().tolist())

        action = self.qf[key]  # (qr, qe)
        self._period = (self._period + 1) % self.cycle_length

        if output_tensor:
            return tuple(torch.tensor([[v]]) for v in action)
        return action

    # ------------------------------------------------------------------
    # Cost
    # ------------------------------------------------------------------

    def get_last_cost(self, sourcing_model: DualSourcingModel) -> torch.Tensor:
        """Calculate the cost for the latest period."""
        last_regular_q = sourcing_model.get_last_regular_order()
        last_expedited_q = sourcing_model.get_last_expedited_order()
        regular_order_cost = sourcing_model.get_regular_order_cost()
        expedited_order_cost = sourcing_model.get_expedited_order_cost()
        holding_cost = sourcing_model.get_holding_cost()
        shortage_cost = sourcing_model.get_shortage_cost()
        current_inventory = sourcing_model.get_current_inventory()
        return (
            regular_order_cost * last_regular_q
            + expedited_order_cost * last_expedited_q
            + holding_cost * torch.relu(current_inventory)
            + shortage_cost * torch.relu(-current_inventory)
        )

    @no_type_check
    def get_total_cost(
        self,
        sourcing_model: DualSourcingModel,
        sourcing_periods: int,
        seed: Optional[int] = None,
    ) -> torch.Tensor:
        """
        Calculate the total cost over ``sourcing_periods`` cycles.

        Resets ``_period`` to 0 before evaluation. Each cycle consists of
        ``cycle_length`` individual sourcing periods; ``predict`` is called
        once per real period and handles period tracking internally.

        Parameters
        ----------
        sourcing_model : DualSourcingModel
        sourcing_periods : int
            Number of cycles (each of length ``cycle_length``) to simulate.
        seed : int, optional
        """
        if seed is not None:
            torch.manual_seed(seed)

        self._period = 0
        total_cost = torch.tensor(0.0)

        for _ in tqdm(range(sourcing_periods)):
            for _ in range(self.cycle_length):
                current_inventory = sourcing_model.get_current_inventory()
                past_regular_orders = sourcing_model.get_past_regular_orders()
                past_expedited_orders = sourcing_model.get_past_expedited_orders()

                # predict returns (qr, qe) and auto-increments _period
                actions = self.predict(
                    current_inventory,
                    past_regular_orders,
                    past_expedited_orders,
                    output_tensor=True,
                )
                sourcing_model.order(actions[0], actions[1])
                total_cost += self.get_last_cost(sourcing_model).mean()

        return total_cost

    @no_type_check
    def get_average_cost(
        self,
        sourcing_model: DualSourcingModel,
        sourcing_periods: int,
        seed: Optional[int] = None,
    ) -> torch.Tensor:
        """Calculate the average per-period cost."""
        return (
            self.get_total_cost(sourcing_model, sourcing_periods, seed)
            / (sourcing_periods * self.cycle_length)
        )

    def reset(self) -> None:
        self.qf = None
        self.vf = None
        self.sourcing_model = None
        self._period = 0