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

from abc import ABCMeta, abstractmethod

import torch

from typing import Optional, Union

import torch



class BaseSourcingModel:
    def __init__(
        self,
        holding_cost: float,
        shortage_cost: float,
        init_inventory: float,
        demand_generator: Union[UniformDemand, CustomDemand],
        batch_size: int,
        lead_time: Optional[int] = None,
        regular_lead_time: Optional[int] = None,
        expedited_lead_time: Optional[int] = None,
        regular_order_cost: Optional[float] = None,
        expedited_order_cost: Optional[float] = None,
    ):
        self.holding_cost = holding_cost
        self.shortage_cost = shortage_cost
        self.init_inventory = torch.tensor(
            [init_inventory], requires_grad=True, dtype=torch.float
        )
        self.batch_size = batch_size
        self.lead_time = lead_time
        self.regular_lead_time = regular_lead_time
        self.expedited_lead_time = expedited_lead_time
        self.regular_order_cost = regular_order_cost
        self.expedited_order_cost = expedited_order_cost
        self.demand_generator = demand_generator
        self.reset()

    def reset(self, batch_size: Optional[int] = None) -> None:
        if batch_size is not None and self.batch_size != batch_size:
            self.batch_size = batch_size

        self.past_inventories = self.get_init_inventory().repeat(self.batch_size, 1)
        self.past_demands = torch.zeros(self.batch_size, 1)

        if self.lead_time is not None:
            self.past_orders = torch.zeros(self.batch_size, 1)

        elif (
            self.regular_lead_time is not None and self.expedited_lead_time is not None
        ):
            if self.regular_lead_time < self.expedited_lead_time:
                raise ValueError(
                    "`regular_lead_time` must be greater than or equal to expedited_lead_time."
                )
            self.past_regular_orders = torch.zeros(self.batch_size, 1)
            self.past_expedited_orders = torch.zeros(self.batch_size, 1)
        else:
            raise ValueError(
                "Either `lead_time` or (`regular_lead_time` and `expedited_lead_time`) must be provided."
            )

    def get_holding_cost(self) -> float:
        return self.holding_cost

    def get_shortage_cost(self) -> float:
        return self.shortage_cost

    def get_init_inventory(self) -> torch.Tensor:
        init_inventory = (
            self.init_inventory - torch.frac(self.init_inventory).clone().detach()
        )
        return init_inventory

    def get_past_inventories(self) -> torch.Tensor:
        return self.past_inventories

    def get_past_demands(self) -> torch.Tensor:
        return self.past_demands

    def get_current_inventory(self) -> torch.Tensor:
        # Keep dim when slicing past_inventories
        # https://stackoverflow.com/questions/57237352/why-does-torch-slice-lose-dimension
        # https://discuss.pytorch.org/t/solved-simple-question-about-keep-dim-when-slicing-the-tensor/9280
        return self.past_inventories[:, [-1]]


class SingleSourcingModel(BaseSourcingModel):
    def __init__(
        self,
        lead_time: int,
        holding_cost: float,
        shortage_cost: float,
        init_inventory: float,
        demand_generator: Union[UniformDemand, CustomDemand],
        batch_size: int = 1,
    ):
        """
        Parameters
        ----------
        lead_time : int
            The lead time for orders.
        holding_cost : float
            The cost of holding inventory.
        shortage_cost : float
            The cost of inventory shortage.
        init_inventory : float
            The initial inventory.
        demand_generator : Demand
        batch_size : int, optional
            The batch size for orders. default is 1.
        """
        super().__init__(
            lead_time=lead_time,
            holding_cost=holding_cost,
            shortage_cost=shortage_cost,
            init_inventory=init_inventory,
            batch_size=batch_size,
            demand_generator=demand_generator,
        )

    def get_lead_time(self) -> int:
        if self.lead_time is None:
            raise ValueError("`lead_time` is not set")

        return self.lead_time

    def get_past_orders(self) -> torch.Tensor:
        return self.past_orders

    def order(self, q: torch.Tensor, seed: Optional[int] = None) -> None:
        """
        Orders items to the inventory and update the inventory with generated demands.

        Parameters
        ----------
        q : torch.Tensor
            The quantity of items to order.
        seed : int, optional
            Random seed for reproducibility.
        """
        if seed is not None:
            torch.manual_seed(seed)

        if self.lead_time is None:
            raise ValueError("`lead_time` is not set")

        # Current orders are added to past_orders
        self.past_orders = torch.cat([self.past_orders, q], dim=1)
        # Past orders arrived, if past orders are not available, then arrived order is 0
        if self.past_orders.shape[1] >= 1 + self.lead_time:
            arrived_order = self.past_orders[:, [-1 - self.lead_time]]
        else:
            arrived_order = torch.zeros(self.batch_size, 1)
        # Generate current demand
        current_demand = self.demand_generator.sample(self.batch_size)
        # Current demand are added to past_demands
        self.past_demands = torch.cat([self.past_demands, current_demand], dim=1)
        # Update inventory
        current_inventory = (
            self.get_current_inventory() + arrived_order - current_demand
        )
        # Current inventories are added to past_inventories
        self.past_inventories = torch.cat(
            [self.past_inventories, current_inventory], dim=1
        )


class DualSourcingModel(BaseSourcingModel):
    def __init__(
        self,
        regular_lead_time: int,
        expedited_lead_time: int,
        regular_order_cost: float,
        expedited_order_cost: float,
        holding_cost: float,
        shortage_cost: float,
        init_inventory: float,
        demand_generator: Union[UniformDemand, CustomDemand],
        batch_size: int = 1,
    ):
        """
        Parameters
        ----------
        regular_lead_time : int
            The lead time for regular orders.
        expedited_lead_time : int
            The lead time for expedited orders.
        regular_order_cost : float
            The cost of placing a regular order.
        expedited_order_cost : float
            The cost of placing an expedited order.
        holding_cost : float
            The cost of holding inventory.
        shortage_cost : float
            The cost of shortage.
        init_inventory : float
            The initial inventory.
        batch_size : int, default is 1
            The batch size for orders.
        demand : Iterable, torch.Tensor, np.array, or pd.Series, optional
            The array for outputting values of demands.
        demand_distribution : str, default is `uniform`.
            Distribution for generated demand when `demand` is not specified.
        demand_low : int, default is 1.
            Lower bound for generated demand when `demand` is not specified.
        demand_high : int, default is 4.
            Higher bound for generated demand when `demand` is not specified.
        """
        super().__init__(
            regular_lead_time=regular_lead_time,
            expedited_lead_time=expedited_lead_time,
            regular_order_cost=regular_order_cost,
            expedited_order_cost=expedited_order_cost,
            holding_cost=holding_cost,
            shortage_cost=shortage_cost,
            init_inventory=init_inventory,
            batch_size=batch_size,
            demand_generator=demand_generator,
        )

    def get_past_regular_orders(self) -> torch.Tensor:
        return self.past_regular_orders

    def get_past_expedited_orders(self) -> torch.Tensor:
        return self.past_expedited_orders

    def get_last_regular_order(self) -> torch.Tensor:
        return self.past_regular_orders[:, [-1]]

    def get_last_expedited_order(self) -> torch.Tensor:
        return self.past_expedited_orders[:, [-1]]

    def get_regular_lead_time(self) -> int:
        if self.regular_lead_time is None:
            raise ValueError("`regular_lead_time` is not set")

        return self.regular_lead_time

    def get_expedited_lead_time(self) -> int:
        if self.expedited_lead_time is None:
            raise ValueError("`expedited_lead_time` is not set")

        return self.expedited_lead_time

    def get_regular_order_cost(self) -> float:
        if self.regular_order_cost is None:
            raise ValueError("Regular order cost is not set")

        return self.regular_order_cost

    def get_expedited_order_cost(self) -> float:
        if self.expedited_order_cost is None:
            raise ValueError("Expedited order cost is not set")

        return self.expedited_order_cost

    def order(
        self,
        regular_q: torch.Tensor,
        expedited_q: torch.Tensor,
        seed: Optional[int] = None,
    ) -> None:
        """
        Orders items to the inventory and update the inventory with generated demands.

        Parameters
        ----------
        regular_q : torch.Tensor
            The quantity of items to order from the regular supplier.
        expedited_q : torch.Tensor
            The quantity of items to order from the expedited supplier.
        seed : int, optional
            Random seed for reproducibility.
        """
        if seed is not None:
            torch.manual_seed(seed)

        if self.regular_lead_time is None:
            raise ValueError("`regular_lead_time` is not set")
        if self.expedited_lead_time is None:
            raise ValueError("`expedited_lead_time` is not set")

        if not isinstance(regular_q, torch.Tensor):
            regular_q = torch.tensor([[regular_q]])
        if not isinstance(expedited_q, torch.Tensor):
            expedited_q = torch.tensor([[expedited_q]])

        # Current regular order are added to past_regular_orders
        self.past_regular_orders = torch.cat(
            [self.past_regular_orders, regular_q], dim=1
        )
        # Current expedited order are added to past_expedited_orders
        self.past_expedited_orders = torch.cat(
            [self.past_expedited_orders, expedited_q], dim=1
        )
        # Past regular orders arrived,
        # if past regular orders are not available, then arrived order is 0
        if self.past_regular_orders.shape[1] >= 1 + self.regular_lead_time:
            arrived_regular_orders = self.past_regular_orders[
                :, [-1 - self.regular_lead_time]
            ]
        else:
            arrived_regular_orders = torch.zeros(self.batch_size, 1)
        # Past expedited orders arrived,
        # if past expedited orders are not available, then arrived order is 0
        if self.past_expedited_orders.shape[1] >= 1 + self.expedited_lead_time:
            arrived_expedited_orders = self.past_expedited_orders[
                :, [-1 - self.expedited_lead_time]
            ]
        else:
            arrived_expedited_orders = torch.zeros(self.batch_size, 1)
        # Generate current demand
        current_demand = self.demand_generator.sample(self.batch_size)
        # Current demand are added to past_demands
        self.past_demands = torch.cat([self.past_demands, current_demand], dim=1)
        # Update inventory
        current_inventory = (
            self.get_current_inventory()
            + arrived_expedited_orders
            + arrived_regular_orders
            - current_demand
        )
        self.past_inventories = torch.cat(
            [self.past_inventories, current_inventory], dim=1
        )


class BaseDemand(metaclass=ABCMeta):
    @abstractmethod
    def sample(self, batch_size: int) -> torch.Tensor:
        """
        Generate demand for one period.

        Parameters
        ----------
        batch_size: int
            Size of generated demands which should correspond to the batch size or the number of SKUs.
        """
        pass

    @abstractmethod
    def enumerate_support(self) -> dict:
        pass

    @abstractmethod
    def get_min_demand(self) -> int:
        pass

    @abstractmethod
    def get_max_demand(self) -> int:
        pass


class UniformDemand(BaseDemand):
    def __init__(self, low: int, high: int):
        self.distribution = torch.distributions.Uniform(low=low, high=high + 1)
        self.demand_prob = 1 / (high - low + 1)
        self.min_demand = low
        self.max_demand = high

    def sample(self, batch_size: int, batch_width: int = 1) -> torch.Tensor:
        return self.distribution.sample([batch_size, batch_width]).int()

    def enumerate_support(self) -> dict:
        return {
            x: 1 / (self.max_demand + 1 - self.min_demand)
            for x in range(self.min_demand, self.max_demand + 1)
        }

    def get_min_demand(self) -> int:
        return self.min_demand

    def get_max_demand(self) -> int:
        return self.max_demand


class CustomDemand(BaseDemand):
    def __init__(self, demand_prob: dict[int, float]):
        from math import isclose

        # All demand values should be int
        for key in demand_prob:
            if not isinstance(key, int):
                raise TypeError(f"Demand values '{key}' is not an integer.")
        # All demand probabilities should be float
        for value in demand_prob.values():
            if not isinstance(value, (int, float)):
                raise TypeError(f"Demand probabilities '{value}' is not a float.")
        # Sum of probabilities should be close to 1
        total = sum(demand_prob.values())
        if not isclose(total, 1, abs_tol=1e-3):
            raise ValueError(
                f"The sum of demand probablities is {total}, which is not close to 1."
            )

        self.demand_prob = demand_prob

    def sample(self, batch_size: int, batch_width: int = 1) -> torch.Tensor:
        """
        Generate demand for one period.

        Parameters
        ----------
        batch_size: int
            Size of generated demands which should correspond to the batch size or the number of SKUs. If the size does not match the dimension of the elements from `demand_history`, demand will be upsampled or downsampled to match the size.
        """
        # Require Python >= 3.8 thus order is preserved (matches insertion order)
        # Draw dictionary keys with corresponding probabilities
        sampled_indices = torch.multinomial(
            torch.tensor(list(self.demand_prob.values())),
            num_samples=batch_size * batch_width,
            replacement=True,
        )
        return torch.tensor(list(self.demand_prob.keys()))[sampled_indices].reshape(
            batch_size, batch_width
        )

    def enumerate_support(self) -> dict:
        return self.demand_prob

    def get_min_demand(self) -> int:
        return min(self.demand_prob.keys())

    def get_max_demand(self) -> int:
        return max(self.demand_prob.keys())


# Get root logger
logger = logging.getLogger()


class DynamicProgrammingController(BaseDPController):
    def __init__(self, cycle_length: int = 2) -> None:
        if cycle_length not in (1, 2, 3):
            raise ValueError("cycle_length must be 1, 2, or 3")
        self.cycle_length = cycle_length
        self.sourcing_model = None
        self.qf = None
        self.vf = None
        logger.info(f"Initialized DynamicProgrammingController with cycle_length={cycle_length}")

    # ------------------------------------------------------------------
    # Bellman update functions — one per supported cycle length.
    # Action convention: (qr0, qe0, qe1, ..., qe_{N-1})
    #   qr0  — regular order placed once per cycle (period 0)
    #   qe_t — expedited order placed every period t in [0, N-1]
    # ------------------------------------------------------------------
    @staticmethod
    def _get_free_slot_indices(lr, cycle_length):
        """
        Return pipeline slot indices that can be non-zero at cycle-start states.
        Rule: state[k] can be non-zero iff k ≡ lr (mod cycle_length).
        """
        target = lr % cycle_length
        return [k for k in range(1, lr) if k % cycle_length == target]

    @staticmethod
    @njit
    def _vf_update_n1(
            demand_prob: TypingDict[int, float],
            min_demand: int,
            max_demand: int,
            ce: float,
            h: float,
            b: float,
            min_ip: int,
            max_ip: int,
            state: Tuple[int, ...],
            vf: TypingDict[Tuple[int, ...], float],
            actions: TypingList[Tuple[int, int]],
    ) -> Tuple[float, Optional[Tuple[int, int]]]:
        """
        Single-period Bellman update (N=1 cycle).

        Actions: (qr0, qe0).
        State: (ip, pipeline[0], ..., pipeline[dim-1])

        Note: min_ip and max_ip are accepted for dispatch consistency with
        _vf_update_n2 and _vf_update_n3 but are not used here, since N=1
        has no intermediate (mid-cycle) states.
        """
        best_action = None
        best_cost = 10e9

        for qr0, qe0 in actions:
            immediate_cost = qe0 * ce
            expected_cost = 0.0
            valid = True

            # PERIOD 0: qe0 arrives immediately (le=0), state[1] arrives, qr0 enters pipeline back
            ip0 = state[0] + qe0 + state[1]
            pipeline0 = state[2:]

            for dem0 in range(int(min_demand), int(max_demand) + 1):
                ipe0 = int(ip0) - dem0
                state_next = (ipe0,) + pipeline0 + (qr0,)

                # state_next is a cycle-start state — must be in vf
                if (state_next not in vf) :
                    valid = False
                    break

                inv0 = ipe0 - state[1]
                inv_cost0 = inv0 * h if inv0 >= 0 else -inv0 * b
                expected_cost += demand_prob[dem0] * (inv_cost0 + vf[state_next])

            if valid and (immediate_cost + expected_cost) < best_cost:
                best_cost = immediate_cost + expected_cost
                best_action = (qr0, qe0)

        return best_cost, best_action

    @staticmethod
    @njit
    def _vf_update_n2(
            demand_prob: TypingDict[int, float],
            min_demand: int,
            max_demand: int,
            ce: float,
            h: float,
            b: float,
            min_ip: int,
            max_ip: int,
            state: Tuple[int, ...],
            vf: TypingDict[Tuple[int, ...], float],
            actions: TypingList[Tuple[int, int, int]],
    ) -> Tuple[float, Optional[Tuple[int, int, int]]]:
        """
        Two-period cycle Bellman update (N=2).

        Period 0: place (qr0, qe0). Period 1: place (qe1) only.
        Actions: (qr0, qe0, qe1).
        State: (ip, pipeline[0], ..., pipeline[dim-1])

        Intermediate state (period 1 starting point) is checked via explicit IP
        bounds; only the final cycle-start state state_next is looked up in vf.
        """
        best_action = None
        best_cost = 10e9

        for qr0, qe0, qe1 in actions:
            immediate_cost = (qe0 + qe1) * ce
            expected_cost = 0.0
            valid = True

            for dem0 in range(int(min_demand), int(max_demand) + 1):
                if not valid:
                    break
                for dem1 in range(int(min_demand), int(max_demand) + 1):

                    # PERIOD 0: qe0 + state[1] arrive, qr0 enters pipeline back
                    ip0 = state[0] + qe0 + state[1]
                    pipeline0 = state[2:]
                    ipe0 = int(ip0) - dem0

                    # Mid-cycle bounds check — explicit, no vf lookup
                    if ipe0 < min_ip or ipe0 > max_ip:
                        valid = False
                        break

                    inv0 = ipe0 - state[1]
                    inv_cost0 = inv0 * h if inv0 >= 0 else -inv0 * b

                    # state1 is the (mid-cycle) state at start of period 1
                    state1 = (ipe0,) + pipeline0 + (qr0,)

                    # PERIOD 1: qe1 + state1[1] arrive, 0 enters pipeline back
                    ip1 = state1[0] + qe1 + state1[1]
                    pipeline1 = state1[2:]
                    ipe1 = int(ip1) - dem1
                    state_next = (ipe1,) + pipeline1 + (0,)

                    # state_next IS a cycle-start state — look up in vf
                    if (state_next not in vf) :
                        valid = False
                        break

                    inv1 = ipe1 - state1[1]
                    inv_cost1 = inv1 * h if inv1 >= 0 else -inv1 * b

                    prob = demand_prob[dem0] * demand_prob[dem1]
                    expected_cost += prob * (inv_cost0 + inv_cost1 + vf[state_next])

            if valid and (immediate_cost + expected_cost) < best_cost:
                best_cost = immediate_cost + expected_cost
                best_action = (qr0, qe0, qe1)

        return best_cost, best_action

    @staticmethod
    @njit
    def _vf_update_n3(
            demand_prob: TypingDict[int, float],
            min_demand: int,
            max_demand: int,
            ce: float,
            h: float,
            b: float,
            min_ip: int,
            max_ip: int,
            state: Tuple[int, ...],
            vf: TypingDict[Tuple[int, ...], float],
            actions: TypingList[Tuple[int, int, int, int]],
    ) -> Tuple[float, Optional[Tuple[int, int, int, int]]]:
        """
        Three-period cycle Bellman update (N=3).

        Period 0: place (qr0, qe0). Periods 1-2: place (qe_t) only.
        Actions: (qr0, qe0, qe1, qe2).
        State: (ip, pipeline[0], ..., pipeline[dim-1])

        Intermediate states (periods 1 and 2 starting points) are checked via
        explicit IP bounds; only the final cycle-start state state_next is
        looked up in vf.
        """
        best_action = None
        best_cost = 10e9

        for qr0, qe0, qe1, qe2 in actions:
            immediate_cost = (qe0 + qe1 + qe2) * ce
            expected_cost = 0.0
            valid = True

            for dem0 in range(int(min_demand), int(max_demand) + 1):
                if not valid:
                    break
                for dem1 in range(int(min_demand), int(max_demand) + 1):
                    if not valid:
                        break
                    for dem2 in range(int(min_demand), int(max_demand) + 1):

                        # PERIOD 0: qe0 + state[1] arrive, qr0 enters pipeline back
                        ip0 = state[0] + qe0 + state[1]
                        pipeline0 = state[2:]
                        ipe0 = int(ip0) - dem0

                        # Mid-cycle bounds check on ipe0
                        if ipe0 < min_ip or ipe0 > max_ip:
                            valid = False
                            break

                        inv0 = ipe0 - state[1]
                        inv_cost0 = inv0 * h if inv0 >= 0 else -inv0 * b

                        # state1 is the (mid-cycle) state at start of period 1
                        state1 = (ipe0,) + pipeline0 + (qr0,)

                        # PERIOD 1: qe1 + state1[1] arrive, 0 enters pipeline back
                        ip1 = state1[0] + qe1 + state1[1]
                        pipeline1 = state1[2:]
                        ipe1 = int(ip1) - dem1

                        # Mid-cycle bounds check on ipe1
                        if ipe1 < min_ip or ipe1 > max_ip:
                            valid = False
                            break

                        inv1 = ipe1 - state1[1]
                        inv_cost1 = inv1 * h if inv1 >= 0 else -inv1 * b

                        # state2 is the (mid-cycle) state at start of period 2
                        state2 = (ipe1,) + pipeline1 + (0,)

                        # PERIOD 2: qe2 + state2[1] arrive, 0 enters pipeline back
                        ip2 = state2[0] + qe2 + state2[1]
                        pipeline2 = state2[2:]
                        ipe2 = int(ip2) - dem2
                        state_next = (ipe2,) + pipeline2 + (0,)

                        # state_next IS a cycle-start state — look up in vf
                        if (state_next not in vf) :
                            valid = False
                            break

                        inv2 = ipe2 - state2[1]
                        inv_cost2 = inv2 * h if inv2 >= 0 else -inv2 * b

                        prob = demand_prob[dem0] * demand_prob[dem1] * demand_prob[dem2]
                        expected_cost += prob * (inv_cost0 + inv_cost1 + inv_cost2 + vf[state_next])

            if valid and (immediate_cost + expected_cost) < best_cost:
                best_cost = immediate_cost + expected_cost
                best_action = (qr0, qe0, qe1, qe2)

        return best_cost, best_action

    @staticmethod
    def _get_basestock_ub(
        exp_demand: float, lead_time: int, support: float, h: float, b: float
    ) -> float:
        """
        Get an upper bound on the single-source basestock level based on
        Hoeffding's inequality.
        """
        n = lead_time + 1
        base_stock_ub = n * exp_demand + support * np.sqrt(n * np.log(1 + b / h) / 2)
        return np.ceil(base_stock_ub)

    """
        Fit the controller to the given sourcing model.

        Parameters
        ----------
        sourcing_model : DualSourcingModel
            The sourcing model to fit the controller to.
        max_iterations : int, default is 1000000
            Specifies the maximum number of iterations to run.
        tolerance : float, default is 10e-8
            Specifies the tolerance to check if the value function has converged.
        validation_freq : int, default is 100
            Specifies how many iteration to run before checking the tolerance is reached, e.g. `validation_freq=10` runs validation every 10 epochs.
        log_freq : int, default is 10
            Specifies how many training epochs to run before logging the training loss.
        """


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
        max_iterations : int, default is 1000000
            Specifies the maximum number of iterations to run.
        tolerance : float, default is 10e-8
            Specifies the tolerance to check if the value function has converged.
        validation_freq : int, default is 100
            Specifies how many iteration to run before checking the tolerance is reached,
            e.g. `validation_freq=10` runs validation every 10 epochs.
        log_freq : int, default is 100
            Specifies how many training epochs to run before logging the training loss.
        """
        self.sourcing_model = sourcing_model

        # Check demand is uniform distributed
        if not isinstance(sourcing_model.demand_generator, UniformDemand):
            raise ValueError(
                "DynamicProgrammingController only supports uniform demand distribution."
            )
        # Check if the expedited_lead_time is 0
        if sourcing_model.expedited_lead_time != 0:
            raise ValueError(
                "DynamicProgrammingController only supports expedited_lead_time = 0."
            )

        start_time = datetime.now()
        logger.info(f"Starting dynamic programming at {start_time}")
        logger.info(
            f"Sourcing model parameters: batch_size={self.sourcing_model.batch_size}, "
            f"lead_time={self.sourcing_model.lead_time}, init_inventory={self.sourcing_model.init_inventory.int().item()}, "
            f"demand_generator={self.sourcing_model.demand_generator.__class__.__name__}"
        )
        logger.info(
            f"Training parameters: max_iterations={max_iterations}, tolerance={tolerance}, "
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

        base_e = DynamicProgrammingController._get_basestock_ub(
            exp_demand=exp_demand, lead_time=le, support=support, h=h, b=b
        )
        base_r = DynamicProgrammingController._get_basestock_ub(
            exp_demand=exp_demand, lead_time=lr, support=support, h=h, b=b
        )

        # Original single-period bounds (unchanged from the paper)
        min_ip_single = int(min(base_r, base_e) - max_demand)
        max_ip_single = int(max(base_r, base_e))
        max_order_single = max_ip_single + min_ip_single

        # Cyclic scaling: regular order covers N periods, expedited stays per-period
        max_order_regular = int(self.cycle_length * max_order_single)
        max_order_expedited = max_order_single

        # Widen IP range to account for cyclic bunching
        min_ip = int(min(base_r, base_e) - max_demand * self.cycle_length)
        max_ip = int(max(base_r * self.cycle_length, base_e))

        # Pipeline must hold the largest regular order
        pipeline_ub = max(int(max_demand), max_order_regular)
        dim_pipeline = lr - le - 1

        logger.info(
            f"Bounds: max_order_regular={max_order_regular}, max_order_expedited={max_order_expedited}, "
            f"min_ip={min_ip}, max_ip={max_ip}, pipeline_ub={pipeline_ub}, dim_pipeline={dim_pipeline}"
        )

        demand_prob = Dict.empty(key_type=types.int64, value_type=types.float64)
        demand_prob_ = sourcing_model.demand_generator.enumerate_support()
        for k, v in demand_prob_.items():
            demand_prob[k] = v

        free_slots = self._get_free_slot_indices(lr, self.cycle_length)
        logger.info(f"Free pipeline slots: {free_slots} (of {list(range(1, lr))})")

        slot_ranges = [
            range(pipeline_ub + 1) if k in free_slots else [0]
            for k in range(1, lr)
        ]
        min_ip = -abs(min_ip)
        states_ = list(product(
            range(min_ip, max_ip + 1),
            *slot_ranges,
        ))
        logger.info(f"Reachable state space: {len(states_):,}")

        states = List()
        for state in states_:
            states.append(state)

        # Actions: (qr0, qe0, qe1, ..., qe_{N-1})
        actions_ = list(product(
            range(max_order_regular+1),
            *([range(max_order_expedited+1)] * self.cycle_length),
        ))
        actions = List()
        for action in actions_:
            actions.append(action)

        logger.info(f"State space size: {len(states)}, Action space size: {len(actions)}")

        # Select Bellman update for the configured cycle length
        _vf_update = {
            1: DynamicProgrammingController._vf_update_n1,
            2: DynamicProgrammingController._vf_update_n2,
            3: DynamicProgrammingController._vf_update_n3,
        }[self.cycle_length]

        # Values can be initiated arbitrarily
        vals = np.repeat(1.0, len(states))
        vf_ = dict(zip(states, vals))
        vf = Dict.empty(
            key_type=types.UniTuple(types.int64, lr), value_type=types.float64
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
            # Store each updated value before writing back
            for idx, state in enumerate(states):
                these_values[idx] = _vf_update(
                    demand_prob, min_demand, max_demand, ce, h, b,
                    min_ip, max_ip,  # ← new arguments
                    state, vf, actions,
                )[0]
            # Batch update after all states computed
            for idx, state in enumerate(states):
                vf[state] = these_values[idx]

            iter_vals = np.array([val for val in vf.values() if val < 10e8])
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
                        qa = _vf_update(
                            demand_prob, min_demand, max_demand, ce, h, b,
                            min_ip, max_ip,  # ← new arguments
                            state, vf, actions,
                        )[1]
                        if qa is not None:
                            qf[state] = qa
                    break

        self.qf = qf
        self.vf = val

        end_time = datetime.now()
        duration = end_time - start_time
        logger.info(f"Dynamic programming completed at {end_time}")
        logger.info(f"Total training duration: {duration}")
        logger.info(
            f"Final best cost: {self.get_average_cost(self.sourcing_model, sourcing_periods=1000, seed=42):.4f}"
        )

    def predict(
        self,
        current_inventory: Union[int, torch.Tensor],
        past_regular_orders: Optional[Union[TypingList[int], torch.Tensor]] = None,
        past_expedited_orders: Optional[Union[TypingList[int], torch.Tensor]] = None,
        output_tensor: bool = False,
    ) -> Union[Tuple, Tuple[int, ...]]:
        """
        Parameters
        ----------
        current_inventory : int, or torch.Tensor
            Current inventory.
        past_regular_orders : list, or torch.Tensor, optional
            Past regular orders. If the length of `past_regular_orders` is lower than
            `regular_lead_time`, it will be padded with zeros.
        past_expedited_orders : list, or torch.Tensor, optional
            Ignored. Expedited lead time is assumed to be 0.
        output_tensor : bool, default is False
            If True, returns a tuple of torch.Tensors of length cycle_length + 1
            in the order (qr0, qe0, qe1, ..., qe_{N-1}).
        """
        if self.sourcing_model is None:
            raise AttributeError("The controller is not trained.")

        regular_lead_time = self.sourcing_model.get_regular_lead_time()

        current_inventory = self._check_current_inventory(current_inventory)
        past_regular_orders = self._check_past_orders(
            past_regular_orders, regular_lead_time
        )

        first = (
            current_inventory.squeeze()
            + past_regular_orders.squeeze()[-regular_lead_time]
        )
        second = past_regular_orders.squeeze()[-regular_lead_time + 1:]
        key = tuple([int(first)] + second.int().tolist())

        if output_tensor:
            return tuple(torch.tensor([[v]]) for v in self.qf[key])
        return self.qf[key]

    def get_last_cost(self, sourcing_model: DualSourcingModel) -> torch.Tensor:
        """Calculate the cost for the latest period."""
        last_regular_q = sourcing_model.get_last_regular_order()
        last_expedited_q = sourcing_model.get_last_expedited_order()
        regular_order_cost = sourcing_model.get_regular_order_cost()
        expedited_order_cost = sourcing_model.get_expedited_order_cost()
        holding_cost = sourcing_model.get_holding_cost()
        shortage_cost = sourcing_model.get_shortage_cost()
        current_inventory = sourcing_model.get_current_inventory()
        last_cost = (
            regular_order_cost * last_regular_q
            + expedited_order_cost * last_expedited_q
            + holding_cost * torch.relu(current_inventory)
            + shortage_cost * torch.relu(-current_inventory)
        )
        return last_cost

    @no_type_check
    def get_total_cost(
        self,
        sourcing_model: DualSourcingModel,
        sourcing_periods: int,
        seed: Optional[int] = None,
    ) -> torch.Tensor:
        """
        Calculate the total cost over `sourcing_periods` cycles.

        Each cycle covers `cycle_length` real periods: one regular + expedited
        order in period 0, then expedited-only orders in periods 1..N-1.
        """
        sourcing_model.reset()
        if seed is not None:
            torch.manual_seed(seed)

        total_cost = torch.tensor(0.0)
        for _ in tqdm(range(sourcing_periods)):
            current_inventory = sourcing_model.get_current_inventory()
            past_regular_orders = sourcing_model.get_past_regular_orders()
            past_expedited_orders = sourcing_model.get_past_expedited_orders()

            # actions = (qr0, qe0, qe1, ..., qe_{N-1})
            actions = self.predict(
                current_inventory,
                past_regular_orders,
                past_expedited_orders,
                output_tensor=True,
            )

            # Period 0: regular + first expedited order
            sourcing_model.order(actions[0], actions[1])
            total_cost += self.get_last_cost(sourcing_model).mean()

            # Periods 1..N-1: expedited only
            for t in range(1, self.cycle_length):
                sourcing_model.order(torch.zeros_like(actions[0]), actions[t + 1])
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


# ============================================================
# Test driver
# ============================================================

def _make_model(lr, sc, d_low, d_high):
    return DualSourcingModel(
        regular_lead_time=lr,
        expedited_lead_time=0,
        regular_order_cost=0,
        expedited_order_cost=20,
        holding_cost=5,
        shortage_cost=sc,
        init_inventory=0,
        demand_generator=UniformDemand(d_low, d_high),
        batch_size=1,
    )


def test_single():
    """Quick single-config test."""
    print("\n" + "=" * 60)
    print("SINGLE TEST: lr=2, cycle=2, sc=495, U(0,4)")
    print("=" * 60)

    model = _make_model(lr=2, sc=495, d_low=0, d_high=4)
    controller = DynamicProgrammingController(cycle_length=2)
    controller.fit(model, tolerance=1e-5, log_freq=50)

    avg = controller.get_average_cost(model, sourcing_periods=1000, seed=42).item()
    print(f"VF: {controller.vf:.4f}")
    print(f"Simulated avg cost (1000 cycles): {avg:.4f}")
    return controller


def test_sanity():
    """cycle_length=1 should match the original non-cyclic DP."""
    print("\n" + "=" * 60)
    print("SANITY CHECK: cycle_length=1 vs original non-cyclic DP")
    print("Expected to match Böttcher et al. baseline results")
    print("=" * 60)

    model = _make_model(lr=2, sc=495, d_low=0, d_high=4)
    controller = DynamicProgrammingController(cycle_length=1)
    controller.fit(model, tolerance=1e-5, log_freq=50)

    avg = controller.get_average_cost(model, sourcing_periods=1000, seed=42).item()
    print(f"VF: {controller.vf:.4f}")
    print(f"Simulated avg cost: {avg:.4f}")
    return controller


def test_sweep():
    """Sweep over (lead_time, cycle_length, shortage_cost, demand)."""
    print("\n" + "=" * 60)
    print("PARAMETER SWEEP")
    print("=" * 60)

    regular_lead_times = [2, 3]
    cycle_lengths = [1, 2, 3]
    shortage_costs = [95, 495]
    demand_ranges = [(0, 4), (0, 8)]

    results = []
    run_id = 1

    for lt in regular_lead_times:
        for cl in cycle_lengths:
            if cl > lt:
                continue  # Skip configurations where cycle_length > lead_time
            for sc in shortage_costs:
                for d_low, d_high in demand_ranges:
                    print(
                        f"\n--- Run {run_id}: lr={lt}, cycle={cl}, "
                        f"sc={sc}, U({d_low},{d_high}) ---"
                    )
                    logger.info(
                        f"Run {run_id}: lr={lt}, cycle={cl}, "
                        f"sc={sc}, U({d_low},{d_high})"
                    )

                    model = _make_model(lr=lt, sc=sc, d_low=d_low, d_high=d_high)
                    controller = DynamicProgrammingController(cycle_length=cl)

                    try:
                        controller.fit(model, tolerance=1e-5, log_freq=100)
                        avg = controller.get_average_cost(
                            model, sourcing_periods=1000, seed=42
                        ).item()
                        vf = float(controller.vf)
                        status = "OK"
                    except Exception as e:
                        logger.error(f"Run {run_id} failed: {e}")
                        avg = None
                        vf = None
                        status = f"FAIL: {e}"

                    results.append({
                        "run_id": run_id,
                        "lr": lt,
                        "cycle": cl,
                        "sc": sc,
                        "d_high": d_high,
                        "vf": vf,
                        "avg_cost": avg,
                        "status": status,
                    })

                    print(f"VF={vf}, avg_cost={avg}, status={status}")
                    run_id += 1

    # Summary table
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"{'#':<4}{'lr':<4}{'cyc':<5}{'sc':<6}{'d_hi':<6}"
          f"{'VF':<14}{'avg_cost':<14}{'status':<10}")
    print("-" * 60)
    for r in results:
        vf_str = f"{r['vf']:.4f}" if r['vf'] is not None else "FAIL"
        avg_str = f"{r['avg_cost']:.4f}" if r['avg_cost'] is not None else "FAIL"
        print(
            f"{r['run_id']:<4}{r['lr']:<4}{r['cycle']:<5}{r['sc']:<6}"
            f"{r['d_high']:<6}{vf_str:<14}{avg_str:<14}{r['status']:<10}"
        )

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Cyclic DP test driver")
    parser.add_argument("--single", action="store_true", help="One quick test")
    parser.add_argument("--sanity", action="store_true", help="cycle=1 baseline check")
    parser.add_argument("--sweep", action="store_true", help="Parameter sweep")

    args = parser.parse_args()

    if args.single:
        test_single()
    elif args.sanity:
        test_sanity()
    elif args.sweep:
        test_sweep()
    else:
        # Default: run all
        test_sanity()
        test_single()
        test_sweep()