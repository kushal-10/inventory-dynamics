import logging
import argparse
import torch
from tqdm import tqdm
import os

from src.idinn.sourcing_model import DualSourcingModel
from src.idinn.cyclic_dual_controller.dynamic_programming import DynamicProgrammingController
from src.idinn.demand import UniformDemand

logging.basicConfig(
    filename="tests/cyclic_dual_controller/test_dp.log",
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


def test_dp():

    sourcing_model = DualSourcingModel(
        regular_lead_time=2,
        expedited_lead_time=0,
        regular_order_cost=0,
        expedited_order_cost=20,
        holding_cost=5,
        shortage_cost=495,
        init_inventory=0,
        demand_generator=UniformDemand(0,4),
        batch_size=1 
    )


    dp_controller = DynamicProgrammingController(
        cycle_length=2
    )

    dp_controller.fit(
        sourcing_model=sourcing_model,
        tolerance=10e-5,
        log_freq=10,
    )

def test_all_dp():
    regular_lead_times = [2, 3]
    shortage_costs = [495, 95]
    #demand_configs = [(UniformDemand(0, 4), 4), (UniformDemand(0, 8), 8)]
    demand_configs = [(UniformDemand(0, 4), 4)]

    controllers = {}
    controller_id = 1

    for lead_time in regular_lead_times:
        for shortage_cost in shortage_costs:
            for demand_gen, demand_high in demand_configs:
                print(
                    f"\nController {controller_id}: regular_lead_time={lead_time}, "
                    f"shortage_cost={shortage_cost}, "
                    f"demand=U(0,{demand_high})"
                )

                sourcing_model = DualSourcingModel(
                    regular_lead_time=lead_time,
                    expedited_lead_time=0,
                    regular_order_cost=0,
                    expedited_order_cost=20,
                    holding_cost=5,
                    shortage_cost=shortage_cost,
                    init_inventory=0,
                    demand_generator=demand_gen,
                    batch_size=1
                )

                controllers[controller_id] = DynamicProgrammingController(
                    cycle_length=2
                )

                controllers[controller_id].fit(
                    sourcing_model=sourcing_model,
                    tolerance=10e-5,
                    log_freq=10,
                )

                controller_id += 1

    return controllers


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Test DP controller on a new cost/demand configuration"
    )
    parser.add_argument(
        "--test_dp",
        action="store_true",
        help=f"Test one sourcing model",
    )
    parser.add_argument(
        "--test_all_dp",
        action="store_true",
        help=f"test multiple sourcing models",
    )
    args = parser.parse_args()

    if args.test_dp:
        test_dp()
    elif args.test_all_dp:
        test_all_dp()
    else:
        parser.print_help()