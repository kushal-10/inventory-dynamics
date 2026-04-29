import logging
import argparse
import torch
from tqdm import tqdm
import os

from src.idinn.sourcing_model import DualSourcingModel
from src.idinn.cyclic_dual_controller.dp_bound import DynamicProgrammingController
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
        shortage_cost=95,
        init_inventory=0,
        demand_generator=UniformDemand(0,4),
        batch_size=1
    )


    dp_controller = DynamicProgrammingController(
        cycle_length=1
    )

    dp_controller.fit(
        sourcing_model=sourcing_model,
        tolerance=10e-10,
        log_freq=20,
    )
    print(f"average: {dp_controller.get_average_cost(sourcing_model=sourcing_model, sourcing_periods=500):.4f}")
    print(f"VF: {dp_controller.vf:.4f}")

def test_all_dp():
    regular_lead_times = [2,3]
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


def run_dp():
    regular_lead_times = [2, 3]
    cycle_lengths = [2, 3]
    shortage_costs = [95, 495]
    demand_ranges = [(0, 4), (0, 8)]

    results = []
    run_id = 1

    for lt in regular_lead_times:
        for cl in cycle_lengths:
            for sc in shortage_costs:
                for d_low, d_high in demand_ranges:

                    # skip baseline you already computed
                    if lt == 2 and cl == 2 and d_high == 4:
                        continue

                    print(
                        f"\nRun {run_id}: LT={lt}, CL={cl}, "
                        f"SC={sc}, Demand=U(0,{d_high})"
                    )

                    sourcing_model = DualSourcingModel(
                        regular_lead_time=lt,
                        expedited_lead_time=0,
                        regular_order_cost=0,
                        expedited_order_cost=20,
                        holding_cost=5,
                        shortage_cost=sc,
                        init_inventory=0,
                        demand_generator=UniformDemand(d_low, d_high),
                        batch_size=1
                    )

                    dp_controller = DynamicProgrammingController(
                        cycle_length=cl
                    )

                    dp_controller.fit(
                        sourcing_model=sourcing_model,
                        tolerance=1e-5,
                        log_freq=10,
                    )

                    results.append({
                        "lead_time": lt,
                        "cycle_length": cl,
                        "shortage_cost": sc,
                        "demand": f"U(0,{d_high})",
                        "last_vf_value": dp_controller.vf
                    })

                    print(f"Last VF value: {dp_controller.vf}")
                    run_id += 1

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Test DP controller on different configurations"
    )

    parser.add_argument(
        "--test_dp",
        action="store_true",
        help="Test one sourcing model",
    )

    parser.add_argument(
        "--test_all_dp",
        action="store_true",
        help="Test multiple sourcing models",
    )

    parser.add_argument(
        "--run_dp",
        action="store_true",
        help="Run only DP configurations",
    )

    args = parser.parse_args()

    if args.test_dp:
        test_dp()

    elif args.test_all_dp:
        test_all_dp()

    elif args.run_dp:
        results = run_dp()

        # optional: print nicely
        for r in results:
            print(r)

    else:
        parser.print_help()