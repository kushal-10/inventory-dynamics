import logging

from src.idinn.sourcing_model import DualSourcingModel
from src.idinn.cyclic_dual_controller.dynamic_programming_parity import DynamicProgrammingParityController
from src.idinn.demand import UniformDemand

logging.basicConfig(
    filename="tests/cyclic_dual_controller/test_parity_dp.log",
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


    dp_controller = DynamicProgrammingParityController(
        cycle_length=2
    )

    dp_controller.fit(
        sourcing_model=sourcing_model,
        tolerance=10e-8,
        log_freq=10,
    )



if __name__ == "__main__":
    test_dp()