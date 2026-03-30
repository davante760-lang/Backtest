"""
Strategy 18: Always-Flat Control (benchmarking only)
Never enters a trade. Benchmark for "did my strategy beat doing nothing after costs?"
"""
from strategies.base import ForexStrategyBase


class FlatControl(ForexStrategyBase):

    strategy_id = 18
    strategy_name = "Always-Flat Control"
    family = "control"

    def generate_signal(self) -> int:
        return 0
