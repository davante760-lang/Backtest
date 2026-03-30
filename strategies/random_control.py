"""
Strategy 16: Random Entry Control (benchmarking only)
Long/short randomly with 50/50 probability. Establishes noise floor.
"""
import numpy as np
from strategies.base import ForexStrategyBase
import config


class RandomControl(ForexStrategyBase):

    strategy_id = 16
    strategy_name = "Random Control"
    family = "control"

    atr_sl_mult = 1.5
    atr_tp_mult = 2.0
    exit_variant = "fixed_tp"
    random_seed = 42

    def init(self):
        super().init()
        self._rng = np.random.RandomState(self.random_seed)

    def generate_signal(self) -> int:
        if len(self.data) < 25:
            return 0

        current_atr = self.atr[-1]
        if np.isnan(current_atr):
            return 0

        # 50/50 random entry on every bar (too frequent, so throttle to ~5%)
        if self._rng.random() > 0.05:
            return 0

        return 1 if self._rng.random() > 0.5 else -1
