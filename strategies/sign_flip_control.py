"""
Strategy 17: Sign-Flipped Control (benchmarking only)
Runs sign-flipped version of another strategy.
If the inverse also profits, the original's "edge" is likely noise.
"""
from strategies.base import ForexStrategyBase
import config


class SignFlipControl(ForexStrategyBase):
    """
    Wraps another strategy and flips all signals.
    Long -> Short, Short -> Long.

    Usage:
        The walk-forward engine creates this by wrapping each shortlisted
        strategy and comparing results.
    """

    strategy_id = 17
    strategy_name = "Sign-Flipped Control"
    family = "control"

    def __init__(self, wrapped_strategy_class, **kwargs):
        """
        Args:
            wrapped_strategy_class: The strategy class to flip signals for
        """
        self._wrapped_class = wrapped_strategy_class

    def init(self):
        # Initialize the wrapped strategy's indicators
        # This is handled by the backtest runner which creates a proper instance
        super().init()

    def generate_signal(self) -> int:
        # The sign flip is applied in the backtest runner, not here.
        # This class exists as a placeholder for the framework.
        return 0


def create_sign_flipped_strategy(original_class):
    """
    Create a sign-flipped version of a strategy class.
    Returns a new class that flips all signals.
    """

    class Flipped(original_class):
        strategy_id = 17
        strategy_name = f"Sign-Flip: {original_class.strategy_name}"
        family = "control"

        def generate_signal(self) -> int:
            signal = super().generate_signal()
            return -signal  # flip: 1 -> -1, -1 -> 1, 0 -> 0

    Flipped.__name__ = f"SignFlip_{original_class.__name__}"
    return Flipped
