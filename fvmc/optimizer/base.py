from collections.abc import Callable
from typing import Any, NamedTuple


class Optimizer(NamedTuple):
    """Initialize optimizer state and return updated parameters and optimizer state."""

    init: Callable[[Any], Any]
    update: Callable[..., tuple[Any, Any]]
