from collections.abc import Callable
from typing import Any, NamedTuple

import jax


class Optimizer(NamedTuple):
    """Initialize optimizer state and return parameters, new state and per-sample scores."""

    init: Callable[[Any], Any]
    update: Callable[..., tuple[Any, Any, jax.Array]]
