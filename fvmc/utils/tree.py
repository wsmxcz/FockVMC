from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax


def register(
    *, dynamic: tuple[str, ...] = (), static: tuple[str, ...] = ()
) -> Callable[[type], type]:
    """Register dynamic fields as PyTree leaves and static fields as metadata."""
    fields = static + dynamic

    def wrap(cls: type) -> type:
        def flatten(obj: Any) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
            return (
                tuple(getattr(obj, name) for name in dynamic),
                tuple(getattr(obj, name) for name in static),
            )

        def unflatten(meta: tuple[Any, ...], leaves: tuple[Any, ...]) -> Any:
            # Restore cached arrays without rerunning construction.
            obj = object.__new__(cls)
            for name, x in zip(fields, meta + leaves, strict=True):
                object.__setattr__(obj, name, x)
            return obj

        jax.tree_util.register_pytree_node(cls, flatten, unflatten)
        return cls

    return wrap
