from abc import ABC, abstractmethod
from collections.abc import Mapping

from ..operator.base import Operator
from ..utils.batch import Batch
from ..vstate import VState


class Sampler(ABC):
    """Integration on a discrete basis. A measurement may advance persistent chains."""

    __slots__ = ()
    # Dataclass constructor fields saved at each step, separate from fixed setup.
    checkpoint_fields = ()

    @abstractmethod
    def measure(
        self,
        state: VState,
        ops: Mapping[str, Operator],
        *,
        batch: Batch = Batch(),
        optimize: bool = False,
    ) -> tuple:
        """Return (record, x, sqrtw, residual, logabs) in basis or draw-major order.

        With optimize=True, compute normalized square-root weights and the
        energy residual. Adaptive chains also return source log magnitudes.
        """
