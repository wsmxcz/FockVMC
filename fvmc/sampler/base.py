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
        self, state: VState, ops: Mapping[str, Operator], *, batch: Batch = Batch()
    ) -> tuple:
        """Return `(x, logpsi, logr, actions, sampling)` in basis order or draw-major order.

        `logpsi` and `logr` give the complex log amplitude and log measurement
        density for each row of `x`. Each entry in `actions` holds a scaled
        operator action and its log scale. `sampling` contains the sample and
        chain counts, with zero chains for deterministic sums.
        """
