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
        """Return x, logpsi, logr, actions, sampling in basis or (draw, chain) order.

        Each int32 row of x encodes one configuration. logpsi[N] is complex.
        logr[N] is the log sampling density up to an additive constant.
        actions[name] = (value[N, 1 or 2], logscale)
        represents Oψ = value[:, 0] * exp(logscale) with a scalar or row scale.
        An optional second column stores the square root of the scaled noise variance.
        sampling["n_chains"] is zero for deterministic sums.
        """
