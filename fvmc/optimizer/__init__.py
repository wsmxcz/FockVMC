"""Real log-tangent updates with normalized sqrtw[N].

residual[N, 1 or 2] is the centered, phase-rotated energy action in real
and optional imaginary coordinates. sqrtw @ residual is zero. The factor
of two belongs to the optimizer.
"""

from .base import Optimizer
from .grad import grad
from .minsr import minsr
from .sr import sr

__all__ = ("Optimizer", "grad", "minsr", "sr")
