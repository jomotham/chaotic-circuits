from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np


class LogisticRegime(NamedTuple):
    """A dynamical regime of the logistic map."""

    label: str
    R6: float
    alpha1: float
    alpha2: float


class PredPreyRegime(NamedTuple):
    """A dynamical regime of the predator-prey system."""

    label: str
    R9: float
    a1: float
    a2: float
    b: float
    c: float
    d: float


@dataclass(frozen=True)
class LogisticCircuit:
    """Logistic map circuit, with resistances in kΩ."""

    R1: float
    R2: float
    R3: float
    R4: float
    R6_sweep: dict[str, float] = field(default_factory=dict)

    def alpha1_from_R6(self, R6: np.typing.ArrayLike) -> np.ndarray:
        """Calculate `alpha1` from `R6` (kΩ)."""
        return (np.asarray(R6) * self.R2) / (self.R3 * self.R1)

    def alpha2_from_R6(self, R6: np.typing.ArrayLike) -> np.ndarray:
        """Calculate `alpha2` from `R6` (kΩ)."""
        return np.asarray(R6) / (10 * self.R4)

    def alpha2_from_alpha1(self, alpha1: np.typing.ArrayLike) -> np.ndarray:
        """Calculate `alpha2` from `alpha1`."""
        return (self.R3 * self.R1 * np.asarray(alpha1)) / (self.R4 * 10 * self.R2)

    @property
    def alpha1s(self) -> np.ndarray:
        """`alpha1` for each R6 in the sweep."""
        return self.alpha1_from_R6(list(self.R6_sweep.values()))

    @property
    def alpha2s(self) -> np.ndarray:
        """`alpha2` for each R6 in the sweep."""
        return self.alpha2_from_R6(list(self.R6_sweep.values()))

    @property
    def regimes(self) -> list[LogisticRegime]:
        return [
            LogisticRegime(
                label,
                R6,
                float(self.alpha1_from_R6(R6)),
                float(self.alpha2_from_R6(R6)),
            )
            for label, R6 in self.R6_sweep.items()
        ]

    @property
    def alphas(self) -> list[tuple[float, float]]:
        """`(alpha1, alpha2)` for each `R6` in the sweep."""
        return list(zip(self.alpha1s, self.alpha2s))


@dataclass(frozen=True)
class PredPreyCircuit:
    """Predator-prey circuit, with resistances in kΩ."""

    R1: float
    R2: float
    R3: float
    R4: float
    R5: float
    R6: float
    R7: float
    R8: float
    R10: float
    R11: float
    R9_sweep: dict[str, float] = field(default_factory=dict)

    @property
    def a1(self) -> float:
        return (self.R6 * self.R2) / (self.R3 * self.R1)

    @property
    def a2(self) -> float:
        return self.R6 / (self.R4 * 10)

    @property
    def b(self) -> float:
        return self.R6 / (self.R5 * 10)

    @property
    def c(self) -> float:
        return self.R11 / self.R10

    def d_from_R9(self, R9: np.typing.ArrayLike) -> np.ndarray:
        """Calculate `d` from `R9` (kΩ)."""
        return (self.R11 * self.R8) / (np.asarray(R9) * self.R7 * 10)

    def R9_from_d(self, d: np.typing.ArrayLike) -> np.ndarray:
        """Calculate `R9`(kΩ) from `d`."""
        return (self.R11 * self.R8) / (np.asarray(d) * self.R7 * 10)

    @property
    def ds(self) -> np.ndarray:
        return self.d_from_R9(list(self.R9_sweep.values()))

    @property
    def regimes(self) -> list[PredPreyRegime]:
        return [
            PredPreyRegime(
                label, R9, self.a1, self.a2, self.b, self.c, float(self.d_from_R9(R9))
            )
            for label, R9 in self.R9_sweep.items()
        ]
