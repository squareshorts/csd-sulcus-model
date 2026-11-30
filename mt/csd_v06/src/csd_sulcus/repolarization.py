"""Optional activity-recruited recovery of transmembrane ion gradients."""

from dataclasses import dataclass
from math import isfinite

import numpy as np


@dataclass(frozen=True)
class RepolarizationDynamics:
    """A delayed, oxygen-scaled counterflux representing net homeostasis."""

    recruitment_time_s: float = 115.0
    release_time_s: float = 100.0
    committed_recruitment_time_s: float = 12.0
    recruitment_threshold: float = 0.55
    rate_s: float = 0.35
    tonic_rate_s: float = 0.002
    reservoir_rate_s: float = 0.30
    activation_threshold: float = 0.25
    full_inactivation: float = 0.78

    def __post_init__(self):
        if not all(isfinite(value) for value in vars(self).values()):
            raise ValueError("Repolarization parameters must be finite.")
        if min(self.recruitment_time_s, self.release_time_s, self.committed_recruitment_time_s) <= 0 or self.rate_s <= 0:
            raise ValueError("Repolarization time scales and rate must be positive.")
        if not (0 <= self.activation_threshold < 1 and 0 <= self.recruitment_threshold < 1):
            raise ValueError("Repolarization thresholds must be in [0, 1).")
        if min(self.tonic_rate_s, self.reservoir_rate_s) < 0 or not self.recruitment_threshold < self.full_inactivation <= 1:
            raise ValueError("Tonic recovery must be nonnegative and full inactivation must follow recruitment.")

    def advance(self, adaptation, activation, dt, *, committed=None):
        target = np.clip((activation - self.activation_threshold) / (1.0 - self.activation_threshold), 0, 1)
        recruit = -np.expm1(-dt / self.recruitment_time_s)
        release = -np.expm1(-dt / self.release_time_s)
        if committed is not None:
            target = np.where(committed, 1.0, target)
            recruit = np.where(committed, -np.expm1(-dt / self.committed_recruitment_time_s), recruit)
        return adaptation + (target - adaptation) * np.where(target > adaptation, recruit, release)

    def restoring_rate(self, adaptation, oxygen):
        return (self.tonic_rate_s + self.rate_s * self.recruited_fraction(adaptation)) * np.clip(oxygen, 0, 1)

    def recruited_fraction(self, adaptation):
        recruited = np.maximum(0.0, adaptation - self.recruitment_threshold) / (1.0 - self.recruitment_threshold)
        return recruited

    def channel_availability(self, adaptation):
        span = self.full_inactivation - self.recruitment_threshold
        return 1.0 - np.clip((adaptation - self.recruitment_threshold) / span, 0.0, 1.0)


def gradient_counterflux(rate, alpha, beta, extracellular, intracellular, rest_e, rest_i):
    """Outward transfer per tissue volume. The two compartments receive opposite amounts."""
    displacement = (extracellular - rest_e) - (intracellular - rest_i)
    return -rate * alpha * beta * displacement


@dataclass(frozen=True)
class SurfaceRecoveryReadout:
    recovery_times_s: np.ndarray
    recurrent_arrival_times_s: np.ndarray
    minimum_mt_integrity: np.ndarray | None
    adaptation: np.ndarray | None
