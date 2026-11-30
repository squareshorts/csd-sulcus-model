"""Vertex-local microtubule dynamics and the synthetic dipole envelope."""

from dataclasses import dataclass
from math import isfinite

import numpy as np


@dataclass(frozen=True)
class MicrotubuleDynamics:
    k_depol: float = 0.25
    theta_threshold: float = 0.25
    tau_poly_0: float = 180.0
    beta_o: float = 10.0
    oxygen_reference: float = 1.0
    alpha_d: float = 0.60
    eta_d: float = 1.50
    c_m: float = 0.10
    alpha_sigma: float = 0.20
    initial_integrity: float = 1.0
    drive_mode: str = "sustained"
    front_rate_threshold_s: float = 0.01
    front_rate_reference_s: float = 0.083

    def __post_init__(self) -> None:
        if self.drive_mode not in {"sustained", "wavefront"}:
            raise ValueError("MT drive mode must be 'sustained' or 'wavefront'.")
        if not all(isfinite(value) for key, value in vars(self).items() if key != "drive_mode"):
            raise ValueError("Microtubule parameters must be finite.")
        if min(self.k_depol, self.beta_o, self.c_m) < 0:
            raise ValueError("Depolymerization, oxygen sensitivity and added tortuosity must be nonnegative.")
        if min(self.tau_poly_0, self.oxygen_reference, self.eta_d) <= 0:
            raise ValueError("Recovery time, reference oxygen and dipole exponent must be positive.")
        if not (0 <= self.theta_threshold < 1 and 0 <= self.alpha_sigma < 1):
            raise ValueError("The activation threshold and conductivity loss must be in [0, 1).")
        if not (0 <= self.initial_integrity <= 1 and 0 <= self.alpha_d <= 1):
            raise ValueError("Initial integrity and dipole attenuation must be in [0, 1].")
        if self.front_rate_threshold_s < 0 or self.front_rate_reference_s <= 0:
            raise ValueError("The front rate threshold must be nonnegative and its reference positive.")

    @property
    def intact_control(self) -> bool:
        return self.k_depol == 0.0 and self.initial_integrity == 1.0

    def recovery_time(self, oxygen: np.ndarray) -> np.ndarray:
        deficit = np.maximum(0.0, 1.0 - oxygen / self.oxygen_reference)
        return self.tau_poly_0 * (1.0 + self.beta_o * deficit)

    def advance(
        self, integrity: np.ndarray, activation: np.ndarray, oxygen: np.ndarray, dt: float,
        *, activation_rate: np.ndarray | None = None,
    ) -> np.ndarray:
        """Freeze the rate coefficients at the current step and treat both MT terms implicitly."""
        if self.drive_mode == "sustained":
            drive = np.maximum(0.0, (activation - self.theta_threshold) / (1.0 - self.theta_threshold)) ** 2
        else:
            if activation_rate is None:
                raise ValueError("The wavefront MT drive requires the intrinsic activation rate.")
            drive = np.maximum(0.0, (activation_rate - self.front_rate_threshold_s) /
                               self.front_rate_reference_s) ** 2
        recovery = dt / self.recovery_time(oxygen)
        return (integrity + recovery) / (1.0 + recovery + dt * self.k_depol * drive)

    def dipole_factor(self, integrity: np.ndarray) -> np.ndarray:
        return (1.0 - self.alpha_d) + self.alpha_d * integrity ** self.eta_d

    def conductivity_factor(self, integrity: np.ndarray) -> np.ndarray:
        return 1.0 - self.alpha_sigma * (1.0 - integrity)


@dataclass(frozen=True)
class MicrotubuleReadout:
    final_integrity: np.ndarray
    times_s: np.ndarray
    ecog_envelope: np.ndarray
    trace_vertices: tuple[int, ...]
    # Axis 1 follows trace_vertices. Columns on axis 2 are named in TRACE_FIELDS.
    traces: np.ndarray
    peak_abs_potential_hat: float
    second_arrival_times: np.ndarray | None


TRACE_FIELDS = ("m", "theta", "oxygen", "swelling", "voltage_mv", "potassium_e_mm", "potential_hat")
