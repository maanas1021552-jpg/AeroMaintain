"""Event-based maintenance costs for the simulated FD001 fleet."""

from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True)
class MaintenanceCosts:
    planned_service: float = 20_000
    unplanned_repair: float = 70_000
    disruption: float = 30_000
    unused_life_per_cycle: float = 500

    def __post_init__(self) -> None:
        values = (self.planned_service, self.unplanned_repair,
                  self.disruption, self.unused_life_per_cycle)
        if not all(np.isfinite(value) and value >= 0 for value in values):
            raise ValueError("Maintenance costs must be finite and nonnegative")

    def realized(self, failed: bool, unused_cycles: int) -> float:
        """Charge the event that occurs first, with failure winning ties."""
        if failed:
            return self.unplanned_repair + self.disruption
        return self.planned_service + unused_cycles * self.unused_life_per_cycle

    def expected(self, probability_of_failure: float, unused_if_serviced: float) -> float:
        """Price a service date with conditional unused life if the engine survives."""
        if not 0 <= probability_of_failure <= 1:
            raise ValueError("Failure probability must be between 0 and 1")
        if not np.isfinite(unused_if_serviced) or unused_if_serviced < 0:
            raise ValueError("Conditional unused life must be finite and nonnegative")
        failure_cost = self.realized(failed=True, unused_cycles=0)
        service_cost = self.planned_service + unused_if_serviced * self.unused_life_per_cycle
        return probability_of_failure * failure_cost + (1 - probability_of_failure) * service_cost

    def with_disruption_multiplier(self, multiplier: float) -> "MaintenanceCosts":
        return replace(self, disruption=self.disruption * multiplier)
