from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np


@dataclass
class SimulationTrace:
    algorithm: str
    delta_seconds: float
    users_served: list = field(default_factory=list)
    cumulative_area: list = field(default_factory=list)
    num_flights: list = field(default_factory=list)
    downtime_seconds: list = field(default_factory=list)
    finish_round: int = 0

    def record_round(self, users: int, flights: int = 0, downtime: float = 0.0):
        prev_area = self.cumulative_area[-1] if self.cumulative_area else 0.0
        self.users_served.append(users)
        self.cumulative_area.append(prev_area + users * self.delta_seconds)
        self.num_flights.append(flights)
        self.downtime_seconds.append(downtime)

    @property
    def availability(self) -> float:
        """A(R) from Eq. (7): total user-seconds of service delivered."""
        return self.cumulative_area[-1] if self.cumulative_area else 0.0

    @property
    def total_flights(self) -> int:
        return int(sum(self.num_flights))

    @property
    def total_downtime(self) -> float:
        return float(sum(self.downtime_seconds))

    def summary(self) -> str:
        return (
            f"[{self.algorithm}] finished at round {self.finish_round}, "
            f"Availability={self.availability:.1f} user*s, "
            f"flights={self.total_flights}, downtime={self.total_downtime:.1f}s"
        )


def performance_percent(algorithm_availability: float, naive_availability: float) -> float:
    """
    Eq. (14): Performance(%) = 100 * Algorithm_Availability / Naive_Availability
    A value of 100% means "identical to naive". >100% means improvement.
    """
    if naive_availability == 0:
        raise ValueError("Naive availability is 0 -- cannot compute performance ratio.")
    return 100.0 * algorithm_availability / naive_availability


def performance_points(algorithm_trace: SimulationTrace, baseline_trace: SimulationTrace) -> float:
    return performance_percent(algorithm_trace.availability, baseline_trace.availability)