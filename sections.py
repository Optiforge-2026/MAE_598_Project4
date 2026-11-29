"""Circular hollow-section properties used by the frame elements."""

from __future__ import annotations

from dataclasses import dataclass
from math import pi


@dataclass(frozen=True)
class TubeSection:
    """Circular hollow tube defined by outer diameter and wall thickness."""

    outer_diameter: float
    wall_thickness: float

    def __post_init__(self) -> None:
        if self.outer_diameter <= 0.0:
            raise ValueError("outer_diameter must be positive")
        if self.wall_thickness <= 0.0:
            raise ValueError("wall_thickness must be positive")
        if self.inner_diameter <= 0.0:
            raise ValueError("wall_thickness must be less than outer_diameter / 2")

    @property
    def inner_diameter(self) -> float:
        return self.outer_diameter - 2.0 * self.wall_thickness

    @property
    def area(self) -> float:
        return pi * (self.outer_diameter**2 - self.inner_diameter**2) / 4.0

    @property
    def second_moment(self) -> float:
        return pi * (self.outer_diameter**4 - self.inner_diameter**4) / 64.0

    @property
    def polar_moment(self) -> float:
        return 2.0 * self.second_moment

    @property
    def outer_radius(self) -> float:
        return self.outer_diameter / 2.0

    @property
    def diameter_to_thickness(self) -> float:
        return self.outer_diameter / self.wall_thickness

