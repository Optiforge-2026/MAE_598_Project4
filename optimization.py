"""Scaled constrained optimization drivers for the bicycle-frame problem."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import OptimizeResult, minimize

from model import BicycleModel
from problem import DesignEvaluation, evaluate_design


OPTIMIZATION_CONSTRAINTS = (
    "stress_KS",
    "seat_cluster_vertical_displacement",
    "bottom_bracket_resultant_displacement",
    "first_natural_frequency",
    "linear_buckling_factor",
    "maximum_D_over_t",
    "minimum_D_over_t",
    "bottom_bracket_ground_clearance",
    "minimum_member_length",
    "maximum_member_slenderness",
)


@dataclass(frozen=True)
class OptimizationRun:
    result: OptimizeResult
    design: np.ndarray
    evaluation: DesignEvaluation
    history: tuple[dict, ...]
    active_indices: tuple[int, ...]
    reference_design: np.ndarray


class _CachedProblem:
    def __init__(
        self,
        base_model: BicycleModel,
        active_indices: tuple[int, ...],
        reference_design: np.ndarray,
        constraint_names: tuple[str, ...],
    ) -> None:
        self.base_model = base_model
        self.active_indices = active_indices
        self.reference_design = reference_design
        self.reference_mass = evaluate_design(base_model.with_design_vector(reference_design)).objective_mass
        self.constraint_names = constraint_names
        self._last_scaled: np.ndarray | None = None
        self._last_evaluation: DesignEvaluation | None = None
        self.history: list[dict] = []

    def design_from_scaled(self, scaled: np.ndarray) -> np.ndarray:
        design = self.reference_design.copy()
        active = np.asarray(self.active_indices, dtype=int)
        design[active] = scaled * self.reference_design[active]
        return design

    def evaluate(self, scaled: np.ndarray) -> DesignEvaluation:
        scaled = np.asarray(scaled, dtype=float)
        if self._last_scaled is None or not np.array_equal(scaled, self._last_scaled):
            design = self.design_from_scaled(scaled)
            self._last_evaluation = evaluate_design(self.base_model.with_design_vector(design))
            self._last_scaled = scaled.copy()
        assert self._last_evaluation is not None
        return self._last_evaluation

    def objective(self, scaled: np.ndarray) -> float:
        return self.evaluate(scaled).objective_mass / self.reference_mass

    def inequalities(self, scaled: np.ndarray) -> np.ndarray:
        evaluation = self.evaluate(scaled)
        by_name = {constraint.name: constraint for constraint in evaluation.constraints}
        # scipy uses c(x) >= 0, while the project convention is g(x) <= 0.
        return -np.asarray([by_name[name].value for name in self.constraint_names])

    def callback(self, scaled: np.ndarray) -> None:
        evaluation = self.evaluate(scaled)
        by_name = {constraint.name: constraint.value for constraint in evaluation.constraints}
        self.history.append(
            {
                "iteration": len(self.history),
                "mass_kg": evaluation.objective_mass,
                "maximum_constraint": max(by_name[name] for name in self.constraint_names),
                "scaled_variables": np.asarray(scaled).tolist(),
            }
        )


def optimize_design(
    base_model: BicycleModel,
    active_indices: tuple[int, ...],
    start_design: np.ndarray | None = None,
    max_iterations: int = 80,
    constraint_names: tuple[str, ...] = OPTIMIZATION_CONSTRAINTS,
) -> OptimizationRun:
    reference = base_model.design_vector() if start_design is None else np.asarray(start_design, dtype=float)
    problem = _CachedProblem(base_model, active_indices, reference, constraint_names)
    active = np.asarray(active_indices, dtype=int)
    initial_scaled = np.ones(len(active_indices), dtype=float)
    bounds = list(
        zip(
            base_model.design_lower[active] / reference[active],
            base_model.design_upper[active] / reference[active],
        )
    )
    result = minimize(
        problem.objective,
        initial_scaled,
        method="SLSQP",
        bounds=bounds,
        constraints={"type": "ineq", "fun": problem.inequalities},
        callback=problem.callback,
        options={"maxiter": max_iterations, "ftol": 1.0e-8, "disp": False},
    )
    design = problem.design_from_scaled(result.x)
    evaluation = evaluate_design(base_model.with_design_vector(design))
    return OptimizationRun(
        result=result,
        design=design,
        evaluation=evaluation,
        history=tuple(problem.history),
        active_indices=active_indices,
        reference_design=reference,
    )


def optimize_sizing(
    base_model: BicycleModel,
    max_iterations: int = 120,
    constraint_names: tuple[str, ...] = OPTIMIZATION_CONSTRAINTS,
) -> OptimizationRun:
    """Optimize the 14 tube dimensions while the shape envelope is provisional."""

    return optimize_design(
        base_model,
        tuple(range(14)),
        max_iterations=max_iterations,
        constraint_names=constraint_names,
    )

