"""Optimization objective, response evaluation and normalized constraints."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from analysis import (
    AnalysisResult,
    analyze_load_case,
    ks_max,
    linear_buckling_factor,
    natural_frequencies,
)
from assembly import assemble_system
from model import BicycleModel, GROUP_ORDER


@dataclass(frozen=True)
class ConstraintValue:
    name: str
    value: float
    response: float
    limit: float
    sense: str
    units: str

    @property
    def passed(self) -> bool:
        return bool(self.value <= 0.0)


@dataclass(frozen=True)
class DesignEvaluation:
    model: BicycleModel
    objective_mass: float
    load_results: dict[str, AnalysisResult]
    first_frequency: float
    buckling_factors: dict[str, float]
    constraints: tuple[ConstraintValue, ...]

    @property
    def feasible(self) -> bool:
        return all(constraint.passed for constraint in self.constraints)


def _reference_displacement(result: AnalysisResult, node: str) -> np.ndarray:
    index = result.mesh.reference_node_index[node]
    return result.displacement[6 * index : 6 * index + 6]


def _minimum_physical_member_length(model: BicycleModel) -> float:
    return min(float(np.linalg.norm(model.nodes[m.node_b] - model.nodes[m.node_a])) for m in model.members)


def _maximum_physical_member_slenderness(model: BicycleModel) -> float:
    values = []
    for member in model.members:
        length = float(np.linalg.norm(model.nodes[member.node_b] - model.nodes[member.node_a]))
        section = model.sections[member.group]
        radius_of_gyration = np.sqrt(section.second_moment / section.area)
        values.append(length / radius_of_gyration)
    return float(max(values))


def evaluate_design(model: BicycleModel, elements_per_member: int = 2) -> DesignEvaluation:
    mesh = model.mesh(elements_per_member)
    assembly = assemble_system(model, mesh)
    load_results = {
        name: analyze_load_case(model, name, mesh=mesh, assembly=assembly)
        for name in model.load_cases
    }

    stress_values = np.concatenate(
        [result.stress_utilizations.ravel() for result in load_results.values()]
    )
    stress_ks = ks_max(stress_values, rho=100.0)
    true_stress_max = float(np.max(stress_values))

    seat_vertical = abs(float(_reference_displacement(load_results["LC1"], "N4")[2]))
    bb_resultants = {
        name: float(np.linalg.norm(_reference_displacement(load_results[name], "N3")[[1, 2]]))
        for name in ("LC2_POS", "LC2_NEG")
    }
    bb_resultant = max(bb_resultants.values())
    first_frequency = float(natural_frequencies(model, modes=1, elements_per_member=elements_per_member)[0])
    buckling_factors = {
        name: linear_buckling_factor(model, name, elements_per_member)
        for name in ("LC2_POS", "LC2_NEG")
    }
    minimum_buckling = min(buckling_factors.values())

    ratios = np.asarray([model.sections[group].diameter_to_thickness for group in GROUP_ORDER])
    maximum_ratio = float(np.max(ratios))
    minimum_ratio = float(np.min(ratios))
    bb_height = float(model.nodes["N3"][2])
    minimum_member_length = _minimum_physical_member_length(model)
    maximum_slenderness = _maximum_physical_member_slenderness(model)

    constraints = (
        ConstraintValue("stress_KS", stress_ks - 1.0, stress_ks, 1.0, "<=", "allowable utilization"),
        ConstraintValue("stress_true_max", true_stress_max - 1.0, true_stress_max, 1.0, "<=", "allowable utilization"),
        ConstraintValue("seat_cluster_vertical_displacement", seat_vertical / 0.005 - 1.0, seat_vertical, 0.005, "<=", "m"),
        ConstraintValue("bottom_bracket_resultant_displacement", bb_resultant / 0.002 - 1.0, bb_resultant, 0.002, "<=", "m"),
        ConstraintValue("first_natural_frequency", 10.0 / first_frequency - 1.0, first_frequency, 10.0, ">=", "Hz"),
        ConstraintValue("linear_buckling_factor", 2.0 / minimum_buckling - 1.0, minimum_buckling, 2.0, ">=", "load factor"),
        ConstraintValue("maximum_D_over_t", maximum_ratio / 40.0 - 1.0, maximum_ratio, 40.0, "<=", "ratio"),
        ConstraintValue("minimum_D_over_t", 10.0 / minimum_ratio - 1.0, minimum_ratio, 10.0, ">=", "ratio"),
        ConstraintValue("bottom_bracket_ground_clearance", 0.270 / bb_height - 1.0, bb_height, 0.270, ">=", "m"),
        ConstraintValue("minimum_member_length", 0.050 / minimum_member_length - 1.0, minimum_member_length, 0.050, ">=", "m"),
        ConstraintValue("maximum_member_slenderness", maximum_slenderness / 200.0 - 1.0, maximum_slenderness, 200.0, "<=", "L/r_g"),
    )
    return DesignEvaluation(
        model=model,
        objective_mass=load_results["LC1"].mass,
        load_results=load_results,
        first_frequency=first_frequency,
        buckling_factors=buckling_factors,
        constraints=constraints,
    )


def geometry_diagnostics(model: BicycleModel) -> dict[str, float]:
    front_center = 0.5 * (model.nodes["N7"] + model.nodes["N8"])
    n5 = model.nodes["N5"]
    n6 = model.nodes["N6"]
    projected_collinearity = (n6[0] - n5[0]) * (front_center[2] - n5[2]) - (
        n6[2] - n5[2]
    ) * (front_center[0] - n5[0])
    return {
        "wheelbase_m": float(front_center[0]),
        "rear_dropout_width_m": float(model.nodes["N1"][1] - model.nodes["N2"][1]),
        "front_dropout_width_m": float(model.nodes["N7"][1] - model.nodes["N8"][1]),
        "bottom_bracket_height_m": float(model.nodes["N3"][2]),
        "head_axis_front_center_collinearity_m2": float(projected_collinearity),
    }

