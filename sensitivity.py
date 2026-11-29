"""Discrete-adjoint sensitivities and Taylor verification utilities."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse.linalg import spsolve

from assembly import assemble_load, assemble_system, solve_static
from model import BicycleModel, DOF_LABELS


@dataclass(frozen=True)
class AdjointResult:
    response: float
    gradient: np.ndarray
    linear_solve_count: int


def _operator_step(design: np.ndarray, index: int, relative_step: float) -> float:
    return relative_step * max(abs(float(design[index])), 1.0e-3)


def displacement_response(
    base_model: BicycleModel,
    design: np.ndarray,
    load_case: str,
    node: str,
    dof: str,
    elements_per_member: int = 2,
) -> float:
    model = base_model.with_design_vector(design)
    mesh = model.mesh(elements_per_member)
    assembly = assemble_system(model, mesh)
    load, _ = assemble_load(model, mesh, model.load_cases[load_case], assembly)
    displacement, _ = solve_static(assembly.stiffness, load, model.constrained_dofs(mesh))
    index = 6 * mesh.reference_node_index[node] + DOF_LABELS.index(dof)
    return float(displacement[index])


def adjoint_displacement_gradient(
    base_model: BicycleModel,
    design: np.ndarray,
    load_case: str,
    node: str,
    dof: str,
    elements_per_member: int = 2,
    operator_relative_step: float = 1.0e-6,
) -> AdjointResult:
    """Differentiate one nodal state using a discrete adjoint.

    The state and adjoint require two linear solves independent of the number
    of design variables. Element/global operator derivatives are currently
    formed by symmetric perturbations; replacing those local derivatives with
    closed-form cotangent products does not change the adjoint equation.
    """

    design = np.asarray(design, dtype=float)
    model = base_model.with_design_vector(design)
    mesh = model.mesh(elements_per_member)
    assembly = assemble_system(model, mesh)
    load, _ = assemble_load(model, mesh, model.load_cases[load_case], assembly)
    constrained = model.constrained_dofs(mesh)
    free = np.setdiff1d(np.arange(assembly.stiffness.shape[0]), constrained)
    displacement, _ = solve_static(assembly.stiffness, load, constrained)

    response_dof = 6 * mesh.reference_node_index[node] + DOF_LABELS.index(dof)
    response_gradient_state = np.zeros_like(displacement)
    response_gradient_state[response_dof] = 1.0
    adjoint_free = spsolve(
        assembly.stiffness[free][:, free].T,
        response_gradient_state[free],
    )

    gradient = np.zeros_like(design)
    for index in range(len(design)):
        step = _operator_step(design, index, operator_relative_step)
        plus = design.copy()
        minus = design.copy()
        plus[index] += step
        minus[index] -= step

        model_plus = base_model.with_design_vector(plus)
        mesh_plus = model_plus.mesh(elements_per_member)
        assembly_plus = assemble_system(model_plus, mesh_plus)
        load_plus, _ = assemble_load(
            model_plus, mesh_plus, model_plus.load_cases[load_case], assembly_plus
        )

        model_minus = base_model.with_design_vector(minus)
        mesh_minus = model_minus.mesh(elements_per_member)
        assembly_minus = assemble_system(model_minus, mesh_minus)
        load_minus, _ = assemble_load(
            model_minus, mesh_minus, model_minus.load_cases[load_case], assembly_minus
        )

        stiffness_derivative = (assembly_plus.stiffness - assembly_minus.stiffness) * (0.5 / step)
        load_derivative = (load_plus - load_minus) * (0.5 / step)
        residual_derivative = load_derivative[free] - stiffness_derivative[free][:, free] @ displacement[free]
        gradient[index] = float(adjoint_free @ residual_derivative)

    return AdjointResult(float(displacement[response_dof]), gradient, linear_solve_count=2)


def central_difference_response_gradient(
    base_model: BicycleModel,
    design: np.ndarray,
    load_case: str,
    node: str,
    dof: str,
    elements_per_member: int = 2,
    relative_step: float = 5.0e-6,
) -> np.ndarray:
    design = np.asarray(design, dtype=float)
    gradient = np.zeros_like(design)
    for index in range(len(design)):
        step = _operator_step(design, index, relative_step)
        plus = design.copy()
        minus = design.copy()
        plus[index] += step
        minus[index] -= step
        response_plus = displacement_response(
            base_model, plus, load_case, node, dof, elements_per_member
        )
        response_minus = displacement_response(
            base_model, minus, load_case, node, dof, elements_per_member
        )
        gradient[index] = (response_plus - response_minus) / (2.0 * step)
    return gradient


def taylor_remainders(
    base_model: BicycleModel,
    design: np.ndarray,
    adjoint: AdjointResult,
    load_case: str,
    node: str,
    dof: str,
    elements_per_member: int = 2,
) -> tuple[np.ndarray, np.ndarray, float]:
    design = np.asarray(design, dtype=float)
    rng = np.random.default_rng(598)
    scale = np.maximum(np.abs(design), 1.0e-3)
    direction = rng.normal(size=len(design)) * scale
    direction /= np.max(np.abs(direction / scale))
    epsilons = np.asarray([1.0e-2, 3.0e-3, 1.0e-3, 3.0e-4])
    remainders = []
    directional_derivative = float(adjoint.gradient @ direction)
    for epsilon in epsilons:
        response = displacement_response(
            base_model,
            design + epsilon * direction,
            load_case,
            node,
            dof,
            elements_per_member,
        )
        remainders.append(
            abs(response - adjoint.response - epsilon * directional_derivative)
        )
    remainders_array = np.asarray(remainders)
    slopes = np.diff(np.log(remainders_array)) / np.diff(np.log(epsilons))
    return epsilons, remainders_array, float(np.median(slopes))

