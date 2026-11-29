"""Independent verification ladder for the frame-element implementation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace

import numpy as np
from scipy.linalg import eigvalsh
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh

from analysis import analyze_load_case, linear_buckling_factor
from assembly import solve_static
from frame_element import (
    local_axes,
    local_consistent_mass,
    local_geometric_stiffness,
    local_stiffness,
    transformation_matrix,
    uniform_load_vector,
)
from model import Material, baseline_model
from sections import TubeSection
from sensitivity import (
    adjoint_displacement_gradient,
    central_difference_response_gradient,
    taylor_remainders,
)


@dataclass(frozen=True)
class VerificationMetric:
    id: str
    description: str
    value: float
    tolerance: float
    units: str
    passed: bool


def _element_matrices(point_a: np.ndarray, point_b: np.ndarray, material: Material, section: TubeSection):
    length, rotation = local_axes(point_a, point_b)
    transform = transformation_matrix(rotation)
    stiffness = local_stiffness(
        material.youngs_modulus,
        material.shear_modulus,
        section.area,
        section.second_moment,
        section.second_moment,
        section.polar_moment,
        length,
    )
    mass = local_consistent_mass(material.density, section.area, section.polar_moment, length)
    return length, transform, stiffness, mass


def _straight_beam(
    element_count: int,
    length: float,
    material: Material,
    section: TubeSection,
    distributed_global: np.ndarray | None = None,
    axial_force: float | None = None,
):
    node_count = element_count + 1
    ndof = 6 * node_count
    coordinates = np.zeros((node_count, 3), dtype=float)
    coordinates[:, 0] = np.linspace(0.0, length, node_count)
    stiffness = np.zeros((ndof, ndof), dtype=float)
    mass = np.zeros((ndof, ndof), dtype=float)
    geometric = np.zeros((ndof, ndof), dtype=float)
    load = np.zeros(ndof, dtype=float)

    for index in range(element_count):
        point_a = coordinates[index]
        point_b = coordinates[index + 1]
        le, transform, k_local, m_local = _element_matrices(point_a, point_b, material, section)
        dofs = np.concatenate((np.arange(6 * index, 6 * index + 6), np.arange(6 * (index + 1), 6 * (index + 1) + 6)))
        stiffness[np.ix_(dofs, dofs)] += transform.T @ k_local @ transform
        mass[np.ix_(dofs, dofs)] += transform.T @ m_local @ transform
        if axial_force is not None:
            kg_local = local_geometric_stiffness(axial_force, le)
            geometric[np.ix_(dofs, dofs)] += transform.T @ kg_local @ transform
        if distributed_global is not None:
            local_q = transform[:3, :3] @ distributed_global
            load[dofs] += transform.T @ uniform_load_vector(local_q, le)

    return coordinates, stiffness, mass, geometric, load


def verify_v1_cantilever() -> VerificationMetric:
    material = Material()
    section = TubeSection(0.040, 0.002)
    length = 1.2
    _, stiffness, _, _, _ = _straight_beam(1, length, material, section)
    load = np.zeros(12)
    load[6:12] = np.array([1200.0, -700.0, 900.0, 180.0, 0.0, 0.0])
    displacement, _ = solve_static(coo_matrix(stiffness).tocsr(), load, np.arange(6))
    expected = np.array(
        [
            1200.0 * length / (material.youngs_modulus * section.area),
            -700.0 * length**3 / (3.0 * material.youngs_modulus * section.second_moment),
            900.0 * length**3 / (3.0 * material.youngs_modulus * section.second_moment),
            180.0 * length / (material.shear_modulus * section.polar_moment),
        ]
    )
    actual = displacement[[6, 7, 8, 9]]
    error = float(np.max(np.abs((actual - expected) / expected)))
    return VerificationMetric("V1", "cantilever axial, biaxial bending and torsion", error, 1.0e-10, "relative error", error <= 1.0e-10)


def verify_v2_mesh_convergence() -> VerificationMetric:
    material = Material()
    section = TubeSection(0.030, 0.0015)
    length = 2.0
    qz = -600.0
    sample_x = 0.37 * length
    exact = (
        abs(qz)
        * sample_x
        * (length**3 - 2.0 * length * sample_x**2 + sample_x**3)
        / (24.0 * material.youngs_modulus * section.second_moment)
    )
    errors = []
    for count in (2, 4, 8, 16):
        _, stiffness, _, _, load = _straight_beam(
            count, length, material, section, distributed_global=np.array([0.0, 0.0, qz])
        )
        constrained = np.array([0, 1, 2, 3, 6 * count + 1, 6 * count + 2])
        displacement, _ = solve_static(coo_matrix(stiffness).tocsr(), load, constrained)
        element_length = length / count
        element_index = min(int(sample_x / element_length), count - 1)
        local_coordinate = (sample_x - element_index * element_length) / element_length
        shape = np.array(
            [
                1.0 - 3.0 * local_coordinate**2 + 2.0 * local_coordinate**3,
                element_length * (local_coordinate - 2.0 * local_coordinate**2 + local_coordinate**3),
                3.0 * local_coordinate**2 - 2.0 * local_coordinate**3,
                element_length * (-local_coordinate**2 + local_coordinate**3),
            ]
        )
        first = element_index
        second = element_index + 1
        # For a global-x element, local transverse y is -global z and local
        # rotation about z is global rotation about y.
        local_values = np.array(
            [
                -displacement[6 * first + 2],
                displacement[6 * first + 4],
                -displacement[6 * second + 2],
                displacement[6 * second + 4],
            ]
        )
        numerical = abs(float(shape @ local_values))
        errors.append(abs(numerical - exact) / exact)
    final_error = float(errors[-1])
    monotone = all(next_error <= error + 1.0e-12 for error, next_error in zip(errors[:-1], errors[1:]))
    passed = final_error <= 2.0e-3 and monotone
    return VerificationMetric("V2", "simply supported beam mesh convergence", final_error, 2.0e-3, "relative error", passed)


def verify_v3_natural_frequency() -> VerificationMetric:
    material = Material()
    section = TubeSection(0.025, 0.0012)
    length = 3.0
    count = 24
    _, stiffness, mass, _, _ = _straight_beam(count, length, material, section)
    constrained = np.array([0, 1, 2, 3, 6 * count + 1, 6 * count + 2])
    free = np.setdiff1d(np.arange(stiffness.shape[0]), constrained)
    eigenvalues = eigsh(
        coo_matrix(stiffness[np.ix_(free, free)]).tocsr(),
        k=4,
        M=coo_matrix(mass[np.ix_(free, free)]).tocsr(),
        sigma=0.0,
        which="LM",
        return_eigenvectors=False,
    )
    numerical = np.sqrt(np.min(eigenvalues[eigenvalues > 0.0])) / (2.0 * np.pi)
    exact = np.pi / (2.0 * length**2) * np.sqrt(
        material.youngs_modulus * section.second_moment / (material.density * section.area)
    )
    error = float(abs(numerical - exact) / exact)
    return VerificationMetric("V3", "first simply supported beam frequency", error, 5.0e-3, "relative error", error <= 5.0e-3)


def verify_v4_euler_buckling() -> VerificationMetric:
    material = Material()
    section = TubeSection(0.025, 0.0012)
    length = 2.0
    count = 12
    reference_load = 1000.0
    _, stiffness, _, geometric, _ = _straight_beam(
        count, length, material, section, axial_force=-reference_load
    )
    constrained = np.array([0, 1, 2, 3, 6 * count + 1, 6 * count + 2])
    free = np.setdiff1d(np.arange(stiffness.shape[0]), constrained)
    k = coo_matrix(stiffness[np.ix_(free, free)]).tocsr()
    minus_kg = coo_matrix(-geometric[np.ix_(free, free)]).tocsr()
    multipliers = eigsh(minus_kg, k=6, M=k, which="LA", return_eigenvectors=False)
    numerical = reference_load / np.max(multipliers[multipliers > 0.0])
    exact = np.pi**2 * material.youngs_modulus * section.second_moment / length**2
    error = float(abs(numerical - exact) / exact)
    return VerificationMetric("V4", "Euler pinned-column buckling load", error, 2.0e-3, "relative error", error <= 2.0e-3)


def verify_v5_global_checks() -> VerificationMetric:
    material = Material()
    section = TubeSection(0.040, 0.002)
    point_a = np.array([0.1, -0.2, 0.3])
    point_b = np.array([1.0, 0.8, 1.4])
    _, transform, local_k, _ = _element_matrices(point_a, point_b, material, section)
    global_k = transform.T @ local_k @ transform
    scale = float(np.max(np.abs(eigvalsh(global_k))))
    rigid_mode_count = int(np.sum(np.abs(eigvalsh(global_k)) <= 1.0e-9 * scale))

    model = baseline_model()
    result = analyze_load_case(model, "LC1", elements_per_member=2)
    force_residual = np.sum((result.load + result.reaction).reshape(-1, 6)[:, :3], axis=0)
    moment_residual = np.zeros(3)
    nodal_total = (result.load + result.reaction).reshape(-1, 6)
    for coordinate, nodal in zip(result.mesh.coordinates, nodal_total):
        moment_residual += np.cross(coordinate, nodal[:3]) + nodal[3:]
    normalization = max(float(np.sum(np.linalg.norm(result.load.reshape(-1, 6)[:, :3], axis=1))), 1.0)
    balance_error = max(float(np.linalg.norm(force_residual)), float(np.linalg.norm(moment_residual))) / normalization
    value = max(abs(rigid_mode_count - 6), balance_error)
    passed = rigid_mode_count == 6 and balance_error <= 1.0e-9
    return VerificationMetric("V5", "six rigid-body modes and global equilibrium", value, 1.0e-9, "normalized error", passed)


def verify_v6_adjoint_gradient() -> VerificationMetric:
    model = baseline_model()
    design = model.design_vector()
    adjoint = adjoint_displacement_gradient(model, design, "LC1", "N4", "uz")
    finite_difference = central_difference_response_gradient(
        model, design, "LC1", "N4", "uz"
    )
    denominator = max(float(np.linalg.norm(finite_difference)), 1.0e-14)
    gradient_error = float(np.linalg.norm(adjoint.gradient - finite_difference) / denominator)
    _, _, taylor_slope = taylor_remainders(
        model, design, adjoint, "LC1", "N4", "uz"
    )
    slope_error = abs(taylor_slope - 2.0)
    value = max(gradient_error, slope_error)
    passed = gradient_error <= 2.0e-4 and slope_error <= 0.15 and adjoint.linear_solve_count == 2
    return VerificationMetric(
        "V6",
        "actual 25-variable discrete-adjoint gradient and Taylor test",
        value,
        0.15,
        "max(relative gradient error, Taylor slope error)",
        passed,
    )


def verify_v7_prestress_buckling_scaling() -> VerificationMetric:
    base = baseline_model()
    original_case = base.load_cases["LC2_POS"]
    products = []
    for scale in (0.5, 1.0, 2.0):
        scaled_case = replace(
            original_case,
            nodal_loads={name: scale * load for name, load in original_case.nodal_loads.items()},
            include_self_weight=False,
        )
        load_cases = dict(base.load_cases)
        load_cases["LC2_POS"] = scaled_case
        model = replace(base, load_cases=load_cases)
        factor = linear_buckling_factor(model, "LC2_POS", elements_per_member=2)
        products.append(scale * factor)
    products = np.asarray(products)
    error = float((np.max(products) - np.min(products)) / np.mean(products))
    return VerificationMetric(
        "V7",
        "full-frame prestress/geometric-stiffness buckling scaling",
        error,
        1.0e-8,
        "relative spread in critical physical load",
        error <= 1.0e-8,
    )


def run_verification_ladder() -> list[VerificationMetric]:
    return [
        verify_v1_cantilever(),
        verify_v2_mesh_convergence(),
        verify_v3_natural_frequency(),
        verify_v4_euler_buckling(),
        verify_v5_global_checks(),
        verify_v6_adjoint_gradient(),
        verify_v7_prestress_buckling_scaling(),
    ]


def verification_as_dict() -> dict:
    metrics = run_verification_ladder()
    return {
        "all_passed": all(metric.passed for metric in metrics),
        "tests": [asdict(metric) for metric in metrics],
        "pending": [],
    }

