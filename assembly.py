"""Sparse global assembly and finite-element state solution."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.linalg import spsolve

from frame_element import (
    local_axes,
    local_consistent_mass,
    local_geometric_stiffness,
    local_stiffness,
    transformation_matrix,
    uniform_load_vector,
)
from model import BicycleModel, FrameMesh, LoadCase


@dataclass(frozen=True)
class ElementCache:
    dofs: np.ndarray
    length: float
    transform: np.ndarray
    local_stiffness: np.ndarray


@dataclass(frozen=True)
class Assembly:
    stiffness: csr_matrix
    mass: csr_matrix
    elements: tuple[ElementCache, ...]


def _dofs(node_a: int, node_b: int) -> np.ndarray:
    return np.concatenate((np.arange(6 * node_a, 6 * node_a + 6), np.arange(6 * node_b, 6 * node_b + 6)))


def _add_dense_triplets(rows: list[int], cols: list[int], data: list[float], dofs: np.ndarray, matrix: np.ndarray) -> None:
    row_index, col_index = np.meshgrid(dofs, dofs, indexing="ij")
    rows.extend(row_index.ravel().tolist())
    cols.extend(col_index.ravel().tolist())
    data.extend(matrix.ravel().tolist())


def assemble_system(model: BicycleModel, mesh: FrameMesh) -> Assembly:
    ndof = 6 * len(mesh.coordinates)
    k_rows: list[int] = []
    k_cols: list[int] = []
    k_data: list[float] = []
    m_rows: list[int] = []
    m_cols: list[int] = []
    m_data: list[float] = []
    caches: list[ElementCache] = []

    for element in mesh.elements:
        point_a = mesh.coordinates[element.node_a]
        point_b = mesh.coordinates[element.node_b]
        length, rotation = local_axes(point_a, point_b)
        transform = transformation_matrix(rotation)
        section = model.sections[element.group]
        k_local = local_stiffness(
            model.material.youngs_modulus,
            model.material.shear_modulus,
            section.area,
            section.second_moment,
            section.second_moment,
            section.polar_moment,
            length,
        )
        m_local = local_consistent_mass(model.material.density, section.area, section.polar_moment, length)
        k_global = transform.T @ k_local @ transform
        m_global = transform.T @ m_local @ transform
        dofs = _dofs(element.node_a, element.node_b)
        _add_dense_triplets(k_rows, k_cols, k_data, dofs, k_global)
        _add_dense_triplets(m_rows, m_cols, m_data, dofs, m_global)
        caches.append(ElementCache(dofs, length, transform, k_local))

    stiffness = coo_matrix((k_data, (k_rows, k_cols)), shape=(ndof, ndof)).tocsr()
    mass = coo_matrix((m_data, (m_rows, m_cols)), shape=(ndof, ndof)).tocsr()
    return Assembly(stiffness, mass, tuple(caches))


def assemble_load(
    model: BicycleModel,
    mesh: FrameMesh,
    load_case: LoadCase,
    assembly: Assembly,
    gravity: float = 9.80665,
) -> tuple[np.ndarray, tuple[np.ndarray, ...]]:
    load = np.zeros(6 * len(mesh.coordinates), dtype=float)
    for node_name, nodal_load in load_case.nodal_loads.items():
        node_index = mesh.reference_node_index[node_name]
        load[6 * node_index : 6 * node_index + 6] += nodal_load

    element_local_loads: list[np.ndarray] = []
    for element, cache in zip(mesh.elements, assembly.elements):
        local_load = np.zeros(12, dtype=float)
        if load_case.include_self_weight:
            section = model.sections[element.group]
            global_q = np.array([0.0, 0.0, -model.material.density * section.area * gravity])
            rotation = cache.transform[:3, :3]
            local_load = uniform_load_vector(rotation @ global_q, cache.length)
            load[cache.dofs] += cache.transform.T @ local_load
        element_local_loads.append(local_load)
    return load, tuple(element_local_loads)


def solve_static(stiffness: csr_matrix, load: np.ndarray, constrained_dofs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ndof = stiffness.shape[0]
    all_dofs = np.arange(ndof)
    free_dofs = np.setdiff1d(all_dofs, constrained_dofs, assume_unique=False)
    displacement = np.zeros(ndof, dtype=float)
    displacement[free_dofs] = spsolve(stiffness[free_dofs][:, free_dofs], load[free_dofs])
    reaction = stiffness @ displacement - load
    return displacement, np.asarray(reaction)


def assemble_geometric_stiffness(
    mesh: FrameMesh,
    assembly: Assembly,
    axial_forces: np.ndarray,
) -> csr_matrix:
    ndof = assembly.stiffness.shape[0]
    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    for cache, axial_force in zip(assembly.elements, axial_forces):
        kg_local = local_geometric_stiffness(float(axial_force), cache.length)
        kg_global = cache.transform.T @ kg_local @ cache.transform
        _add_dense_triplets(rows, cols, data, cache.dofs, kg_global)
    return coo_matrix((data, (rows, cols)), shape=(ndof, ndof)).tocsr()

