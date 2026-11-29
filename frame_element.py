"""Three-dimensional Euler-Bernoulli frame-element routines."""

from __future__ import annotations

import numpy as np

from sections import TubeSection


def material_shear_modulus(youngs_modulus: float, poisson_ratio: float) -> float:
    return youngs_modulus / (2.0 * (1.0 + poisson_ratio))


def local_axes(point_a: np.ndarray, point_b: np.ndarray) -> tuple[float, np.ndarray]:
    """Return element length and a robust global-to-local rotation matrix.

    The rows of ``rotation`` are the local x, y and z unit vectors expressed
    in global coordinates. Selecting the least-aligned global basis vector
    avoids the common singularity for members parallel to global x or z.
    """

    delta = np.asarray(point_b, dtype=float) - np.asarray(point_a, dtype=float)
    length = float(np.linalg.norm(delta))
    if length <= 1.0e-12:
        raise ValueError("frame element has zero length")

    ex = delta / length
    basis = np.eye(3)
    reference = basis[int(np.argmin(np.abs(basis @ ex)))]
    ey = np.cross(reference, ex)
    ey /= np.linalg.norm(ey)
    ez = np.cross(ex, ey)
    rotation = np.vstack((ex, ey, ez))
    return length, rotation


def transformation_matrix(rotation: np.ndarray) -> np.ndarray:
    transform = np.zeros((12, 12), dtype=float)
    for start in (0, 3, 6, 9):
        transform[start : start + 3, start : start + 3] = rotation
    return transform


def local_stiffness(
    youngs_modulus: float,
    shear_modulus: float,
    area: float,
    iy: float,
    iz: float,
    polar_moment: float,
    length: float,
) -> np.ndarray:
    """Return the 12-by-12 local stiffness of a 3D frame element."""

    k = np.zeros((12, 12), dtype=float)

    axial = youngs_modulus * area / length
    torsion = shear_modulus * polar_moment / length
    k[0, 0] = k[6, 6] = axial
    k[0, 6] = k[6, 0] = -axial
    k[3, 3] = k[9, 9] = torsion
    k[3, 9] = k[9, 3] = -torsion

    # Transverse local-y displacement bends about local z.
    c1 = 12.0 * youngs_modulus * iz / length**3
    c2 = 6.0 * youngs_modulus * iz / length**2
    c3 = 4.0 * youngs_modulus * iz / length
    c4 = 2.0 * youngs_modulus * iz / length
    indices = (1, 5, 7, 11)
    block = np.array(
        [[c1, c2, -c1, c2], [c2, c3, -c2, c4], [-c1, -c2, c1, -c2], [c2, c4, -c2, c3]]
    )
    k[np.ix_(indices, indices)] += block

    # Transverse local-z displacement bends about local y.
    c1 = 12.0 * youngs_modulus * iy / length**3
    c2 = 6.0 * youngs_modulus * iy / length**2
    c3 = 4.0 * youngs_modulus * iy / length
    c4 = 2.0 * youngs_modulus * iy / length
    indices = (2, 4, 8, 10)
    block = np.array(
        [[c1, -c2, -c1, -c2], [-c2, c3, c2, c4], [-c1, c2, c1, c2], [-c2, c4, c2, c3]]
    )
    k[np.ix_(indices, indices)] += block
    return k


def local_consistent_mass(density: float, area: float, polar_moment: float, length: float) -> np.ndarray:
    """Return a consistent 3D frame mass matrix including rotary inertia."""

    mass = np.zeros((12, 12), dtype=float)
    scale = density * area * length / 420.0
    mass[0, 0] = mass[6, 6] = 140.0 * scale
    mass[0, 6] = mass[6, 0] = 70.0 * scale

    for indices, sign in (((1, 5, 7, 11), 1.0), ((2, 4, 8, 10), -1.0)):
        block = np.array(
            [
                [156.0, sign * 22.0 * length, 54.0, -sign * 13.0 * length],
                [sign * 22.0 * length, 4.0 * length**2, sign * 13.0 * length, -3.0 * length**2],
                [54.0, sign * 13.0 * length, 156.0, -sign * 22.0 * length],
                [-sign * 13.0 * length, -3.0 * length**2, -sign * 22.0 * length, 4.0 * length**2],
            ]
        )
        mass[np.ix_(indices, indices)] += scale * block

    rotary_scale = density * polar_moment * length / 6.0
    mass[3, 3] = mass[9, 9] = 2.0 * rotary_scale
    mass[3, 9] = mass[9, 3] = rotary_scale
    return mass


def local_geometric_stiffness(axial_force: float, length: float) -> np.ndarray:
    """Return the initial-stress matrix for a constant member axial force.

    ``axial_force`` is positive in tension and negative in compression.
    """

    kg = np.zeros((12, 12), dtype=float)
    scale = axial_force / (30.0 * length)
    for indices, sign in (((1, 5, 7, 11), 1.0), ((2, 4, 8, 10), -1.0)):
        block = np.array(
            [
                [36.0, sign * 3.0 * length, -36.0, sign * 3.0 * length],
                [sign * 3.0 * length, 4.0 * length**2, -sign * 3.0 * length, -length**2],
                [-36.0, -sign * 3.0 * length, 36.0, -sign * 3.0 * length],
                [sign * 3.0 * length, -length**2, -sign * 3.0 * length, 4.0 * length**2],
            ]
        )
        kg[np.ix_(indices, indices)] += scale * block
    return kg


def uniform_load_vector(local_load_per_length: np.ndarray, length: float) -> np.ndarray:
    """Consistent local nodal load for a uniform global body/load vector."""

    qx, qy, qz = np.asarray(local_load_per_length, dtype=float)
    load = np.zeros(12, dtype=float)
    load[[0, 6]] = qx * length / 2.0
    load[[1, 7]] = qy * length / 2.0
    load[5] = qy * length**2 / 12.0
    load[11] = -qy * length**2 / 12.0
    load[[2, 8]] = qz * length / 2.0
    load[4] = -qz * length**2 / 12.0
    load[10] = qz * length**2 / 12.0
    return load


def end_stress_utilization(local_end_force: np.ndarray, section: TubeSection, allowable: float) -> np.ndarray:
    """Conservative von Mises utilization at both element ends."""

    force = np.asarray(local_end_force, dtype=float)
    values = []
    for start in (0, 6):
        axial = abs(force[start]) / section.area
        torsion = abs(force[start + 3]) * section.outer_radius / section.polar_moment
        bending = (
            np.hypot(force[start + 4], force[start + 5])
            * section.outer_radius
            / section.second_moment
        )
        normal = axial + bending
        von_mises = np.sqrt(normal**2 + 3.0 * torsion**2)
        values.append(von_mises / allowable)
    return np.asarray(values)
