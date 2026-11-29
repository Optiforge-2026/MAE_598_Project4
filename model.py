"""Canonical eight-node bicycle-frame model and its 25 design variables."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from sections import TubeSection


DOF_LABELS = ("ux", "uy", "uz", "rx", "ry", "rz")
GROUP_ORDER = ("seat", "top", "down", "head", "chainstay", "seatstay", "fork")


@dataclass(frozen=True)
class Material:
    name: str = "6061-T6 aluminum"
    youngs_modulus: float = 68.3e9
    poisson_ratio: float = 0.33
    density: float = 2700.0
    yield_strength: float = 276.0e6
    allowable_stress: float = 138.0e6

    @property
    def shear_modulus(self) -> float:
        return self.youngs_modulus / (2.0 * (1.0 + self.poisson_ratio))


@dataclass(frozen=True)
class PhysicalMember:
    name: str
    node_a: str
    node_b: str
    group: str


@dataclass(frozen=True)
class MeshElement:
    name: str
    physical_member: str
    node_a: int
    node_b: int
    group: str


@dataclass(frozen=True)
class FrameMesh:
    coordinates: np.ndarray
    elements: tuple[MeshElement, ...]
    reference_node_index: dict[str, int]


@dataclass(frozen=True)
class LoadCase:
    name: str
    description: str
    nodal_loads: dict[str, np.ndarray]
    include_self_weight: bool = True


@dataclass(frozen=True)
class BicycleModel:
    nodes: dict[str, np.ndarray]
    members: tuple[PhysicalMember, ...]
    sections: dict[str, TubeSection]
    supports: dict[str, tuple[str, ...]]
    load_cases: dict[str, LoadCase]
    material: Material
    wheel_radius: float
    design_names: tuple[str, ...]
    design_lower: np.ndarray
    design_upper: np.ndarray

    def mesh(self, elements_per_member: int = 2) -> FrameMesh:
        if elements_per_member < 1:
            raise ValueError("elements_per_member must be at least one")

        reference_names = tuple(self.nodes)
        coordinates = [np.asarray(self.nodes[name], dtype=float) for name in reference_names]
        reference_node_index = {name: index for index, name in enumerate(reference_names)}
        elements: list[MeshElement] = []

        for member in self.members:
            point_a = np.asarray(self.nodes[member.node_a], dtype=float)
            point_b = np.asarray(self.nodes[member.node_b], dtype=float)
            chain = [reference_node_index[member.node_a]]
            for division in range(1, elements_per_member):
                fraction = division / elements_per_member
                coordinates.append((1.0 - fraction) * point_a + fraction * point_b)
                chain.append(len(coordinates) - 1)
            chain.append(reference_node_index[member.node_b])
            for local_index, (node_a, node_b) in enumerate(zip(chain[:-1], chain[1:]), start=1):
                elements.append(
                    MeshElement(
                        name=f"{member.name}_e{local_index}",
                        physical_member=member.name,
                        node_a=node_a,
                        node_b=node_b,
                        group=member.group,
                    )
                )

        return FrameMesh(
            coordinates=np.asarray(coordinates, dtype=float),
            elements=tuple(elements),
            reference_node_index=reference_node_index,
        )

    def design_vector(self) -> np.ndarray:
        values = [self.sections[group].outer_diameter for group in GROUP_ORDER]
        values.extend(self.sections[group].wall_thickness for group in GROUP_ORDER)
        for node in ("N3", "N4", "N5", "N6"):
            values.extend((self.nodes[node][0], self.nodes[node][2]))
        values.extend(
            (
                self.nodes["N7"][0],
                self.nodes["N1"][1] - self.nodes["N2"][1],
                self.nodes["N7"][1] - self.nodes["N8"][1],
            )
        )
        return np.asarray(values, dtype=float)

    def with_design_vector(self, design: np.ndarray) -> "BicycleModel":
        design = np.asarray(design, dtype=float)
        if design.shape != (25,):
            raise ValueError("the bicycle design vector must contain 25 variables")

        sections = {
            group: TubeSection(design[index], design[7 + index])
            for index, group in enumerate(GROUP_ORDER)
        }
        nodes = {name: np.array(value, dtype=float, copy=True) for name, value in self.nodes.items()}
        cursor = 14
        for node in ("N3", "N4", "N5", "N6"):
            nodes[node][0] = design[cursor]
            nodes[node][2] = design[cursor + 1]
            cursor += 2

        wheelbase, rear_width, front_width = design[22:25]
        nodes["N1"] = np.array([0.0, +rear_width / 2.0, self.wheel_radius])
        nodes["N2"] = np.array([0.0, -rear_width / 2.0, self.wheel_radius])
        nodes["N7"] = np.array([wheelbase, +front_width / 2.0, self.wheel_radius])
        nodes["N8"] = np.array([wheelbase, -front_width / 2.0, self.wheel_radius])
        return replace(self, nodes=nodes, sections=sections)

    def constrained_dofs(self, mesh: FrameMesh) -> np.ndarray:
        dofs: list[int] = []
        for node_name, labels in self.supports.items():
            node_index = mesh.reference_node_index[node_name]
            for label in labels:
                dofs.append(6 * node_index + DOF_LABELS.index(label))
        return np.asarray(sorted(set(dofs)), dtype=int)


def _load(**components: float) -> np.ndarray:
    vector = np.zeros(6, dtype=float)
    for name, value in components.items():
        vector[DOF_LABELS.index(name)] = value
    return vector


def baseline_model() -> BicycleModel:
    """Return the agreed 8-node, 10-member, 25-variable baseline.

    The coordinates are an implementation baseline inherited from the team
    prototype. They are not claimed to be a final large-MTB geometry; the
    project keeps those geometry envelopes as provisional until the team
    selects one internally consistent target size.
    """

    wheel_radius = 0.350
    nodes = {
        "N1": np.array([0.000, +0.065, wheel_radius]),
        "N2": np.array([0.000, -0.065, wheel_radius]),
        "N3": np.array([0.410, 0.000, 0.285]),
        "N4": np.array([0.385, 0.000, 0.760]),
        "N5": np.array([0.875, 0.000, 0.735]),
        "N6": np.array([0.905, 0.000, 0.565]),
        "N7": np.array([1.080, +0.050, wheel_radius]),
        "N8": np.array([1.080, -0.050, wheel_radius]),
    }
    members = (
        PhysicalMember("M1", "N3", "N4", "seat"),
        PhysicalMember("M2", "N4", "N5", "top"),
        PhysicalMember("M3", "N3", "N6", "down"),
        PhysicalMember("M4", "N6", "N5", "head"),
        PhysicalMember("M5", "N1", "N3", "chainstay"),
        PhysicalMember("M6", "N2", "N3", "chainstay"),
        PhysicalMember("M7", "N1", "N4", "seatstay"),
        PhysicalMember("M8", "N2", "N4", "seatstay"),
        PhysicalMember("M9", "N6", "N7", "fork"),
        PhysicalMember("M10", "N6", "N8", "fork"),
    )
    sections = {
        "seat": TubeSection(0.034, 0.0020),
        "top": TubeSection(0.036, 0.0020),
        "down": TubeSection(0.046, 0.0020),
        "head": TubeSection(0.044, 0.0025),
        "chainstay": TubeSection(0.022, 0.0018),
        "seatstay": TubeSection(0.018, 0.0016),
        "fork": TubeSection(0.032, 0.0020),
    }
    supports = {
        "N1": ("ux", "uy", "uz"),
        "N2": ("uz",),
        "N7": ("uy", "uz"),
        "N8": ("uz",),
    }
    load_cases = {
        "LC1": LoadCase(
            "LC1",
            "equivalent seated-rider vertical load transferred to frame interfaces",
            {"N4": _load(uz=-1544.6), "N5": _load(uz=-662.0)},
        ),
        "LC2_POS": LoadCase(
            "LC2_POS",
            "equivalent bottom-bracket torsion and standing-rider load, positive side",
            {"N3": _load(uz=-1800.0, ry=250.0), "N5": _load(uy=+300.0)},
        ),
        "LC2_NEG": LoadCase(
            "LC2_NEG",
            "equivalent bottom-bracket torsion and standing-rider load, mirrored side",
            {"N3": _load(uz=-1800.0, ry=-250.0), "N5": _load(uy=-300.0)},
        ),
    }

    design_names = tuple(
        [f"D_{group}" for group in GROUP_ORDER]
        + [f"t_{group}" for group in GROUP_ORDER]
        + [f"{axis}_{node}" for node in ("N3", "N4", "N5", "N6") for axis in ("x", "z")]
        + ["wheelbase", "rear_dropout_width", "front_dropout_width"]
    )
    diameter_bounds = {
        "seat": (0.025, 0.050),
        "top": (0.025, 0.055),
        "down": (0.030, 0.060),
        "head": (0.030, 0.060),
        "chainstay": (0.015, 0.035),
        "seatstay": (0.012, 0.030),
        "fork": (0.020, 0.050),
    }
    lower = [diameter_bounds[group][0] for group in GROUP_ORDER] + [0.001] * 7
    upper = [diameter_bounds[group][1] for group in GROUP_ORDER] + [0.004] * 7
    lower += [0.35, 0.27, 0.25, 0.65, 0.72, 0.62, 0.75, 0.45, 1.00, 0.120, 0.090]
    upper += [0.48, 0.34, 0.48, 0.90, 1.02, 1.00, 1.08, 0.82, 1.30, 0.160, 0.120]

    return BicycleModel(
        nodes=nodes,
        members=members,
        sections=sections,
        supports=supports,
        load_cases=load_cases,
        material=Material(),
        wheel_radius=wheel_radius,
        design_names=design_names,
        design_lower=np.asarray(lower, dtype=float),
        design_upper=np.asarray(upper, dtype=float),
    )

