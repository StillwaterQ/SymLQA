from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Mapping, Sequence

import numpy as np

from face_flux_mapping import FaceFluxModel, build_face_flux_model, dual_energy
from topology_mapping import (
    PlanarMapping,
    extract_planar_mapping,
    grid_embedding,
    irregular_grid_embedding,
)


Term = tuple[tuple[int, ...], float]
SparseProblem = dict[int, tuple[Term, ...]]


@dataclass(frozen=True)
class BenchmarkInstance:
    mapping: PlanarMapping
    model: FaceFluxModel
    primal_problem: SparseProblem
    dual_problem: SparseProblem
    planted_face_spins: np.ndarray
    ground_energy: float
    gauge_constraints: tuple[tuple[int, ...], ...]


def _canonical_cycle(cycle: Sequence[int]) -> tuple[int, ...]:
    values = tuple(cycle)
    candidates = []
    for oriented in (values, tuple(reversed(values))):
        minimum = min(oriented)
        for index, value in enumerate(oriented):
            if value == minimum:
                candidates.append(oriented[index:] + oriented[:index])
    return min(candidates)


def _dual_cycles(mapping: PlanarMapping) -> tuple[tuple[int, ...], ...]:
    centers = {}
    vertex_faces = {vertex: [] for vertex in mapping.coordinates}
    for face in mapping.faces:
        vertices = tuple(dict.fromkeys(face.vertices))
        centers[face.id] = (
            sum(mapping.coordinates[v][0] for v in vertices) / len(vertices),
            sum(mapping.coordinates[v][1] for v in vertices) / len(vertices),
        )
        for vertex in vertices:
            vertex_faces[vertex].append(face.id)

    allowed = {(min(p, q), max(p, q)) for p, q, _ in mapping.dual_edges}
    xs = [point[0] for point in mapping.coordinates.values()]
    ys = [point[1] for point in mapping.coordinates.values()]
    cycles = set()
    for vertex, adjacent in vertex_faces.items():
        x0, y0 = mapping.coordinates[vertex]
        if not (min(xs) < x0 < max(xs) and min(ys) < y0 < max(ys)):
            continue
        ordered = sorted(
            set(adjacent),
            key=lambda face_id: math.atan2(
                centers[face_id][1] - y0, centers[face_id][0] - x0
            ),
        )
        if len(ordered) < 3:
            continue
        if all(
            (min(ordered[i], ordered[(i + 1) % len(ordered)]),
             max(ordered[i], ordered[(i + 1) % len(ordered)])) in allowed
            for i in range(len(ordered))
        ):
            cycles.add(_canonical_cycle(ordered))
    return tuple(sorted(cycles))


def _combine_terms(terms: Iterable[Term]) -> SparseProblem:
    combined: dict[tuple[int, ...], float] = {}
    for indices, coefficient in terms:
        key = tuple(sorted(indices))
        combined[key] = combined.get(key, 0.0) + float(coefficient)
    grouped: dict[int, list[Term]] = {}
    for indices, coefficient in sorted(combined.items()):
        if indices and abs(coefficient) >= 1e-14:
            grouped.setdefault(len(indices), []).append((indices, coefficient))
    return {order: tuple(values) for order, values in sorted(grouped.items())}


def _problems(model: FaceFluxModel) -> tuple[SparseProblem, SparseProblem]:
    primal_terms = []
    dual_terms = []
    for face_id, field in enumerate(model.fields):
        coefficient = -float(field)
        primal_terms.append((model.mapping.faces[face_id].edge_ids, coefficient))
        dual_terms.append(((face_id,), coefficient))
    for p, q, coupling in model.couplings:
        coefficient = -float(coupling)
        edges = tuple(
            sorted(
                set(model.mapping.faces[p].edge_ids)
                ^ set(model.mapping.faces[q].edge_ids)
            )
        )
        primal_terms.append((edges, coefficient))
        dual_terms.append(((p, q), coefficient))
    return _combine_terms(primal_terms), _combine_terms(dual_terms)


def _interior_constraints(mapping: PlanarMapping) -> tuple[tuple[int, ...], ...]:
    xs = [point[0] for point in mapping.coordinates.values()]
    ys = [point[1] for point in mapping.coordinates.values()]
    constraints = []
    for vertex, edge_ids in zip(sorted(mapping.coordinates), mapping.incident_edge_ids()):
        x, y = mapping.coordinates[vertex]
        if min(xs) < x < max(xs) and min(ys) < y < max(ys) and len(edge_ids) >= 3:
            constraints.append(edge_ids)
    return tuple(constraints)


def build_certified_instance(
    size: int,
    seed: int,
    *,
    irregular: bool = False,
    loop_density: float = 2.0,
    weak_ratio: float = 0.95,
    field_strength: float = 0.01,
) -> BenchmarkInstance:
    if size < 3:
        raise ValueError("size must be at least 3")
    if loop_density <= 0.0:
        raise ValueError("loop_density must be positive")
    if not 0.0 < weak_ratio < 1.0:
        raise ValueError("weak_ratio must be in (0, 1)")
    if field_strength < 0.0:
        raise ValueError("field_strength must be non-negative")

    if irregular:
        coordinates, edges = irregular_grid_embedding(size, size, seed=seed)
    else:
        coordinates, edges = grid_embedding(size, size)
    mapping = extract_planar_mapping(coordinates, edges)
    cycles = _dual_cycles(mapping)
    if not cycles:
        raise ValueError("the dual graph has no elementary cycles")

    rng = np.random.default_rng(seed + 10000)
    planted = rng.choice(np.array([-1.0, 1.0]), size=mapping.num_faces)
    fields = field_strength * planted
    couplings: dict[tuple[int, int], float] = {}
    count = max(1, round(loop_density * mapping.num_faces))
    for _ in range(count):
        cycle = cycles[int(rng.integers(len(cycles)))]
        weak_position = int(rng.integers(len(cycle)))
        strong = float(rng.uniform(0.8, 1.2))
        for position, p in enumerate(cycle):
            q = cycle[(position + 1) % len(cycle)]
            pair = (min(p, q), max(p, q))
            sign = planted[p] * planted[q]
            contribution = (
                -weak_ratio * strong * sign
                if position == weak_position
                else strong * sign
            )
            couplings[pair] = couplings.get(pair, 0.0) + contribution

    model = build_face_flux_model(mapping, fields, couplings)
    primal_problem, dual_problem = _problems(model)
    return BenchmarkInstance(
        mapping=mapping,
        model=model,
        primal_problem=primal_problem,
        dual_problem=dual_problem,
        planted_face_spins=planted,
        ground_energy=dual_energy(model, planted),
        gauge_constraints=_interior_constraints(mapping),
    )


def sparse_energy(problem: Mapping[int, Sequence[Term]], spins: Sequence[float]) -> float:
    values = np.asarray(spins, dtype=float).reshape(-1)
    return float(
        sum(
            coefficient * float(np.prod(values[list(indices)]))
            for terms in problem.values()
            for indices, coefficient in terms
        )
    )
