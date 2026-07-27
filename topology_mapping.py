from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
import random
from typing import Iterable, Mapping, Sequence


Coordinate = tuple[float, float]
Edge = tuple[int, int]


@dataclass(frozen=True)
class Face:
    id: int
    vertices: tuple[int, ...]
    edge_ids: tuple[int, ...]


@dataclass(frozen=True)
class PlanarMapping:
    coordinates: dict[int, Coordinate]
    edges: tuple[Edge, ...]
    faces: tuple[Face, ...]
    dual_edges: tuple[tuple[int, int, int], ...]
    boundary_edge_ids: tuple[int, ...]

    @property
    def num_vertices(self) -> int:
        return len(self.coordinates)

    @property
    def num_edges(self) -> int:
        return len(self.edges)

    @property
    def num_faces(self) -> int:
        return len(self.faces)

    def incident_edge_ids(self) -> tuple[tuple[int, ...], ...]:
        incident = {vertex: [] for vertex in self.coordinates}
        for edge_id, (u, v) in enumerate(self.edges):
            incident[u].append(edge_id)
            incident[v].append(edge_id)
        return tuple(tuple(incident[vertex]) for vertex in sorted(incident))


def _normalize_edges(edges: Iterable[Edge]) -> tuple[Edge, ...]:
    result = set()
    for u, v in edges:
        u = int(u)
        v = int(v)
        if u == v:
            raise ValueError("self-loops are not supported")
        result.add((u, v) if u < v else (v, u))
    return tuple(sorted(result))


def _signed_area(vertices: Sequence[int], coordinates: Mapping[int, Coordinate]) -> float:
    area = 0.0
    for index, u in enumerate(vertices):
        v = vertices[(index + 1) % len(vertices)]
        x1, y1 = coordinates[u]
        x2, y2 = coordinates[v]
        area += x1 * y2 - x2 * y1
    return 0.5 * area


def _rotation_system(
    coordinates: Mapping[int, Coordinate], edges: Sequence[Edge]
) -> dict[int, tuple[int, ...]]:
    neighbors = {vertex: [] for vertex in coordinates}
    for u, v in edges:
        if u not in coordinates or v not in coordinates:
            raise ValueError("an edge references an unknown vertex")
        neighbors[u].append(v)
        neighbors[v].append(u)

    rotation = {}
    for vertex, adjacent in neighbors.items():
        if not adjacent:
            raise ValueError("isolated vertices are not supported")
        x0, y0 = coordinates[vertex]
        rotation[vertex] = tuple(
            sorted(
                adjacent,
                key=lambda other: math.atan2(
                    coordinates[other][1] - y0,
                    coordinates[other][0] - x0,
                ),
            )
        )
    return rotation


def extract_planar_mapping(
    coordinates: Mapping[int, Coordinate],
    edges: Iterable[Edge],
    area_tolerance: float = 1e-10,
) -> PlanarMapping:
    coordinates = {
        int(vertex): (float(point[0]), float(point[1]))
        for vertex, point in coordinates.items()
    }
    edges = _normalize_edges(edges)
    if not edges:
        raise ValueError("the graph has no edges")

    rotation = _rotation_system(coordinates, edges)
    visited: set[tuple[int, int]] = set()
    cycles: list[tuple[int, ...]] = []

    for u, v in edges:
        for start in ((u, v), (v, u)):
            if start in visited:
                continue
            current = start
            cycle = []
            for _ in range(2 * len(edges) + 1):
                if current in visited and current != start:
                    raise ValueError("invalid planar embedding")
                visited.add(current)
                a, b = current
                cycle.append(a)
                adjacent = rotation[b]
                index = adjacent.index(a)
                current = (b, adjacent[(index - 1) % len(adjacent)])
                if current == start:
                    break
            else:
                raise ValueError("face traversal did not close")

            if len(cycle) >= 3 and _signed_area(cycle, coordinates) > area_tolerance:
                cycles.append(tuple(cycle))

    cycles.sort(
        key=lambda cycle: (
            sum(coordinates[v][1] for v in cycle) / len(cycle),
            sum(coordinates[v][0] for v in cycle) / len(cycle),
        )
    )

    edge_ids = {edge: index for index, edge in enumerate(edges)}
    edge_faces: dict[int, list[int]] = {index: [] for index in range(len(edges))}
    faces = []

    for face_id, cycle in enumerate(cycles):
        walked = []
        for index, u in enumerate(cycle):
            v = cycle[(index + 1) % len(cycle)]
            walked.append(edge_ids[(u, v) if u < v else (v, u)])
        counts = Counter(walked)
        face_edges = tuple(
            edge_id for edge_id, count in sorted(counts.items()) if count % 2 == 1
        )
        for edge_id in face_edges:
            edge_faces[edge_id].append(face_id)
        faces.append(Face(face_id, cycle, face_edges))

    dual_edges = []
    boundary_edges = []
    for edge_id, adjacent in edge_faces.items():
        adjacent = sorted(set(adjacent))
        if len(adjacent) == 2:
            dual_edges.append((adjacent[0], adjacent[1], edge_id))
        elif len(adjacent) == 1:
            boundary_edges.append(edge_id)
        elif len(adjacent) > 2:
            raise ValueError("an edge belongs to more than two bounded faces")

    return PlanarMapping(
        coordinates=dict(coordinates),
        edges=edges,
        faces=tuple(faces),
        dual_edges=tuple(sorted(dual_edges)),
        boundary_edge_ids=tuple(sorted(boundary_edges)),
    )


def grid_embedding(rows: int, columns: int) -> tuple[dict[int, Coordinate], tuple[Edge, ...]]:
    if rows < 1 or columns < 1:
        raise ValueError("rows and columns must be positive")

    coordinates = {}
    for row in range(rows + 1):
        for column in range(columns + 1):
            vertex = row * (columns + 1) + column
            coordinates[vertex] = (float(column), float(row))

    edges = []
    for row in range(rows + 1):
        for column in range(columns):
            u = row * (columns + 1) + column
            edges.append((u, u + 1))
    for row in range(rows):
        for column in range(columns + 1):
            u = row * (columns + 1) + column
            edges.append((u, u + columns + 1))
    return coordinates, tuple(edges)


def _is_connected(vertices: Iterable[int], edges: Sequence[Edge]) -> bool:
    vertices = tuple(vertices)
    if not vertices:
        return True
    adjacency = {vertex: [] for vertex in vertices}
    for u, v in edges:
        adjacency[u].append(v)
        adjacency[v].append(u)
    seen = {vertices[0]}
    pending = [vertices[0]]
    while pending:
        vertex = pending.pop()
        for neighbor in adjacency[vertex]:
            if neighbor not in seen:
                seen.add(neighbor)
                pending.append(neighbor)
    return len(seen) == len(vertices)


def irregular_grid_embedding(
    rows: int,
    columns: int,
    *,
    jitter: float = 0.1,
    remove_internal_fraction: float = 0.1,
    seed: int = 0,
) -> tuple[dict[int, Coordinate], tuple[Edge, ...]]:
    if not 0.0 <= jitter < 0.25:
        raise ValueError("jitter must be in [0, 0.25)")
    if not 0.0 <= remove_internal_fraction < 1.0:
        raise ValueError("remove_internal_fraction must be in [0, 1)")

    coordinates, edges = grid_embedding(rows, columns)
    rng = random.Random(seed)
    for row in range(1, rows):
        for column in range(1, columns):
            vertex = row * (columns + 1) + column
            x, y = coordinates[vertex]
            coordinates[vertex] = (
                x + rng.uniform(-jitter, jitter),
                y + rng.uniform(-jitter, jitter),
            )

    internal = []
    for u, v in edges:
        if v - u == 1:
            row = u // (columns + 1)
            is_internal = 0 < row < rows
        else:
            column = u % (columns + 1)
            is_internal = 0 < column < columns
        if is_internal:
            internal.append((u, v))

    rng.shuffle(internal)
    remaining = set(_normalize_edges(edges))
    target = round(remove_internal_fraction * len(internal))
    removed = 0
    for edge in internal:
        if removed >= target:
            break
        trial = tuple(sorted(remaining - {edge}))
        if _is_connected(coordinates, trial):
            remaining.remove(edge)
            removed += 1
    return coordinates, tuple(sorted(remaining))
