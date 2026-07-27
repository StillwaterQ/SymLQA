from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from topology_mapping import PlanarMapping


@dataclass(frozen=True)
class FaceFluxModel:
    mapping: PlanarMapping
    fields: np.ndarray
    couplings: tuple[tuple[int, int, float], ...]


def build_face_flux_model(
    mapping: PlanarMapping,
    fields: Sequence[float],
    couplings: Mapping[tuple[int, int], float],
) -> FaceFluxModel:
    fields = np.asarray(fields, dtype=float).reshape(-1)
    if fields.size != mapping.num_faces:
        raise ValueError("fields must contain one value per bounded face")

    allowed = {(min(p, q), max(p, q)) for p, q, _ in mapping.dual_edges}
    values: dict[tuple[int, int], float] = {}
    for (p, q), coupling in couplings.items():
        pair = (min(int(p), int(q)), max(int(p), int(q)))
        if pair[0] == pair[1]:
            raise ValueError("self-couplings are not supported")
        if pair not in allowed:
            raise ValueError("coupled faces must share a primal edge")
        values[pair] = values.get(pair, 0.0) + float(coupling)

    return FaceFluxModel(
        mapping=mapping,
        fields=fields.copy(),
        couplings=tuple((p, q, value) for (p, q), value in sorted(values.items())),
    )


def face_fluxes(mapping: PlanarMapping, edge_spins: Sequence[float]) -> np.ndarray:
    edge_spins = np.asarray(edge_spins, dtype=float).reshape(-1)
    if edge_spins.size != mapping.num_edges:
        raise ValueError("edge_spins has the wrong length")
    return np.asarray(
        [np.prod(edge_spins[list(face.edge_ids)]) for face in mapping.faces],
        dtype=float,
    )


def dual_energy(model: FaceFluxModel, face_spins: Sequence[float]) -> float:
    face_spins = np.asarray(face_spins, dtype=float).reshape(-1)
    if face_spins.size != model.mapping.num_faces:
        raise ValueError("face_spins has the wrong length")
    energy = -float(model.fields @ face_spins)
    for p, q, coupling in model.couplings:
        energy -= coupling * face_spins[p] * face_spins[q]
    return float(energy)


def primal_energy(model: FaceFluxModel, edge_spins: Sequence[float]) -> float:
    return dual_energy(model, face_fluxes(model.mapping, edge_spins))


def reconstruct_edge_spins(
    mapping: PlanarMapping, face_spins: Sequence[float]
) -> np.ndarray:
    face_spins = np.asarray(face_spins, dtype=float).reshape(-1)
    if face_spins.size != mapping.num_faces:
        raise ValueError("face_spins has the wrong length")
    if np.any(np.abs(np.abs(face_spins) - 1.0) > 1e-9):
        raise ValueError("face_spins must contain only -1 and +1")

    matrix = np.zeros((mapping.num_faces, mapping.num_edges + 1), dtype=np.uint8)
    for row, face in enumerate(mapping.faces):
        matrix[row, list(face.edge_ids)] = 1
        matrix[row, -1] = int(face_spins[row] < 0)

    pivot_columns = []
    pivot_row = 0
    for column in range(mapping.num_edges):
        candidates = np.flatnonzero(matrix[pivot_row:, column])
        if candidates.size == 0:
            continue
        selected = pivot_row + int(candidates[0])
        if selected != pivot_row:
            matrix[[pivot_row, selected]] = matrix[[selected, pivot_row]]
        for row in range(mapping.num_faces):
            if row != pivot_row and matrix[row, column]:
                matrix[row] ^= matrix[pivot_row]
        pivot_columns.append(column)
        pivot_row += 1
        if pivot_row == mapping.num_faces:
            break

    for row in range(pivot_row, mapping.num_faces):
        if not matrix[row, :-1].any() and matrix[row, -1]:
            raise ValueError("the requested face assignment is not reconstructible")

    bits = np.zeros(mapping.num_edges, dtype=np.uint8)
    for row, column in reversed(list(enumerate(pivot_columns))):
        known = int(np.dot(matrix[row, column + 1 : -1], bits[column + 1 :]) % 2)
        bits[column] = matrix[row, -1] ^ known
    return 1.0 - 2.0 * bits.astype(float)
