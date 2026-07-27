from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from face_flux_mapping import (
    FaceFluxModel,
    build_face_flux_model,
    dual_energy,
    primal_energy,
    reconstruct_edge_spins,
)
from lqa_solver import LQASolver
from topology_mapping import PlanarMapping


@dataclass(frozen=True)
class SymLQAResult:
    model: FaceFluxModel
    face_spins: np.ndarray
    edge_spins: np.ndarray
    energy: float
    history: tuple[float, ...]


def solve(
    mapping: PlanarMapping,
    fields: Sequence[float],
    couplings: Mapping[tuple[int, int], float],
    *,
    batch_size: int = 16,
    iterations: int = 500,
    gamma: float = 0.03,
    learning_rate: float = 0.3,
    init_scale: float = 0.1,
    seed: int = 0,
) -> SymLQAResult:
    model = build_face_flux_model(mapping, fields, couplings)
    result = LQASolver(
        model.fields,
        model.couplings,
        batch_size=batch_size,
        iterations=iterations,
        gamma=gamma,
        learning_rate=learning_rate,
        init_scale=init_scale,
        seed=seed,
    ).solve()
    index = int(np.argmin(result.best_energies))
    face_spins = result.best_spins[:, index].copy()
    edge_spins = reconstruct_edge_spins(mapping, face_spins)
    transformed_energy = dual_energy(model, face_spins)
    original_energy = primal_energy(model, edge_spins)
    if not np.isclose(transformed_energy, original_energy, atol=1e-9):
        raise RuntimeError("primal and transformed energies do not match")
    return SymLQAResult(
        model=model,
        face_spins=face_spins,
        edge_spins=edge_spins,
        energy=transformed_energy,
        history=result.history,
    )
