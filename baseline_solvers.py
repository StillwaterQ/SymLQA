from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Mapping, Sequence

import numpy as np

from benchmark_instances import SparseProblem, Term


@dataclass(frozen=True)
class BatchResult:
    best_spins: np.ndarray
    best_energies: np.ndarray
    runtime_seconds: float
    history: tuple[dict[str, float], ...]


class SparseObjective:
    def __init__(self, problem: Mapping[int, Sequence[Term]], variables: int):
        self.variables = int(variables)
        self.groups = {}
        for order, terms in problem.items():
            indices = np.asarray([term[0] for term in terms], dtype=np.int64)
            coefficients = np.asarray([term[1] for term in terms], dtype=float)
            if indices.shape != (len(terms), order):
                raise ValueError("invalid sparse term")
            self.groups[order] = (indices, coefficients)

    def energy(self, values: np.ndarray) -> np.ndarray:
        values = _batch(values, self.variables)
        result = np.zeros(values.shape[1], dtype=float)
        for indices, coefficients in self.groups.values():
            result += np.sum(
                coefficients[:, None] * np.prod(values[indices], axis=1), axis=0
            )
        return result

    def gradient(self, values: np.ndarray) -> np.ndarray:
        values = _batch(values, self.variables)
        result = np.zeros_like(values)
        for order, (indices, coefficients) in self.groups.items():
            selected = values[indices]
            for position in range(order):
                if order == 1:
                    products = np.ones((indices.shape[0], values.shape[1]))
                else:
                    keep = [index for index in range(order) if index != position]
                    products = np.prod(selected[:, keep, :], axis=1)
                np.add.at(
                    result,
                    indices[:, position],
                    coefficients[:, None] * products,
                )
        return result


class IsingObjective:
    def __init__(self, problem: Mapping[int, Sequence[Term]], variables: int):
        if set(problem) - {1, 2}:
            raise ValueError("the objective is not one- and two-body")
        self.variables = int(variables)
        self.linear = np.zeros(self.variables, dtype=float)
        for indices, coefficient in problem.get(1, ()):
            self.linear[indices[0]] += coefficient
        pairs = problem.get(2, ())
        self.p = np.asarray([indices[0] for indices, _ in pairs], dtype=np.int64)
        self.q = np.asarray([indices[1] for indices, _ in pairs], dtype=np.int64)
        self.couplings = np.asarray([coefficient for _, coefficient in pairs])

    def energy(self, values: np.ndarray) -> np.ndarray:
        values = _batch(values, self.variables)
        result = self.linear @ values
        if self.couplings.size:
            result += np.sum(
                self.couplings[:, None] * values[self.p] * values[self.q], axis=0
            )
        return np.asarray(result, dtype=float)

    def gradient(self, values: np.ndarray) -> np.ndarray:
        values = _batch(values, self.variables)
        result = np.broadcast_to(self.linear[:, None], values.shape).copy()
        if self.couplings.size:
            np.add.at(result, self.p, self.couplings[:, None] * values[self.q])
            np.add.at(result, self.q, self.couplings[:, None] * values[self.p])
        return result


def _batch(values: np.ndarray, variables: int) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if values.ndim == 1:
        values = values[:, None]
    if values.ndim != 2 or values.shape[0] != variables:
        raise ValueError("values has the wrong shape")
    return values


def run_lqa(
    objective: SparseObjective | IsingObjective,
    *,
    batch_size: int,
    steps: int,
    gamma: float,
    learning_rate: float,
    init_scale: float,
    seed: int,
    optimizer: str = "adam",
    momentum: float = 0.9,
    gauge_constraints: Sequence[Sequence[int]] = (),
    gauge_strength: float = 0.0,
    gauge_direction: float = -1.0,
    initial_weights: np.ndarray | None = None,
) -> BatchResult:
    rng = np.random.default_rng(seed)
    if initial_weights is None:
        weights = rng.uniform(
            -init_scale, init_scale, size=(objective.variables, batch_size)
        )
    else:
        weights = _batch(initial_weights, objective.variables).copy()
        if weights.shape[1] != batch_size:
            raise ValueError("initial_weights has the wrong batch size")

    if optimizer not in {"adam", "momentum"}:
        raise ValueError("optimizer must be adam or momentum")
    grouped_constraints: dict[int, np.ndarray] = {}
    for constraint in gauge_constraints:
        grouped_constraints.setdefault(len(constraint), []).append(tuple(constraint))
    grouped_constraints = {
        order: np.asarray(values, dtype=np.int64)
        for order, values in grouped_constraints.items()
    }

    first = np.zeros_like(weights)
    second = np.zeros_like(weights)
    velocity = np.zeros_like(weights)
    best_spins = np.where(weights >= 0.0, 1.0, -1.0)
    best_energies = objective.energy(best_spins)
    history = []
    start = time.perf_counter()
    interval = max(1, steps // 20)

    for step in range(1, steps + 1):
        schedule = step / steps
        tanh_weights = np.tanh(weights)
        theta = 0.5 * np.pi * tanh_weights
        z = np.sin(theta)
        transverse = np.cos(theta)
        derivative = 0.5 * np.pi * (1.0 - tanh_weights**2)
        gradient = (
            schedule * gamma * objective.gradient(z) * transverse
            + (1.0 - schedule) * z
        ) * derivative

        if optimizer == "adam":
            first = 0.9 * first + 0.1 * gradient
            second = 0.999 * second + 0.001 * gradient**2
            weights -= learning_rate * (first / (1.0 - 0.9**step)) / (
                np.sqrt(second / (1.0 - 0.999**step)) + 1e-8
            )
        else:
            velocity = momentum * velocity - learning_rate * gradient
            weights += velocity

        if gauge_strength > 0.0:
            correction = np.zeros_like(weights)
            for order, indices in grouped_constraints.items():
                selected = transverse[indices]
                gauge_values = np.prod(selected, axis=1)
                residuals = gauge_values - 1.0
                for position in range(order):
                    keep = [index for index in range(order) if index != position]
                    products = (
                        np.prod(selected[:, keep, :], axis=1)
                        if keep
                        else np.ones_like(gauge_values)
                    )
                    variables = indices[:, position]
                    local = products * (-z[variables]) * derivative[variables]
                    np.add.at(correction, variables, residuals * local)
            weights += gauge_direction * gauge_strength * correction

        spins = np.where(weights >= 0.0, 1.0, -1.0)
        energies = objective.energy(spins)
        improved = energies < best_energies
        best_energies[improved] = energies[improved]
        best_spins[:, improved] = spins[:, improved]
        if step == 1 or step % interval == 0 or step == steps:
            history.append(
                {"step": float(step), "best_energy": float(np.min(best_energies))}
            )

    return BatchResult(
        best_spins=best_spins,
        best_energies=best_energies,
        runtime_seconds=time.perf_counter() - start,
        history=tuple(history),
    )


def run_sa(
    problem: SparseProblem,
    variables: int,
    *,
    batch_size: int,
    steps: int,
    temperature_start: float,
    temperature_end: float,
    seed: int,
) -> BatchResult:
    rng = np.random.default_rng(seed)
    spins = rng.choice(np.array([-1.0, 1.0]), size=(variables, batch_size))
    terms = [term for group in problem.values() for term in group]
    incident = [[] for _ in range(variables)]
    for term_id, (indices, _) in enumerate(terms):
        for variable in indices:
            incident[variable].append(term_id)
    incident = [np.asarray(values, dtype=np.int64) for values in incident]
    term_values = np.asarray(
        [coefficient * np.prod(spins[list(indices)], axis=0) for indices, coefficient in terms]
    )
    energies = np.sum(term_values, axis=0)
    best_energies = energies.copy()
    best_spins = spins.copy()
    history = []
    start = time.perf_counter()
    interval = max(1, steps // 20)

    for step in range(1, steps + 1):
        fraction = (step - 1) / max(1, steps - 1)
        temperature = temperature_start * (
            temperature_end / temperature_start
        ) ** fraction
        for variable in rng.permutation(variables):
            term_ids = incident[variable]
            delta = (
                -2.0 * np.sum(term_values[term_ids], axis=0)
                if term_ids.size
                else np.zeros(batch_size)
            )
            accept = (delta <= 0.0) | (
                rng.random(batch_size) < np.exp(-delta / max(temperature, 1e-12))
            )
            samples = np.flatnonzero(accept)
            if samples.size:
                spins[variable, samples] *= -1.0
                energies[samples] += delta[samples]
                if term_ids.size:
                    term_values[np.ix_(term_ids, samples)] *= -1.0
                improved = accept & (energies < best_energies)
                best_energies[improved] = energies[improved]
                best_spins[:, improved] = spins[:, improved]
        if step == 1 or step % interval == 0 or step == steps:
            history.append(
                {"step": float(step), "best_energy": float(np.min(best_energies))}
            )

    return BatchResult(
        best_spins=best_spins,
        best_energies=best_energies,
        runtime_seconds=time.perf_counter() - start,
        history=tuple(history),
    )


def tts99(runtime_seconds: float, sample_success: float, batch_size: int) -> float | None:
    if sample_success <= 0.0:
        return None
    batch_success = 1.0 - (1.0 - sample_success) ** batch_size
    if batch_success >= 1.0 - 1e-15:
        return runtime_seconds
    return runtime_seconds * math.log(0.01) / math.log(1.0 - batch_success)
