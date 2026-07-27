from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class LQAResult:
    best_spins: np.ndarray
    best_energies: np.ndarray
    history: tuple[float, ...]


class LQASolver:
    def __init__(
        self,
        fields: Sequence[float],
        couplings: Sequence[tuple[int, int, float]],
        *,
        batch_size: int = 16,
        iterations: int = 500,
        gamma: float = 0.03,
        learning_rate: float = 0.3,
        init_scale: float = 0.1,
        beta1: float = 0.9,
        beta2: float = 0.999,
        epsilon: float = 1e-8,
        seed: int = 0,
    ):
        self.fields = np.asarray(fields, dtype=float).reshape(-1)
        self.couplings = tuple(
            (int(p), int(q), float(value)) for p, q, value in couplings
        )
        self.batch_size = int(batch_size)
        self.iterations = int(iterations)
        self.gamma = float(gamma)
        self.learning_rate = float(learning_rate)
        self.init_scale = float(init_scale)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.epsilon = float(epsilon)
        self.seed = int(seed)
        if self.fields.size == 0:
            raise ValueError("the model has no variables")
        if self.batch_size < 1 or self.iterations < 1:
            raise ValueError("batch_size and iterations must be positive")

        self.p = np.asarray([p for p, _, _ in self.couplings], dtype=np.int64)
        self.q = np.asarray([q for _, q, _ in self.couplings], dtype=np.int64)
        self.k = np.asarray([value for _, _, value in self.couplings], dtype=float)

    def energy(self, spins: np.ndarray) -> np.ndarray:
        spins = np.asarray(spins, dtype=float)
        if spins.ndim == 1:
            spins = spins[:, None]
        if spins.shape[0] != self.fields.size:
            raise ValueError("spins has the wrong shape")
        energy = -(self.fields @ spins)
        if self.k.size:
            energy -= np.sum(
                self.k[:, None] * spins[self.p] * spins[self.q], axis=0
            )
        return np.asarray(energy, dtype=float)

    def gradient(self, values: np.ndarray) -> np.ndarray:
        gradient = -np.broadcast_to(self.fields[:, None], values.shape).copy()
        if self.k.size:
            np.add.at(gradient, self.p, -self.k[:, None] * values[self.q])
            np.add.at(gradient, self.q, -self.k[:, None] * values[self.p])
        return gradient

    def solve(self) -> LQAResult:
        rng = np.random.default_rng(self.seed)
        weights = rng.uniform(
            -self.init_scale,
            self.init_scale,
            size=(self.fields.size, self.batch_size),
        )
        first_moment = np.zeros_like(weights)
        second_moment = np.zeros_like(weights)
        best_spins = np.where(weights >= 0.0, 1.0, -1.0)
        best_energies = self.energy(best_spins)
        history = []

        for iteration in range(1, self.iterations + 1):
            schedule = iteration / self.iterations
            tanh_weights = np.tanh(weights)
            theta = 0.5 * np.pi * tanh_weights
            longitudinal = np.sin(theta)
            transverse = np.cos(theta)
            dtheta = 0.5 * np.pi * (1.0 - tanh_weights * tanh_weights)
            target_gradient = self.gradient(longitudinal)
            gradient = (
                schedule * self.gamma * target_gradient * transverse
                + (1.0 - schedule) * longitudinal
            ) * dtheta

            first_moment = self.beta1 * first_moment + (1.0 - self.beta1) * gradient
            second_moment = self.beta2 * second_moment + (1.0 - self.beta2) * gradient**2
            corrected_first = first_moment / (1.0 - self.beta1**iteration)
            corrected_second = second_moment / (1.0 - self.beta2**iteration)
            weights -= self.learning_rate * corrected_first / (
                np.sqrt(corrected_second) + self.epsilon
            )

            spins = np.where(weights >= 0.0, 1.0, -1.0)
            energies = self.energy(spins)
            improved = energies < best_energies
            best_energies[improved] = energies[improved]
            best_spins[:, improved] = spins[:, improved]

            if iteration == 1 or iteration % 10 == 0 or iteration == self.iterations:
                history.append(float(np.min(best_energies)))

        return LQAResult(best_spins, best_energies, tuple(history))
