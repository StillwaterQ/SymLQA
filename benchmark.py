from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import statistics
from typing import Any, Mapping

import numpy as np

from baseline_solvers import (
    IsingObjective,
    SparseObjective,
    run_lqa,
    run_sa,
    tts99,
)
from benchmark_instances import build_certified_instance


METHODS = ("SymLQA", "Native LQA", "Gauged LQA", "Primal SA", "Dual SA")


def _load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def _run_method(
    method: str,
    instance,
    settings: Mapping[str, Any],
    *,
    batch_size: int,
    steps: int,
    seed: int,
    primal_initial: np.ndarray,
):
    values = settings[method]
    if method == "SymLQA":
        objective = IsingObjective(
            instance.dual_problem, instance.mapping.num_faces
        )
        return run_lqa(
            objective,
            batch_size=batch_size,
            steps=steps,
            gamma=float(values["gamma"]),
            learning_rate=float(values["learning_rate"]),
            init_scale=float(values["init_scale"]),
            seed=seed,
        )
    if method in {"Native LQA", "Gauged LQA"}:
        objective = SparseObjective(
            instance.primal_problem, instance.mapping.num_edges
        )
        return run_lqa(
            objective,
            batch_size=batch_size,
            steps=steps,
            gamma=float(values["gamma"]),
            learning_rate=float(values["learning_rate"]),
            init_scale=float(values["init_scale"]),
            optimizer=str(values["optimizer"]),
            momentum=float(values["momentum"]),
            gauge_constraints=(
                instance.gauge_constraints if method == "Gauged LQA" else ()
            ),
            gauge_strength=float(values.get("gauge_strength", 0.0)),
            gauge_direction=float(values.get("gauge_direction", -1.0)),
            initial_weights=primal_initial,
            seed=seed,
        )
    if method == "Primal SA":
        problem = instance.primal_problem
        variables = instance.mapping.num_edges
    else:
        problem = instance.dual_problem
        variables = instance.mapping.num_faces
    return run_sa(
        problem,
        variables,
        batch_size=batch_size,
        steps=steps,
        temperature_start=float(values["temperature_start"]),
        temperature_end=float(values["temperature_end"]),
        seed=seed,
    )


def _wilson(successes: int, samples: int) -> tuple[float, float]:
    probability = successes / samples
    z = 1.959963984540054
    denominator = 1.0 + z * z / samples
    center = (probability + z * z / (2.0 * samples)) / denominator
    margin = z * math.sqrt(
        probability * (1.0 - probability) / samples
        + z * z / (4.0 * samples * samples)
    ) / denominator
    return max(0.0, center - margin), min(1.0, center + margin)


def _summarize(records: list[dict[str, Any]], batch_size: int, steps: int) -> dict[str, Any]:
    successes = sum(record["successes"] for record in records)
    samples = len(records) * batch_size
    probability = successes / samples
    lower, upper = _wilson(successes, samples)
    runtime = statistics.fmean(record["runtime_seconds"] for record in records)
    gaps = [gap for record in records for gap in record["gaps"]]
    row = {
        "size": records[0]["size"],
        "topology": records[0]["topology"],
        "method": records[0]["method"],
        "instances": len(records),
        "samples_per_instance": batch_size,
        "steps": steps,
        "success_probability": probability,
        "success_ci95_low": lower,
        "success_ci95_high": upper,
        "mean_energy_gap": statistics.fmean(gaps),
        "best_energy_gap": min(gaps),
        "mean_batch_runtime_seconds": runtime,
        "mean_step_runtime_seconds": runtime / steps,
        "batch_tts99_seconds": tts99(runtime, probability, batch_size),
    }
    if "regime" in records[0]:
        row.update(
            {
                "regime": records[0]["regime"],
                "loop_density": records[0]["loop_density"],
                "weak_ratio": records[0]["weak_ratio"],
                "field_strength": records[0]["field_strength"],
            }
        )
    return row


def run_benchmark(config: Mapping[str, Any], mode: str) -> tuple[list[dict], list[dict]]:
    protocol = config["protocols"][mode]
    batch_size = int(protocol["batch_size"])
    steps = int(protocol["steps"])
    scenarios = []
    if mode == "regimes":
        for regime in protocol["regimes"]:
            scenarios.append(
                (
                    int(protocol["size"]),
                    "regular",
                    int(protocol["instances"]),
                    regime,
                )
            )
    else:
        for topology in ("regular", "irregular"):
            for size_text, count in protocol[topology].items():
                scenarios.append((int(size_text), topology, int(count), None))

    raw = []
    summary = []
    for scenario_id, (size, topology, count, regime) in enumerate(scenarios):
        records = {method: [] for method in METHODS}
        loop_density = float(
            regime["loop_density"] if regime else protocol["loop_density"]
        )
        weak_ratio = float(regime["weak_ratio"] if regime else protocol["weak_ratio"])
        field_strength = float(
            regime["field_strength"] if regime else protocol["field_strength"]
        )
        for instance_id in range(count):
            if mode == "regimes":
                seed = 210000 + 10000 * scenario_id + instance_id
                initial_seed = 220000 + seed
                lqa_seed = 230000 + seed
                sa_seed = 240000 + seed
            else:
                seed = 70000 + 10000 * scenario_id + instance_id
                initial_seed = 80000 + seed
                lqa_seed = 90000 + seed
                sa_seed = 100000 + seed
            instance = build_certified_instance(
                size,
                seed,
                irregular=topology == "irregular",
                loop_density=loop_density,
                weak_ratio=weak_ratio,
                field_strength=field_strength,
            )
            rng = np.random.default_rng(initial_seed)
            init_scale = float(config["solvers"]["Native LQA"]["init_scale"])
            primal_initial = rng.uniform(
                -init_scale,
                init_scale,
                size=(instance.mapping.num_edges, batch_size),
            )
            for method_id, method in enumerate(METHODS):
                method_seed = (
                    lqa_seed if method in {"SymLQA", "Native LQA", "Gauged LQA"}
                    else sa_seed
                ) + 100 * method_id
                result = _run_method(
                    method,
                    instance,
                    config["solvers"],
                    batch_size=batch_size,
                    steps=steps,
                    seed=method_seed,
                    primal_initial=primal_initial,
                )
                gaps = result.best_energies - instance.ground_energy
                record = {
                    "size": size,
                    "topology": topology,
                    "instance": instance_id,
                    "seed": seed,
                    "method": method,
                    "faces": instance.mapping.num_faces,
                    "edges": instance.mapping.num_edges,
                    "ground_energy": instance.ground_energy,
                    "energies": result.best_energies.tolist(),
                    "gaps": gaps.tolist(),
                    "successes": int(np.sum(gaps <= 1e-8)),
                    "runtime_seconds": result.runtime_seconds,
                    "history": list(result.history),
                }
                if regime:
                    record.update(
                        {
                            "regime": regime["name"],
                            "loop_density": loop_density,
                            "weak_ratio": weak_ratio,
                            "field_strength": field_strength,
                        }
                    )
                records[method].append(record)
                raw.append(record)
        summary.extend(
            _summarize(records[method], batch_size, steps) for method in METHODS
        )
    return raw, summary


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode", choices=("quick", "paper", "regimes"), default="quick"
    )
    parser.add_argument(
        "--config", type=Path, default=Path(__file__).with_name("benchmark_config.json")
    )
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()

    config = _load_config(args.config)
    raw, summary = run_benchmark(config, args.mode)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "benchmark_raw.json").open("w", encoding="utf-8") as stream:
        json.dump(raw, stream, indent=2)
    with (args.output / "benchmark_summary.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2)
    _write_csv(args.output / "benchmark_summary.csv", summary)
    for row in summary:
        tts = row["batch_tts99_seconds"]
        tts_text = "undefined" if tts is None else f"{tts:.6f}"
        label = row.get("regime", row["topology"])
        print(
            f"{label} {row['size']} {row['method']}: "
            f"p={row['success_probability']:.3f}, TTS99={tts_text} s"
        )


if __name__ == "__main__":
    main()
