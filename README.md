# SymLQA

This repository contains the topology mapping, face-flux transformation, solver, and benchmark code used for SymLQA.

## Requirements

- Python 3.10 or later
- NumPy

Install the dependency with:

```text
python -m pip install -r requirements.txt
```

## Core Example

```python
import numpy as np

from symlqa import solve
from topology_mapping import extract_planar_mapping, grid_embedding

coordinates, edges = grid_embedding(3, 3)
mapping = extract_planar_mapping(coordinates, edges)
fields = np.ones(mapping.num_faces)
couplings = {(p, q): 0.2 for p, q, _ in mapping.dual_edges}

result = solve(mapping, fields, couplings, seed=0)
print(result.energy)
```

## Benchmark

The benchmark includes SymLQA, native LQA, gauged LQA, primal simulated annealing, and dual simulated annealing. Solver parameters and random seeds are fixed in `benchmark_config.json`.

Run a short check with:

```text
python benchmark.py --mode quick
```

Run the full scaling protocol with:

```text
python benchmark.py --mode paper
```

Run the four coupling regimes with:

```text
python benchmark.py --mode regimes
```

The command writes `benchmark_raw.json`, `benchmark_summary.json`, and `benchmark_summary.csv` to the output directory. The summary contains success probability with a Wilson 95% interval, energy gap, batch runtime, per-step runtime, and batch TTS99. A missing TTS99 value indicates that no successful sample was observed.

The `data` directory contains the aggregate results used in the reported scaling, coupling-regime, and topology studies.

## Files

- `topology_mapping.py`: bounded-face extraction and dual adjacency.
- `face_flux_mapping.py`: face-flux model and GF(2) reconstruction.
- `lqa_solver.py`: SymLQA solver.
- `symlqa.py`: end-to-end interface.
- `benchmark_instances.py`: certified frustrated-loop instances.
- `baseline_solvers.py`: comparison solvers and TTS99.
- `benchmark.py`: unified benchmark entry point.
