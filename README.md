# Molly Materials Lab

[![quality](https://github.com/loganjune/molly-materials-lab-pub/actions/workflows/ci.yml/badge.svg)](https://github.com/loganjune/molly-materials-lab-pub/actions/workflows/ci.yml)

> **Public source-available portfolio showcase.** Copyright © 2026 Logan June. All rights reserved. See [LICENSE](LICENSE).

Molly Materials Lab is a reproducible evaluation of equivariant machine-learned interatomic potentials on the official [LiPS-25 benchmark](https://github.com/nfragapane/lips-25). It tests whether material-specific fine-tuning improves crystalline and disordered Li–P–S predictions—and reports when it makes another target worse.

## Result at a glance

| Lower is better | Zero-shot MACE-OMat | LiPS-25 fine-tuned | Outcome |
| --- | ---: | ---: | --- |
| Phase-formation RMSE | 15.58 meV/atom | **11.58 meV/atom** | 25.7% better |
| Melt–quench energy MAE | 68.04 meV/atom | **4.63 meV/atom** | 93.2% better |
| Melt–quench force RMSE | **114.54 meV/Å** | 123.33 meV/Å | 7.7% worse |

The force regression is intentional evidence, not a hidden failure: fine-tuning improved energies without improving every learned physical quantity.

## What this demonstrates

- Periodic Li–P–S structure ingestion with energy, force, cell and provenance checks.
- A foundation interatomic potential evaluated before and after domain fine-tuning.
- Ten-phase formation-energy evaluation and a 35-frame, 672-atom disordered melt–quench test.
- Direct energy-invariance and force-equivariance checks under rigid transformations.
- Exact input/model SHA-256 hashes, pinned package versions and executable tests.
- Honest limitations: local ionic-conductivity and long molecular-dynamics benchmarks remain future work.

## Data, weights and secrets are hidden

**No LiPS-25 dataset files, model checkpoints, API keys, credentials or local `.env` files are committed to this repository.** The large official datasets and published model weights are intentionally hidden from Git. `molly-lips-fetch` downloads the exact required files from upstream commit `78c7bfa8519b5b40976aa3c779b198be6d482308` and rejects any file whose SHA-256 does not match the reviewed manifest.

The compact JSON files in [`reports/`](reports/) contain evaluation metrics and hashes only; they do not contain training structures or model weights.

## Reproduce it

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[benchmark]'

molly-lips-fetch --include-full-dataset
molly-lips-audit
molly-lips-benchmark
python -m unittest discover -s tests -v
```

The benchmark is computationally heavier than the unit suite. The committed reports let a reviewer inspect the exact per-frame results without downloading the large artifacts.

## Evaluation boundary

The published predefined dataset splits contain overlap. This audit found 208 train/test geometry overlaps, including 185 identical labeled records. Those splits are retained for comparability, but the separately published melt–quench trajectory is treated as the stronger test.

This is a computational portfolio project, not experimental validation and not a tool for selecting real synthesis conditions.

## Repository map

```text
src/molly_materials_lab/data.py       Extended-XYZ reader and split-integrity audit
src/molly_materials_lab/fetch.py      Pinned downloads with SHA-256 verification
src/molly_materials_lab/benchmark.py  Formation, melt–quench, force and symmetry tests
reports/                              Reviewable metrics, provenance and per-frame evidence
tests/                                Fast parser, math, manifest and comparison tests
third_party/LIPS25.md                 Upstream citation and provenance
```

The scientific protocol follows Fragapane and Deringer, [“Li–P–S Electrolyte Materials as a Benchmark for Machine-Learned Interatomic Potentials”](https://doi.org/10.1021/acs.jctc.5c02006).

For the molecular dipole project and interactive product demo, see [`window-light-scientist-pub`](https://github.com/loganjune/window-light-scientist-pub).
