"""LiPS-25 periodic-structure ingestion and provenance audits."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

import numpy as np


LIPS25_REPOSITORY = "https://github.com/nfragapane/lips-25"
LIPS25_DOI = "https://doi.org/10.1021/acs.jctc.5c02006"
SUPPORTED_ELEMENTS = {"Li": 3, "P": 15, "S": 16}
_METADATA_PATTERN = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)=(\".*?\"|\[.*?\]|\S+)")


@dataclass(frozen=True)
class PeriodicStructure:
    """One periodic LiPS-25 structure with energy and force labels."""

    symbols: tuple[str, ...]
    positions: np.ndarray
    forces: np.ndarray
    lattice: np.ndarray
    energy: float
    energy_per_atom: float
    label: str
    pbc: tuple[bool, bool, bool]
    force_field: str

    @property
    def atom_count(self) -> int:
        return len(self.symbols)

    @property
    def composition(self) -> str:
        counts = Counter(self.symbols)
        return "".join(
            f"{symbol}{counts[symbol] if counts[symbol] != 1 else ''}"
            for symbol in ("Li", "P", "S")
            if counts[symbol]
        )


def _metadata(comment: str) -> dict[str, str]:
    values = {}
    for match in _METADATA_PATTERN.finditer(comment):
        value = match.group(2)
        if len(value) >= 2 and value[0] == '"' and value[-1] == '"':
            value = value[1:-1]
        values[match.group(1)] = value
    return values


def _property_layout(specification: str) -> dict[str, slice]:
    parts = specification.split(":")
    if len(parts) % 3:
        raise ValueError(f"Invalid extended-XYZ Properties declaration: {specification}")
    layout: dict[str, slice] = {}
    offset = 0
    for start in range(0, len(parts), 3):
        name = parts[start]
        count = int(parts[start + 2])
        layout[name] = slice(offset, offset + count)
        offset += count
    return layout


def _number(values: dict[str, str], *keys: str) -> float:
    for key in keys:
        if key in values:
            return float(values[key])
    raise ValueError(f"Missing required metadata field: {' or '.join(keys)}")


def iter_extxyz(path: str | Path, limit: int | None = None) -> Iterator[PeriodicStructure]:
    """Stream periodic structures from the LiPS-25 extended-XYZ format."""
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        index = 0
        while limit is None or index < limit:
            count_line = handle.readline()
            if not count_line:
                return
            if not count_line.strip():
                continue
            atom_count = int(count_line)
            comment = handle.readline()
            if not comment:
                raise ValueError(f"Truncated record {index} in {path}")
            values = _metadata(comment)
            if "Lattice" not in values or "Properties" not in values:
                raise ValueError(f"Record {index} is missing Lattice or Properties in {path}")
            lattice_values = np.fromstring(values["Lattice"], sep=" ", dtype=np.float64)
            if lattice_values.size != 9:
                raise ValueError(f"Record {index} has an invalid lattice in {path}")
            layout = _property_layout(values["Properties"])
            force_field = "forces" if "forces" in layout else "dft_forces"
            if "species" not in layout or "pos" not in layout or force_field not in layout:
                raise ValueError(f"Record {index} lacks species, positions, or forces in {path}")

            symbols: list[str] = []
            positions: list[list[float]] = []
            forces: list[list[float]] = []
            for _ in range(atom_count):
                fields = handle.readline().split()
                if not fields:
                    raise ValueError(f"Truncated atom table in record {index} of {path}")
                symbol = fields[layout["species"].start]
                if symbol not in SUPPORTED_ELEMENTS:
                    raise ValueError(f"Unsupported element {symbol!r} in {path}")
                symbols.append(symbol)
                positions.append([float(value) for value in fields[layout["pos"]]])
                forces.append([float(value) for value in fields[layout[force_field]]])

            pbc_text = values.get("pbc", "T T T").upper().split()
            if len(pbc_text) != 3:
                raise ValueError(f"Record {index} has invalid pbc metadata in {path}")
            energy = _number(values, "energy", "dft_energy")
            energy_per_atom = _number(values, "energy_per_at", "dft_energy_per_at")
            yield PeriodicStructure(
                symbols=tuple(symbols),
                positions=np.asarray(positions, dtype=np.float32),
                forces=np.asarray(forces, dtype=np.float32),
                lattice=lattice_values.reshape(3, 3),
                energy=energy,
                energy_per_atom=energy_per_atom,
                label=values.get("label", f"record-{index}"),
                pbc=tuple(value in {"T", "TRUE", "1"} for value in pbc_text),
                force_field=force_field,
            )
            index += 1


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while block := handle.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def structure_fingerprint(structure: PeriodicStructure) -> str:
    """Hash exact stored geometry after stable decimal normalization."""
    digest = hashlib.sha256()
    digest.update("|".join(structure.symbols).encode("ascii"))
    digest.update(np.round(structure.lattice, 6).tobytes())
    digest.update(np.round(structure.positions, 6).tobytes())
    return digest.hexdigest()


def labeled_structure_fingerprint(structure: PeriodicStructure) -> str:
    """Hash geometry together with the stored energy and atomic-force labels."""
    digest = hashlib.sha256(structure_fingerprint(structure).encode("ascii"))
    digest.update(np.asarray([structure.energy, structure.energy_per_atom]).tobytes())
    digest.update(np.round(structure.forces, 6).tobytes())
    return digest.hexdigest()


def audit_file(path: str | Path) -> tuple[dict, dict[str, set[str]]]:
    atom_counts = []
    energies = []
    force_magnitudes = []
    cell_volumes = []
    compositions: Counter[str] = Counter()
    force_fields: Counter[str] = Counter()
    geometry_fingerprints: set[str] = set()
    labeled_fingerprints: set[str] = set()
    duplicate_geometries = 0
    duplicate_labeled_records = 0
    energy_consistency_failures = 0
    for structure in iter_extxyz(path):
        atom_counts.append(structure.atom_count)
        energies.append(structure.energy_per_atom)
        force_magnitudes.extend(np.linalg.vector_norm(structure.forces, axis=1).tolist())
        cell_volumes.append(
            abs(
                float(
                    np.dot(
                        structure.lattice[0],
                        np.cross(structure.lattice[1], structure.lattice[2]),
                    )
                )
            )
        )
        compositions[structure.composition] += 1
        force_fields[structure.force_field] += 1
        geometry_fingerprint = structure_fingerprint(structure)
        labeled_fingerprint = labeled_structure_fingerprint(structure)
        duplicate_geometries += int(geometry_fingerprint in geometry_fingerprints)
        duplicate_labeled_records += int(labeled_fingerprint in labeled_fingerprints)
        geometry_fingerprints.add(geometry_fingerprint)
        labeled_fingerprints.add(labeled_fingerprint)
        energy_consistency_failures += int(
            not np.isclose(
                structure.energy / structure.atom_count,
                structure.energy_per_atom,
                atol=1e-6,
                rtol=1e-6,
            )
        )
    if not atom_counts:
        raise ValueError(f"No structures found in {path}")

    atoms = np.asarray(atom_counts)
    energy = np.asarray(energies)
    force = np.asarray(force_magnitudes)
    volume = np.asarray(cell_volumes)
    summary = {
        "file": str(Path(path)),
        "sha256": file_sha256(path),
        "structures": int(len(atoms)),
        "atoms": {
            "minimum": int(atoms.min()),
            "median": float(np.median(atoms)),
            "maximum": int(atoms.max()),
            "total": int(atoms.sum()),
        },
        "energy_per_atom_ev": {
            "minimum": float(energy.min()),
            "mean": float(energy.mean()),
            "maximum": float(energy.max()),
        },
        "force_magnitude_ev_per_angstrom": {
            "median": float(np.median(force)),
            "p95": float(np.quantile(force, 0.95)),
            "maximum": float(force.max()),
        },
        "cell_volume_angstrom3": {
            "minimum": float(volume.min()),
            "median": float(np.median(volume)),
            "maximum": float(volume.max()),
        },
        "unique_compositions": len(compositions),
        "most_common_compositions": dict(compositions.most_common(20)),
        "force_field_counts": dict(force_fields),
        "duplicate_geometries_within_file": duplicate_geometries,
        "duplicate_labeled_records_within_file": duplicate_labeled_records,
        "energy_per_atom_consistency_failures": energy_consistency_failures,
    }
    return summary, {
        "geometry": geometry_fingerprints,
        "labeled": labeled_fingerprints,
    }


def build_audit(dataset_dir: Path, benchmark_dir: Path | None = None) -> dict:
    splits = {}
    split_fingerprints = {}
    for split in ("train", "val", "test"):
        summary, fingerprints = audit_file(dataset_dir / f"{split}.extxyz")
        splits[split] = summary
        split_fingerprints[split] = fingerprints
    leakage = {
        "geometry_overlap": {
            "train_val": len(
                split_fingerprints["train"]["geometry"]
                & split_fingerprints["val"]["geometry"]
            ),
            "train_test": len(
                split_fingerprints["train"]["geometry"]
                & split_fingerprints["test"]["geometry"]
            ),
            "val_test": len(
                split_fingerprints["val"]["geometry"]
                & split_fingerprints["test"]["geometry"]
            ),
        },
        "identical_labeled_record_overlap": {
            "train_val": len(
                split_fingerprints["train"]["labeled"]
                & split_fingerprints["val"]["labeled"]
            ),
            "train_test": len(
                split_fingerprints["train"]["labeled"]
                & split_fingerprints["test"]["labeled"]
            ),
            "val_test": len(
                split_fingerprints["val"]["labeled"]
                & split_fingerprints["test"]["labeled"]
            ),
        },
    }
    benchmark = None
    if benchmark_dir is not None:
        benchmark = {
            "task_1_crystals": audit_file(benchmark_dir / "crystals_relaxed.extxyz")[0],
            "task_2_melt_quench": audit_file(benchmark_dir / "mq_errors.extxyz")[0],
        }
    return {
        "name": "LiPS-25",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "source_repository": LIPS25_REPOSITORY,
        "paper_doi": LIPS25_DOI,
        "scope": "Periodic Li-P-S solid-electrolyte structures with energy and atomic-force labels",
        "elements": SUPPORTED_ELEMENTS,
        "published_splits": splits,
        "split_integrity": leakage,
        "published_benchmarks": benchmark,
        "claim_boundary": "This audit verifies stored data and split integrity; it does not establish model accuracy or experimental validity.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit the official LiPS-25 data files.")
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/lips-25"))
    parser.add_argument(
        "--benchmark-dir", type=Path, default=Path("data/lips-25-benchmarks")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("reports/lips25-data-audit.json")
    )
    args = parser.parse_args()
    report = build_audit(args.dataset_dir, args.benchmark_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
