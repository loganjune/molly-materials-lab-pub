"""Reproduce LiPS-25 energy, force, and fine-tuning benchmark slices."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .data import LIPS25_DOI, LIPS25_REPOSITORY, file_sha256
from .fetch import UPSTREAM_COMMIT


CRYSTAL_LABELS = (
    "P2S5",
    "Li2P2S6",
    "Li4P2S7",
    "Li7P3S11",
    "alpha-Li3PS4",
    "beta-Li3PS4",
    "gamma-Li3PS4",
    "high-T Li7PS6",
    "low-T Li7PS6",
    "Li2S",
)
X_VALUES = np.asarray([0.0, 0.5, 0.67, 0.7, 0.75, 0.75, 0.75, 0.875, 0.875, 1.0])


def _formation_energies(total_energies: np.ndarray, atom_counts: np.ndarray) -> np.ndarray:
    formula_energies = total_energies / (atom_counts / (7.0 - 4.0 * X_VALUES))
    li2s_energy = formula_energies[9]
    p2s5_energy = formula_energies[0]
    return (
        formula_energies - X_VALUES * li2s_energy - (1.0 - X_VALUES) * p2s5_energy
    ) / (7.0 - 4.0 * X_VALUES)


def _calculator(model):
    from graph_pes.utils.calculator import GraphPESCalculator

    return GraphPESCalculator(model, skin=0)


def evaluate_task_1(model, path: Path) -> dict:
    """Evaluate formation energies on the paper's shared DFT-relaxed crystals."""
    from ase.io import read

    crystals = read(path, index=":", format="extxyz")
    if len(crystals) != len(X_VALUES):
        raise ValueError(f"Expected 10 Task 1 crystals, found {len(crystals)}")
    reference_total = np.asarray([crystal.info["dft_energy"] for crystal in crystals])
    atom_counts = np.asarray([len(crystal) for crystal in crystals])
    calculator = _calculator(model)
    predicted_total = []
    for crystal in crystals:
        crystal.calc = calculator
        predicted_total.append(crystal.get_potential_energy())
    reference_formation = _formation_energies(reference_total, atom_counts)
    predicted_formation = _formation_energies(np.asarray(predicted_total), atom_counts)
    residual = predicted_formation - reference_formation
    return {
        "protocol": "Published Task 1 alternative using the same DFT-relaxed structures, without model-driven relaxation",
        "structures": len(crystals),
        "formation_energy_rmse_ev_per_atom": float(np.sqrt(np.mean(np.square(residual)))),
        "formation_energy_mae_ev_per_atom": float(np.mean(np.abs(residual))),
        "phases": [
            {
                "name": name,
                "x_li2s": float(x),
                "reference_ev_per_atom": float(reference),
                "prediction_ev_per_atom": float(prediction),
                "absolute_error_ev_per_atom": float(abs(prediction - reference)),
            }
            for name, x, reference, prediction in zip(
                CRYSTAL_LABELS, X_VALUES, reference_formation, predicted_formation
            )
        ],
    }


def _melt_quench_index(label: str) -> int:
    match = re.search(r"mq_(\d+)", label)
    if match is None:
        raise ValueError(f"Unexpected melt-quench label: {label}")
    return int(match.group(1))


def evaluate_task_2(model, path: Path, model_name: str) -> dict:
    """Evaluate energies and forces along the published melt-quench trajectory."""
    from ase.io import read

    structures = read(path, index=":", format="extxyz")
    structures.sort(key=lambda structure: _melt_quench_index(structure.info["label"]))
    calculator = _calculator(model)
    frame_results = []
    all_force_residuals = []
    started = time.perf_counter()
    for frame_index, structure in enumerate(structures):
        structure.calc = calculator
        predicted_energy = structure.get_potential_energy() / len(structure)
        predicted_forces = structure.get_forces()
        reference_energy = float(structure.info["dft_energy_per_at"])
        reference_forces = structure.arrays["dft_forces"]
        force_residual = predicted_forces - reference_forces
        all_force_residuals.append(force_residual.reshape(-1))
        force_rmse = float(np.sqrt(np.mean(np.square(force_residual))) * 1000.0)
        frame_results.append(
            {
                "label": structure.info["label"],
                "source_trajectory_step": _melt_quench_index(structure.info["label"]),
                # The published Task 2 notebook maps the 35 sorted snapshots to
                # np.arange(0, 175, 5), independently of the source step label.
                "simulation_time_ps": 5 * frame_index,
                "reference_energy_ev_per_atom": reference_energy,
                "prediction_energy_ev_per_atom": float(predicted_energy),
                "energy_absolute_error_mev_per_atom": float(
                    abs(predicted_energy - reference_energy) * 1000.0
                ),
                "force_rmse_mev_per_angstrom": force_rmse,
                "maximum_predicted_force_ev_per_angstrom": float(
                    np.linalg.vector_norm(predicted_forces, axis=1).max()
                ),
                "net_predicted_force_ev_per_angstrom": float(
                    np.linalg.vector_norm(predicted_forces.sum(axis=0))
                ),
                "finite": bool(
                    np.isfinite(predicted_energy) and np.isfinite(predicted_forces).all()
                ),
            }
        )
        if frame_index == 0 or (frame_index + 1) % 5 == 0:
            print(f"{model_name}: Task 2 frame {frame_index + 1}/{len(structures)}", flush=True)

    energy_errors = np.asarray(
        [frame["energy_absolute_error_mev_per_atom"] for frame in frame_results]
    )
    force_residuals = np.concatenate(all_force_residuals)
    force_frame_errors = np.asarray(
        [frame["force_rmse_mev_per_angstrom"] for frame in frame_results]
    )
    windows = {}
    for start, stop in ((0, 25), (25, 75), (75, 100), (100, 150), (150, 175)):
        selected = [
            frame
            for frame in frame_results
            if start <= frame["simulation_time_ps"] < stop
        ]
        windows[f"{start}-{stop}_ps"] = {
            "frames": len(selected),
            "energy_mae_mev_per_atom": float(
                np.mean([frame["energy_absolute_error_mev_per_atom"] for frame in selected])
            ),
            "force_rmse_mev_per_angstrom": float(
                np.sqrt(
                    np.mean(
                        np.square(
                            [frame["force_rmse_mev_per_angstrom"] for frame in selected]
                        )
                    )
                )
            ),
        }
    return {
        "protocol": "Published Task 2 DFT-labeled melt-quench snapshots",
        "frames": len(frame_results),
        "atoms_per_frame": len(structures[0]),
        "energy_mae_mev_per_atom": float(energy_errors.mean()),
        "energy_p95_absolute_error_mev_per_atom": float(np.quantile(energy_errors, 0.95)),
        "force_rmse_mev_per_angstrom": float(
            np.sqrt(np.mean(np.square(force_residuals))) * 1000.0
        ),
        "force_frame_p95_rmse_mev_per_angstrom": float(
            np.quantile(force_frame_errors, 0.95)
        ),
        "finite_frames": int(sum(frame["finite"] for frame in frame_results)),
        "elapsed_seconds": time.perf_counter() - started,
        "trajectory_windows": windows,
        "per_frame": frame_results,
    }


def evaluate_fine_tuning_validation(model, path: Path, model_name: str) -> dict:
    """Score one checkpoint on the official fine-tuning validation split."""
    from ase.io import read

    structures = read(path, index=":", format="extxyz")
    calculator = _calculator(model)
    energy_residuals = []
    force_residuals = []
    atom_count = 0
    for frame_index, structure in enumerate(structures):
        reference_energy = float(structure.info["energy_per_at"])
        reference_forces = structure.get_forces().copy()
        candidate = structure.copy()
        candidate.calc = calculator
        predicted_energy = candidate.get_potential_energy() / len(candidate)
        predicted_forces = candidate.get_forces()
        energy_residuals.append(predicted_energy - reference_energy)
        force_residuals.append((predicted_forces - reference_forces).reshape(-1))
        atom_count += len(candidate)
        if (frame_index + 1) % 10 == 0:
            print(
                f"{model_name}: validation frame {frame_index + 1}/{len(structures)}",
                flush=True,
            )

    energy_residual = np.asarray(energy_residuals)
    force_residual = np.concatenate(force_residuals)
    return {
        "protocol": "Official Li7P3S11 fine-tuning validation split; held-out melt-quench frames are not used",
        "frames": len(structures),
        "atoms": atom_count,
        "energy_mae_mev_per_atom": float(
            np.mean(np.abs(energy_residual)) * 1000.0
        ),
        "force_rmse_mev_per_angstrom": float(
            np.sqrt(np.mean(np.square(force_residual))) * 1000.0
        ),
    }


def select_validation_candidate(candidates: dict[str, dict]) -> str:
    """Select by force RMSE, then energy MAE and name for deterministic ties."""
    if not candidates:
        raise ValueError("At least one validation candidate is required")
    required = ("force_rmse_mev_per_angstrom", "energy_mae_mev_per_atom")
    for name, metrics in candidates.items():
        for metric in required:
            value = float(metrics[metric])
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"Invalid {metric} for {name}: {value}")
    return min(
        candidates,
        key=lambda name: (
            candidates[name]["force_rmse_mev_per_angstrom"],
            candidates[name]["energy_mae_mev_per_atom"],
            name,
        ),
    )


def symmetry_audit(model, path: Path) -> dict:
    from ase.io import read

    structure = read(path, index=0, format="extxyz")
    calculator = _calculator(model)
    structure.calc = calculator
    energy = structure.get_potential_energy()
    forces = structure.get_forces()
    angle = 0.61
    rotation = np.asarray(
        [
            [np.cos(angle), -np.sin(angle), 0.0],
            [np.sin(angle), np.cos(angle), 0.0],
            [0.0, 0.0, -1.0],
        ]
    )
    moved = structure.copy()
    moved.positions = structure.positions @ rotation.T + np.asarray([0.4, -0.2, 0.7])
    moved.cell = np.asarray(structure.cell) @ rotation.T
    moved.calc = calculator
    moved_energy = moved.get_potential_energy()
    moved_forces = moved.get_forces()
    expected_forces = forces @ rotation.T
    return {
        "structure": structure.info.get("label", "task-1-crystal-0"),
        "energy_invariance_mev_per_atom": float(
            abs(moved_energy - energy) * 1000.0 / len(structure)
        ),
        "force_equivariance_max_abs_mev_per_angstrom": float(
            np.max(np.abs(moved_forces - expected_forces)) * 1000.0
        ),
    }


def load_zero_shot_model(model_name: str, offset_data: Path, cache: Path):
    import torch
    from ase.io import read
    from graph_pes.interfaces import mace_mp
    from graph_pes.models import load_model
    from graph_pes.utils.shift_and_scale import add_auto_offset

    if cache.exists():
        return load_model(cache)
    print(f"loading zero-shot foundation model {model_name}", flush=True)
    model = mace_mp(model_name)
    offset_structures = read(offset_data, index=":", format="extxyz")
    print(f"fitting elemental energy offsets on {len(offset_structures)} structures", flush=True)
    corrected = add_auto_offset(model, offset_structures)
    corrected.eval()
    cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save(corrected, cache)
    return corrected


def evaluate_model(name: str, model, task_1_path: Path, task_2_path: Path) -> dict:
    return {
        "name": name,
        "task_1_phase_formation": evaluate_task_1(model, task_1_path),
        "task_2_melt_quench": evaluate_task_2(model, task_2_path, name),
        "symmetry_audit": symmetry_audit(model, task_1_path),
    }


def comparison(zero_shot: dict, fine_tuned: dict) -> dict:
    metrics = {
        "task_1_formation_rmse_ev_per_atom": (
            zero_shot["task_1_phase_formation"]["formation_energy_rmse_ev_per_atom"],
            fine_tuned["task_1_phase_formation"]["formation_energy_rmse_ev_per_atom"],
        ),
        "task_2_energy_mae_mev_per_atom": (
            zero_shot["task_2_melt_quench"]["energy_mae_mev_per_atom"],
            fine_tuned["task_2_melt_quench"]["energy_mae_mev_per_atom"],
        ),
        "task_2_force_rmse_mev_per_angstrom": (
            zero_shot["task_2_melt_quench"]["force_rmse_mev_per_angstrom"],
            fine_tuned["task_2_melt_quench"]["force_rmse_mev_per_angstrom"],
        ),
    }
    return {
        key: {
            "zero_shot": before,
            "fine_tuned": after,
            "absolute_change": after - before,
            "percent_change": 100.0 * (after - before) / before,
            "fine_tuning_improved": after < before,
        }
        for key, (before, after) in metrics.items()
    }


def named_comparison(
    baseline: dict,
    candidate: dict,
    baseline_name: str,
    candidate_name: str,
) -> dict:
    """Compare two models without implying that either one is fine-tuned."""
    compared = comparison(baseline, candidate)
    return {
        metric: {
            baseline_name: values["zero_shot"],
            candidate_name: values["fine_tuned"],
            "absolute_change": values["absolute_change"],
            "percent_change": values["percent_change"],
            "candidate_improved": values["fine_tuning_improved"],
        }
        for metric, values in compared.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run reproducible LiPS-25 model benchmarks.")
    parser.add_argument(
        "--fine-tuned-model",
        type=Path,
        action="append",
        dest="fine_tuned_models",
        help="Fine-tuned checkpoint to consider. Repeat to provide multiple candidates.",
    )
    parser.add_argument(
        "--fine-tuning-validation",
        type=Path,
        default=Path(
            "data/lips-25-fine-tuning/lips-25-li7p3s11-val.extxyz"
        ),
    )
    parser.add_argument(
        "--specialist-model",
        type=Path,
        default=Path("artifacts/lips-25/mace-lips25-cutoff6-repeat1.pt"),
        help="Paper-highlighted LiPS-specific 6-angstrom MACE comparison.",
    )
    parser.add_argument(
        "--skip-specialist",
        action="store_true",
        help="Skip the separate LiPS-specific architecture comparison.",
    )
    parser.add_argument("--zero-shot-name", default="medium-omat-0")
    parser.add_argument(
        "--zero-shot-cache",
        type=Path,
        default=Path("artifacts/lips-25/mace-omat-zero-shot-offset.pt"),
    )
    parser.add_argument(
        "--offset-data",
        type=Path,
        default=Path("data/lips-25-fine-tuning/lips-25-li7p3s11.extxyz"),
    )
    parser.add_argument(
        "--task-1",
        type=Path,
        default=Path("data/lips-25-benchmarks/crystals_relaxed.extxyz"),
    )
    parser.add_argument(
        "--task-2",
        type=Path,
        default=Path("data/lips-25-benchmarks/mq_errors.extxyz"),
    )
    parser.add_argument(
        "--output", type=Path, default=Path("reports/lips25-model-benchmark.json")
    )
    args = parser.parse_args()

    from graph_pes.models import load_model

    fine_tuned_paths = args.fine_tuned_models or [
        Path(f"artifacts/lips-25/mace-omat-finetuned-{repeat}.pt")
        for repeat in range(1, 6)
    ]
    validation_candidates = {}
    for repeat, path in enumerate(fine_tuned_paths, start=1):
        candidate_name = f"repeat_{repeat}"
        candidate = load_model(path)
        candidate.eval()
        validation_candidates[candidate_name] = evaluate_fine_tuning_validation(
            candidate,
            args.fine_tuning_validation,
            f"Fine-tuned MACE-OMat {candidate_name}",
        )
    selected_name = select_validation_candidate(validation_candidates)
    selected_index = int(selected_name.removeprefix("repeat_")) - 1
    selected_path = fine_tuned_paths[selected_index]

    zero_shot = load_zero_shot_model(
        args.zero_shot_name, args.offset_data, args.zero_shot_cache
    )
    reference_fine_tuned = load_model(fine_tuned_paths[0])
    selected_fine_tuned = (
        reference_fine_tuned
        if selected_index == 0
        else load_model(selected_path)
    )
    zero_shot_results = evaluate_model(
        f"MACE-OMat {args.zero_shot_name} with fitted energy offsets",
        zero_shot,
        args.task_1,
        args.task_2,
    )
    reference_fine_tuned_results = evaluate_model(
        "Published LiPS-25 fine-tuned MACE-OMat repeat 1",
        reference_fine_tuned,
        args.task_1,
        args.task_2,
    )
    selected_fine_tuned_results = (
        reference_fine_tuned_results
        if selected_index == 0
        else evaluate_model(
            f"Published LiPS-25 fine-tuned MACE-OMat {selected_name}, selected on validation force RMSE",
            selected_fine_tuned,
            args.task_1,
            args.task_2,
        )
    )
    specialist_results = None
    if not args.skip_specialist:
        specialist = load_model(args.specialist_model)
        specialist_results = evaluate_model(
            "Published LiPS-25 from-scratch MACE, 6 angstrom cutoff, repeat 1",
            specialist,
            args.task_1,
            args.task_2,
        )
    ranked_candidates = sorted(
        validation_candidates,
        key=lambda name: validation_candidates[name][
            "force_rmse_mev_per_angstrom"
        ],
    )
    report = {
        "name": "Molly Materials Lab — LiPS-25 benchmark",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "source_repository": LIPS25_REPOSITORY,
        "source_commit": UPSTREAM_COMMIT,
        "paper_doi": LIPS25_DOI,
        "runtime": {
            "graph_pes": importlib.metadata.version("graph-pes"),
            "mace_torch": importlib.metadata.version("mace-torch"),
        },
        "artifacts": {
            "fine_tuned_models": [
                {
                    "path": str(path),
                    "sha256": file_sha256(path),
                    "upstream_path": f"models/fine-tuned/maceomat0/model_{repeat}.pt",
                }
                for repeat, path in enumerate(fine_tuned_paths, start=1)
            ],
            "selected_fine_tuned_model": {
                "candidate": selected_name,
                "path": str(selected_path),
                "sha256": file_sha256(selected_path),
            },
            "fine_tuning_validation_sha256": file_sha256(
                args.fine_tuning_validation
            ),
            "specialist_model": (
                {
                    "path": str(args.specialist_model),
                    "sha256": file_sha256(args.specialist_model),
                    "upstream_path": "models/mace-models/cutoff/model_mace_cutoff_6_1.pt",
                }
                if not args.skip_specialist
                else None
            ),
            "zero_shot_offset_cache": {
                "path": str(args.zero_shot_cache),
                "sha256": file_sha256(args.zero_shot_cache),
            },
            "task_1_data_sha256": file_sha256(args.task_1),
            "task_2_data_sha256": file_sha256(args.task_2),
            "offset_data_sha256": file_sha256(args.offset_data),
        },
        "models": {
            "zero_shot": zero_shot_results,
            "fine_tuned_repeat_1": reference_fine_tuned_results,
            "fine_tuned_selected": selected_fine_tuned_results,
            "specialist_cutoff_6": specialist_results,
        },
        "validation_selection": {
            "selection_metric": "force_rmse_mev_per_angstrom",
            "test_data_used_for_selection": False,
            "candidates": validation_candidates,
            "ranking": ranked_candidates,
            "selected": selected_name,
            "runner_up_margin_mev_per_angstrom": (
                validation_candidates[ranked_candidates[1]][
                    "force_rmse_mev_per_angstrom"
                ]
                - validation_candidates[ranked_candidates[0]][
                    "force_rmse_mev_per_angstrom"
                ]
                if len(ranked_candidates) > 1
                else None
            ),
        },
        "fine_tuning_comparison": comparison(
            zero_shot_results, selected_fine_tuned_results
        ),
        "repeat_selection_comparison": named_comparison(
            reference_fine_tuned_results,
            selected_fine_tuned_results,
            "repeat_1",
            selected_name,
        ),
        "specialist_comparison": (
            named_comparison(
                zero_shot_results,
                specialist_results,
                "zero_shot",
                "specialist_cutoff_6",
            )
            if specialist_results is not None
            else None
        ),
        "questions": {
            "meaningful_downstream_task": "Task 1 evaluates phase formation energies; Task 3 ionic conductivity is not yet run locally.",
            "disorder_and_unusual_conditions": "Task 2 evaluates 35 DFT-labeled snapshots from a 672-atom melt-quench trajectory.",
            "physical_stability": "This run checks finite outputs and rigid-transform symmetry. Published Task 4 long MD survival is not yet run locally.",
            "fine_tuning_tradeoffs": "Five official MACE-OMat fine-tuning repeats are ranked only on the published validation split. The locked winner is then compared with zero-shot, repeat 1 and a paper-highlighted LiPS-specific model.",
            "reproducibility": "Every local input and model artifact is recorded by SHA-256 with pinned runtime versions.",
        },
        "method_notes": {
            "energy_offset_identifiability": "The zero-shot energy-offset fit uses only Li7P3S11 structures, so separate Li/P/S offsets are underdetermined. Total-energy correction at that fixed composition is usable; Task 1 formation energies cancel any linear elemental offsets.",
            "selection_boundary": "The 35-frame melt-quench benchmark is never used to select among the five fine-tuned repeats. The 6-angstrom specialist is a separate paper-selected architecture check, not another fine-tuning candidate.",
            "trajectory_time_mapping": "Following the published Task 2 notebook, the 35 source-step-sorted snapshots are assigned 0, 5, ..., 170 ps.",
        },
        "claim_boundary": "Computational benchmark only; no experimental validation or local Task 3/4 molecular-dynamics claim.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"saved": str(args.output), "comparison": report["fine_tuning_comparison"]}, indent=2))


if __name__ == "__main__":
    main()
