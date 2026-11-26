import unittest

import numpy as np

from molly_materials_lab.benchmark import (
    _formation_energies,
    comparison,
    named_comparison,
    select_validation_candidate,
)


class MaterialsBenchmarkTests(unittest.TestCase):
    def test_endmembers_have_zero_formation_energy(self):
        atoms = np.asarray([28, 18, 36, 42, 16, 16, 8, 56, 56, 12])
        totals = np.asarray([-140.0, -90.0, -180.0, -210.0, -80.0, -80.0, -40.0, -280.0, -280.0, -60.0])
        formation = _formation_energies(totals, atoms)
        self.assertAlmostEqual(float(formation[0]), 0.0)
        self.assertAlmostEqual(float(formation[9]), 0.0)

    def test_comparison_marks_lower_errors_as_improvements(self):
        def result(phase, energy, force):
            return {
                "task_1_phase_formation": {"formation_energy_rmse_ev_per_atom": phase},
                "task_2_melt_quench": {
                    "energy_mae_mev_per_atom": energy,
                    "force_rmse_mev_per_angstrom": force,
                },
            }

        compared = comparison(result(0.2, 40.0, 80.0), result(0.1, 30.0, 90.0))
        self.assertTrue(compared["task_1_formation_rmse_ev_per_atom"]["fine_tuning_improved"])
        self.assertFalse(compared["task_2_force_rmse_mev_per_angstrom"]["fine_tuning_improved"])

    def test_named_comparison_does_not_mislabel_specialist(self):
        def result(phase, energy, force):
            return {
                "task_1_phase_formation": {
                    "formation_energy_rmse_ev_per_atom": phase
                },
                "task_2_melt_quench": {
                    "energy_mae_mev_per_atom": energy,
                    "force_rmse_mev_per_angstrom": force,
                },
            }

        compared = named_comparison(
            result(0.2, 40.0, 80.0),
            result(0.1, 30.0, 90.0),
            "baseline",
            "specialist",
        )
        force = compared["task_2_force_rmse_mev_per_angstrom"]
        self.assertEqual(force["baseline"], 80.0)
        self.assertEqual(force["specialist"], 90.0)
        self.assertFalse(force["candidate_improved"])

    def test_validation_selection_prioritizes_force_error(self):
        candidates = {
            "repeat_1": {
                "energy_mae_mev_per_atom": 1.0,
                "force_rmse_mev_per_angstrom": 125.0,
            },
            "repeat_2": {
                "energy_mae_mev_per_atom": 2.0,
                "force_rmse_mev_per_angstrom": 120.0,
            },
        }
        self.assertEqual(select_validation_candidate(candidates), "repeat_2")

    def test_validation_selection_breaks_exact_force_tie_with_energy(self):
        candidates = {
            "repeat_1": {
                "energy_mae_mev_per_atom": 2.0,
                "force_rmse_mev_per_angstrom": 120.0,
            },
            "repeat_2": {
                "energy_mae_mev_per_atom": 1.0,
                "force_rmse_mev_per_angstrom": 120.0,
            },
        }
        self.assertEqual(select_validation_candidate(candidates), "repeat_2")

    def test_validation_selection_rejects_nonfinite_metric(self):
        with self.assertRaisesRegex(ValueError, "Invalid force_rmse"):
            select_validation_candidate(
                {
                    "repeat_1": {
                        "energy_mae_mev_per_atom": 1.0,
                        "force_rmse_mev_per_angstrom": np.nan,
                    }
                }
            )


if __name__ == "__main__":
    unittest.main()
