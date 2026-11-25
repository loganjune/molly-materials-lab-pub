import unittest

import numpy as np

from molly_materials_lab.benchmark import _formation_energies, comparison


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


if __name__ == "__main__":
    unittest.main()
