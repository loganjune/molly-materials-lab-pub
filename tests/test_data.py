import tempfile
import unittest
from pathlib import Path

import numpy as np

from molly_materials_lab.data import audit_file, iter_extxyz


SAMPLE = """3
Lattice=\"5 0 0 0 5 0 0 0 5\" Properties=species:S:1:pos:R:3:forces:R:3 energy=-6 energy_per_at=-2 label=test pbc=\"T T T\"
Li 0 0 0 0.1 0.2 0.3
P 1 0 0 -0.1 0 0
S 0 1 0 0 -0.2 -0.3
"""


class MaterialsDataTests(unittest.TestCase):
    def test_parses_periodic_energy_force_record(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.extxyz"
            path.write_text(SAMPLE, encoding="utf-8")
            structure = next(iter_extxyz(path))
        self.assertEqual(structure.symbols, ("Li", "P", "S"))
        self.assertEqual(structure.composition, "LiPS")
        self.assertEqual(structure.force_field, "forces")
        self.assertAlmostEqual(structure.energy_per_atom, -2.0)
        np.testing.assert_allclose(structure.lattice, np.eye(3) * 5)

    def test_audit_detects_duplicate_records(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.extxyz"
            path.write_text(SAMPLE + SAMPLE, encoding="utf-8")
            summary, fingerprints = audit_file(path)
        self.assertEqual(summary["structures"], 2)
        self.assertEqual(summary["duplicate_geometries_within_file"], 1)
        self.assertEqual(summary["duplicate_labeled_records_within_file"], 1)
        self.assertEqual(len(fingerprints["geometry"]), 1)
        self.assertEqual(len(fingerprints["labeled"]), 1)


if __name__ == "__main__":
    unittest.main()
