import tempfile
import unittest
from pathlib import Path

from molly_materials_lab.fetch import ARTIFACTS, UPSTREAM_COMMIT, verify


class MaterialsFetchTests(unittest.TestCase):
    def test_manifest_is_pinned_and_destinations_are_unique(self):
        self.assertEqual(len(UPSTREAM_COMMIT), 40)
        destinations = [artifact.destination for artifact in ARTIFACTS]
        self.assertEqual(len(destinations), len(set(destinations)))
        self.assertTrue(all(len(artifact.sha256) == 64 for artifact in ARTIFACTS))

    def test_verify_rejects_changed_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "artifact"
            path.write_bytes(b"unexpected")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                verify(path, "0" * 64)


if __name__ == "__main__":
    unittest.main()
