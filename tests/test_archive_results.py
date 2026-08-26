import io
import json
import tarfile
import tempfile
import unittest
from pathlib import Path

from feprest import archive_results


class ArchiveResultTests(unittest.TestCase):
    def make_result(self, root: Path) -> Path:
        target = root / "wt_A1V"
        target.mkdir()
        required = {
            "bar1.log": "diagnostic\nBAR 1.25 0.20\ntrailing text\n",
            "conf_ionized.pdb": "ATOM\n",
            "topol_ionized.top": "[ system ]\n",
            "fepbase.pdb": "ATOM\n",
            "fepbase.top": "[ system ]\n",
            "fepbase_A.pdb": "ATOM A\n",
            "fepbase_B.pdb": "ATOM B\n",
            "done_step.txt": "8\n",
        }
        for name, content in required.items():
            (target / name).write_text(content, encoding="utf-8")
        for index in range(2):
            replica = target / "prodrun" / f"rep{index}"
            replica.mkdir(parents=True)
            (replica / "deltae.xvg").write_text(
                f"0 {index} 0.0 {1 - index} 1.0\n", encoding="utf-8"
            )
        return target

    def test_plan_requires_all_replica_energies(self):
        with tempfile.TemporaryDirectory() as directory:
            target = self.make_result(Path(directory))
            (target / "prodrun/rep1/deltae.xvg").unlink()
            with self.assertRaisesRegex(ValueError, "Missing or empty"):
                archive_results.build_plan(target)

    def test_plan_rejects_nonfinite_bar(self):
        with tempfile.TemporaryDirectory() as directory:
            target = self.make_result(Path(directory))
            (target / "bar1.log").write_text("BAR nan 0.2\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "No finite"):
                archive_results.build_plan(target)

    def test_plan_requires_completed_stage(self):
        with tempfile.TemporaryDirectory() as directory:
            target = self.make_result(Path(directory))
            (target / "done_step.txt").write_text("7\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "below required stage 8"):
                archive_results.build_plan(target)

    def test_plan_rejects_corrupt_replica_energy(self):
        with tempfile.TemporaryDirectory() as directory:
            target = self.make_result(Path(directory))
            (target / "prodrun/rep1/deltae.xvg").write_text(
                "corrupt\n", encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "No valid energy record"):
                archive_results.build_plan(target)

    def test_archive_manifest_and_checksums_verify(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = self.make_result(root)
            plan = archive_results.build_plan(target)
            archive = archive_results.create_archive(plan, root / "archives")
            manifest = archive_results.verify_archive(archive)
            self.assertEqual(manifest["replica_count"], 2)
            self.assertEqual(manifest["bar"]["dG_kcal_per_mol"], 1.25)
            paths = {record["path"] for record in manifest["files"]}
            self.assertIn("prodrun/rep0/deltae.xvg", paths)
            self.assertIn("prodrun/rep1/deltae.xvg", paths)

    def test_verification_detects_changed_archive_member(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = self.make_result(root)
            archive = archive_results.create_archive(
                archive_results.build_plan(target), root / "archives"
            )
            tampered = root / "tampered.tar.gz"
            with tarfile.open(archive, "r:gz") as source, tarfile.open(
                tampered, "w:gz"
            ) as destination:
                for member in source.getmembers():
                    extracted = source.extractfile(member)
                    self.assertIsNotNone(extracted)
                    content = extracted.read()
                    if member.name.endswith("prodrun/rep0/deltae.xvg"):
                        content += b"changed"
                    replacement = tarfile.TarInfo(member.name)
                    replacement.size = len(content)
                    replacement.mode = member.mode
                    destination.addfile(
                        replacement, fileobj=io.BytesIO(content)
                    )
            with self.assertRaisesRegex(ValueError, "size mismatch"):
                archive_results.verify_archive(tampered)

    def test_prune_is_lossless_and_requires_exact_confirmation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = self.make_result(root)
            trajectory = target / "prodrun/rep0/prodrun.trr"
            trajectory.write_bytes(b"trajectory bytes")
            plan = archive_results.build_plan(target, prune_paths=["prodrun"])
            archive = archive_results.create_archive(plan, root / "archives")
            with self.assertRaisesRegex(ValueError, "exactly match"):
                archive_results.prune_archived_paths(plan, archive, "wrong")
            self.assertTrue(trajectory.is_file())

            archive_results.prune_archived_paths(plan, archive, str(target.resolve()))
            self.assertFalse((target / "prodrun").exists())
            marker = json.loads(
                (target / "FEPSUITE_ARCHIVED.json").read_text(encoding="utf-8")
            )
            self.assertEqual(marker["pruned"], ["prodrun"])
            with tarfile.open(archive, "r:gz") as handle:
                restored = handle.extractfile(
                    f"{target.name}/prodrun/rep0/prodrun.trr"
                )
                self.assertIsNotNone(restored)
                self.assertEqual(restored.read(), b"trajectory bytes")

    def test_prune_path_cannot_escape_target(self):
        with tempfile.TemporaryDirectory() as directory:
            target = self.make_result(Path(directory))
            with self.assertRaisesRegex(ValueError, "relative path"):
                archive_results.build_plan(target, prune_paths=["../outside"])


if __name__ == "__main__":
    unittest.main()
