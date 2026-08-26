import tempfile
import unittest
from pathlib import Path
from unittest import mock

from feprest.tools import make_mutated_pdb
from feprest.tools.mutation import Mutation
from feprest.tools.prep_mutation_fep import PDBInfoSummary


class FasprSequenceTests(unittest.TestCase):
    def setUp(self):
        self.pdb_info = PDBInfoSummary(
            seq="ACG",
            order=[("A", 1), ("A", 2), ("B", 1)],
            res_chain_dic={
                1: {"A": "A", "B": "G"},
                2: {"A": "C"},
            },
        )

    def test_writes_each_chain_and_preserves_disulfide_marker(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "seq.txt"
            make_mutated_pdb.write_faspr_sequence(path, self.pdb_info, [])
            self.assertEqual(path.read_text(), ">A\nAc\n>B\nG\n")

    def test_applies_chain_specific_mutation(self):
        mutation = Mutation("A", 2, "C", "S")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "seq.txt"
            make_mutated_pdb.write_faspr_sequence(
                path, self.pdb_info, [mutation]
            )
            self.assertEqual(path.read_text(), ">A\nAS\n>B\nG\n")

    def test_rejects_absent_mutation(self):
        mutation = Mutation("A", 99, "A", "S")
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "absent"):
                make_mutated_pdb.write_faspr_sequence(
                    Path(directory) / "seq.txt", self.pdb_info, [mutation]
                )

    def test_rejects_blank_chain_collision_with_chain_x(self):
        pdb_info = PDBInfoSummary(
            seq="AG",
            order=[(" ", 1), ("X", 2)],
            res_chain_dic={1: {" ": "A"}, 2: {"X": "G"}},
        )
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "same FASPR chain label"):
                make_mutated_pdb.write_faspr_sequence(
                    Path(directory) / "seq.txt", pdb_info, []
                )


class MakeMutatedPdbTests(unittest.TestCase):
    def test_runs_faspr_and_copies_generated_structure(self):
        pdb_info = PDBInfoSummary(
            seq="A",
            order=[("A", 1)],
            res_chain_dic={1: {"A": "A"}},
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            input_pdb = root / "input.pdb"
            binary = root / "FASPR"
            output_pdb = root / "result" / "mutant.pdb"
            work_dir = root / "work"
            input_pdb.write_text("MODEL\n")
            binary.write_text("binary placeholder\n")

            def fake_run(command, check):
                self.assertTrue(check)
                completed = Path(command[command.index("-o") + 1])
                completed.write_text("REPACKED\n")

            with (
                mock.patch.object(make_mutated_pdb, "parse_pdb", return_value=pdb_info),
                mock.patch.object(make_mutated_pdb, "update_mutinfo", return_value=[]),
                mock.patch.object(make_mutated_pdb.subprocess, "run", side_effect=fake_run) as run,
            ):
                make_mutated_pdb.make_mutated_pdb(
                    input_pdb, "", binary, output_pdb, work_dir
                )

            self.assertEqual(output_pdb.read_text(), "REPACKED\n")
            command = run.call_args.args[0]
            self.assertEqual(command[1::2], ["-i", "-o", "-s"])


if __name__ == "__main__":
    unittest.main()
