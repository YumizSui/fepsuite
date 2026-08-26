from contextlib import redirect_stderr
import io
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from feprest.tools import combine_ligand, ligand_param, prep_mutation_fep


def ligand_itp(atomtype_sigma="0.300"):
    return (
        "[ atomtypes ]\n"
        f"c3  12.011  0.0  A  {atomtype_sigma}  0.100\n"
        "h1   1.008  0.0  A  0.200  0.010\n\n"
        "[ moleculetype ]\n"
        "LIG 3\n\n"
        "[ atoms ]\n"
        "1 c3 1 LIG C1 1 0.0 12.011\n"
        "2 h1 1 LIG H1 1 0.0 1.008\n"
    )


def ligand_gro(second_name="H1"):
    return (
        "LIG\n"
        "2\n"
        "    1LIG     C1    1   0.100   0.200   0.300\n"
        f"    1LIG  {second_name:>5s}    2   0.150   0.250   0.350\n"
        "   1.00000   1.00000   1.00000\n"
    )


def protein_top(atomtype_sigma="0.250"):
    return (
        "[ defaults ]\n1 2 yes 0.5 0.8333\n\n"
        "[ atomtypes ]\n"
        f"p1  12.011  0.0  A  {atomtype_sigma}  0.200\n\n"
        "[ moleculetype ]\nProtein 3\n\n"
        "[ atoms ]\n1 p1 1 ALA CA 1 0.0 12.011\n\n"
        "[ system ]\nProtein system\n\n"
        "[ molecules ]\nProtein 1\nSOL 10\n"
    )


class LigandParameterTests(unittest.TestCase):
    def test_existing_parameters_validate_atom_order(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            itp = root / "lig.itp"
            gro = root / "lig.gro"
            itp.write_text(ligand_itp())
            gro.write_text(ligand_gro())
            result = ligand_param.use_existing_parameters(itp, gro)
            self.assertEqual(result.molecule_name, "LIG")

    def test_existing_parameters_reject_atom_order_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            itp = root / "lig.itp"
            gro = root / "lig.gro"
            itp.write_text(ligand_itp())
            gro.write_text(ligand_gro(second_name="HX"))
            with self.assertRaisesRegex(ValueError, "atom order mismatch"):
                ligand_param.use_existing_parameters(itp, gro)

    def test_existing_parameters_reject_truncated_gro(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            itp = root / "lig.itp"
            gro = root / "lig.gro"
            itp.write_text(ligand_itp())
            gro.write_text("LIG\n2\n")
            with self.assertRaisesRegex(ValueError, "Truncated GRO"):
                ligand_param.use_existing_parameters(itp, gro)

    def test_acpype_cache_is_tied_to_input_and_options(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sdf = root / "lig.sdf"
            output = root / "parameters"
            sdf.write_text("test sdf\n")

            def fake_run(_command, *, cwd, env, **_kwargs):
                self.assertEqual(
                    Path(env["PATH"].split(os.pathsep, 1)[0]),
                    Path("/usr/bin").resolve(),
                )
                acpype_output = Path(cwd) / "LIG.acpype"
                acpype_output.mkdir()
                (acpype_output / "LIG_GMX.itp").write_text(ligand_itp())
                (acpype_output / "LIG_GMX.gro").write_text(ligand_gro())
                (acpype_output / "LIG_GMX.top").write_text(ligand_itp())
                (acpype_output / "posre_LIG.itp").write_text("[ position_restraints ]\n")
                return SimpleNamespace(returncode=0, stdout="", stderr="")

            with mock.patch.object(
                ligand_param.subprocess, "run", side_effect=fake_run
            ) as run:
                first = ligand_param.parameterize_ligand(
                    sdf,
                    output,
                    acpype_executable="/usr/bin/true",
                    net_charge=0,
                    basename="LIG",
                )
                second = ligand_param.parameterize_ligand(
                    sdf,
                    output,
                    acpype_executable="/usr/bin/true",
                    net_charge=0,
                    basename="LIG",
                )
            self.assertEqual(run.call_count, 1)
            self.assertEqual(first, second)
            self.assertTrue((output / "ligand_params.json").is_file())


class CombineLigandTests(unittest.TestCase):
    def test_combines_topology_before_solvent(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            protein = root / "protein.top"
            itp = root / "source" / "lig.itp"
            output = root / "combined" / "fepbase.top"
            itp.parent.mkdir()
            protein.write_text(protein_top())
            itp.write_text(ligand_itp())

            included = combine_ligand.combine_topology(
                protein, itp, "LIG", output
            )
            text = output.read_text()
            self.assertLess(text.index("c3  12.011"), text.index("[ moleculetype ]"))
            self.assertLess(text.index('#include "lig.itp"'), text.index("[ system ]"))
            self.assertLess(text.index("LIG                  1"), text.index("SOL 10"))
            self.assertNotIn("[ atomtypes ]", included.read_text())

    def test_rejects_conflicting_atomtype(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            protein = root / "protein.top"
            itp = root / "lig.itp"
            output = root / "combined.top"
            protein.write_text(
                protein_top() + "\n"
            )
            itp.write_text(ligand_itp())
            conflicting = protein.read_text().replace(
                "p1  12.011", "c3  12.011"
            )
            protein.write_text(conflicting)
            with self.assertRaisesRegex(ValueError, "conflicts"):
                combine_ligand.combine_topology(protein, itp, "LIG", output)

    def test_combines_structure_in_molecule_order(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            protein = root / "protein.pdb"
            ligand = root / "lig.gro"
            output = root / "combined.pdb"
            protein.write_text(
                "ATOM     10  CA  ALA A   1       1.000   2.000   3.000\n"
                "HETATM   20  OW  SOL W   2       4.000   5.000   6.000\n"
                "END\n"
            )
            ligand.write_text(ligand_gro())
            combine_ligand.combine_structure(protein, ligand, output)
            atom_lines = [
                line for line in output.read_text().splitlines()
                if line.startswith(("ATOM  ", "HETATM"))
            ]
            self.assertEqual(
                [line[6:11].strip() for line in atom_lines],
                ["1", "2", "3", "4"],
            )
            self.assertEqual(
                [line[17:20].strip() for line in atom_lines],
                ["ALA", "LIG", "LIG", "SOL"],
            )


class ProteinLigandMutationTests(unittest.TestCase):
    def _parameters(self, root):
        itp = root / "lig.itp"
        gro = root / "lig.gro"
        itp.write_text(ligand_itp())
        gro.write_text(ligand_gro())
        return ligand_param.use_existing_parameters(itp, gro)

    def _generator(self, pdb, parameters):
        return prep_mutation_fep.LigandProteinMutationGenerator(
            str(pdb),
            "gmx",
            "python3",
            "faspr",
            "/fepsuite",
            "testff",
            "tip3p",
            0.5,
            1.2,
            0.15,
            "NA",
            "CL",
            64,
            parameters,
        )

    def test_wild_type_input_excludes_heteroatoms(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pdb = root / "complex.pdb"
            output = root / "protein.pdb"
            pdb.write_text(
                "ATOM      1  CA  ALA A   1       1.000   2.000   3.000\n"
                "HETATM    2  C1  LIG L   2       4.000   5.000   6.000\n"
                "CONECT    2\nEND\n"
            )
            generator = self._generator(pdb, self._parameters(root))
            generator.generate_wt(pdb, output)
            text = output.read_text()
            self.assertIn("ATOM      1", text)
            self.assertNotIn("HETATM", text)
            self.assertNotIn("CONECT", text)

    def test_protein_input_rejects_nonprotein_atom_residue(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pdb = root / "rna.pdb"
            output = root / "protein.pdb"
            pdb.write_text(
                "ATOM      1  P     A A   1       1.000   2.000   3.000\n"
            )
            with self.assertRaisesRegex(ValueError, "does not support ATOM residue"):
                prep_mutation_fep.LigandProteinMutationGenerator._write_protein_input(
                    pdb, output
                )

    def test_full_system_keeps_protein_only_reference_snapshot(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pdb = root / "complex.pdb"
            pdb.write_text(
                "ATOM      1  CA  ALA A   1       1.000   2.000   3.000\nEND\n"
            )
            parameters = self._parameters(root)
            generator = self._generator(pdb, parameters)
            fep = root / "fep"
            fep.mkdir()
            (fep / "fepbase.top").write_text(protein_top())
            for name in ("fepbase.pdb", "fepbase_A.pdb", "fepbase_B.pdb"):
                (fep / name).write_text(pdb.read_text())

            reference_top, reference_pdb = generator.prepare_full_system(fep)

            self.assertNotIn("LIG", reference_top.read_text())
            self.assertNotIn("LIG", reference_pdb.read_text())
            self.assertIn("LIG                  1", (fep / "fepbase.top").read_text())
            for name in ("fepbase.pdb", "fepbase_A.pdb", "fepbase_B.pdb"):
                self.assertIn("LIG", (fep / name).read_text())

    def test_cli_requires_paired_existing_parameter_files(self):
        common = [
            "--gmx", "gmx", "--faspr", "faspr", "--pdb", "input.pdb",
            "--mutation", "A1V", "--ff", "testff",
        ]
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            prep_mutation_fep.argparse_options(
                common + ["--ligand-itp", "lig.itp"]
            )

    def test_cli_parses_replica_count_as_integer(self):
        common = [
            "--gmx", "gmx", "--faspr", "faspr", "--pdb", "input.pdb",
            "--mutation", "A1V", "--ff", "testff",
        ]
        args = prep_mutation_fep.argparse_options(
            common + ["--difficult-nrep", "48"]
        )
        self.assertEqual(args.difficult_nrep, 48)

    def test_cli_creates_ligand_generator_from_existing_parameters(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            parameters = self._parameters(root)
            args = prep_mutation_fep.argparse_options([
                "--gmx", "gmx", "--faspr", "faspr", "--pdb", "input.pdb",
                "--mutation", "A1V", "--ff", "testff",
                "--ligand-itp", str(parameters.itp),
                "--ligand-gro", str(parameters.gro),
            ])
            generator = prep_mutation_fep.create_generator(args)
            self.assertIsInstance(
                generator, prep_mutation_fep.LigandProteinMutationGenerator
            )
            self.assertEqual(generator.ligand_parameters.molecule_name, "LIG")


if __name__ == "__main__":
    unittest.main()
