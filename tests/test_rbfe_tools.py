import math
import tempfile
import unittest
from pathlib import Path

try:
    from rdkit import Chem
    from rdkit.Chem import AllChem
except ImportError:
    HAVE_RDKIT = False
else:
    HAVE_RDKIT = True
    from feprest.tools.ligand_param import LigandParameters
    from rbfe.tools import atom_mapping, fepgen_pair, prep_ligand_fep


@unittest.skipUnless(HAVE_RDKIT, "RDKit is required for RBFE tests")
class RbfeToolTests(unittest.TestCase):
    def _molecule_files(self, root: Path, name: str, smiles: str):
        molecule = Chem.AddHs(Chem.MolFromSmiles(smiles))
        self.assertEqual(AllChem.EmbedMolecule(molecule, randomSeed=20260826), 0)
        AllChem.UFFOptimizeMolecule(molecule)
        sdf = root / f"{name}.sdf"
        writer = Chem.SDWriter(str(sdf))
        writer.write(molecule)
        writer.close()

        atom_names = []
        element_counts = {}
        for atom in molecule.GetAtoms():
            symbol = atom.GetSymbol()
            element_counts[symbol] = element_counts.get(symbol, 0) + 1
            atom_names.append(f"{symbol}{element_counts[symbol]}")
        gro = root / f"{name}.gro"
        records = [f"{name}\n", f"{molecule.GetNumAtoms()}\n"]
        conformer = molecule.GetConformer()
        for index, atom_name in enumerate(atom_names, start=1):
            point = conformer.GetAtomPosition(index - 1)
            records.append(
                f"{1:5d}{'LIG':<5s}{atom_name:>5s}{index:5d}"
                f"{point.x / 10:8.3f}{point.y / 10:8.3f}{point.z / 10:8.3f}\n"
            )
        records.append("   3.00000   3.00000   3.00000\n")
        gro.write_text("".join(records), encoding="utf-8")

        itp = root / f"{name}.itp"
        itp.write_text("[ moleculetype ]\nLIG 3\n", encoding="utf-8")
        top = root / f"{name}.top"
        top.write_text("[ defaults ]\n1 2 yes 0.5 0.8333\n", encoding="utf-8")
        parameters = LigandParameters(itp, gro, "LIG", top=top)
        return molecule, sdf, parameters

    def test_validates_sdf_gro_atom_order_and_geometry(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            molecule, _sdf, parameters = self._molecule_files(
                root, "ethanol", "CCO"
            )
            rms = atom_mapping.validate_sdf_gro_order(
                molecule, parameters.gro
            )
            self.assertLess(rms, 0.02)

            records = parameters.gro.read_text(encoding="utf-8").splitlines()
            records[2], records[3] = records[3], records[2]
            parameters.gro.write_text("\n".join(records) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "atom order or geometry"):
                atom_mapping.validate_sdf_gro_order(molecule, parameters.gro)

    def test_mapping_preserves_ethanol_core(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ethanol, _sdf_a, _parameters_a = self._molecule_files(
                root, "ethanol", "CCO"
            )
            propanol, _sdf_b, _parameters_b = self._molecule_files(
                root, "propanol", "CCCO"
            )
            mapping = atom_mapping.find_atom_mapping(ethanol, propanol)
            self.assertEqual(len(mapping.heavy_pairs), 3)
            self.assertTrue(math.isfinite(mapping.fit_rmsd))

    def test_rejects_large_edge_before_running_fepgen(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _mol_a, sdf_a, parameters_a = self._molecule_files(
                root, "ethanol", "CCO"
            )
            _mol_b, sdf_b, parameters_b = self._molecule_files(
                root, "propanol", "CCCO"
            )
            with self.assertRaisesRegex(ValueError, "changes 1 heavy atoms"):
                fepgen_pair.prepare_hybrid_ligand(
                    sdf_a,
                    parameters_a,
                    sdf_b,
                    parameters_b,
                    root / "hybrid",
                    fepgen_executable="not-called",
                    pp_script="not-called",
                    max_perturbed_heavy_atoms=0,
                )

    def test_rejects_charge_change_by_default(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _mol_a, sdf_a, parameters_a = self._molecule_files(
                root, "amine", "CN"
            )
            _mol_b, sdf_b, parameters_b = self._molecule_files(
                root, "ammonium", "C[NH3+]"
            )
            with self.assertRaisesRegex(ValueError, "Charge-changing"):
                fepgen_pair.prepare_hybrid_ligand(
                    sdf_a,
                    parameters_a,
                    sdf_b,
                    parameters_b,
                    root / "hybrid",
                    fepgen_executable="not-called",
                    pp_script="not-called",
                )

    def test_rejects_nonfinite_fepgen_output(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fepbase.pdb"
            path.write_text("HETATM 1 X LIG 1 nan 0 0\n", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "non-finite"):
                fepgen_pair._reject_nonfinite_output(path)

    def test_hybrid_coordinates_come_from_sdf_pose(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            molecule, _sdf, _parameters = self._molecule_files(
                root, "ethanol", "CCO"
            )
            point = molecule.GetConformer().GetAtomPosition(0)
            output = root / "renamed.pdb"
            names = tuple(f"X{index:03d}" for index in range(molecule.GetNumAtoms()))
            fepgen_pair._write_renamed_pdb(molecule, output, names)
            first_atom = output.read_text(encoding="utf-8").splitlines()[0]
            self.assertAlmostEqual(float(first_atom[30:38]), point.x, places=3)

    def test_normalizes_topology_defaults(self):
        with tempfile.TemporaryDirectory() as directory:
            topology = Path(directory) / "topol.top"
            topology.write_text(
                "[ defaults ]\n1 2 yes 0.5000 0.8333\n",
                encoding="utf-8",
            )
            self.assertEqual(
                fepgen_pair.topology_defaults(topology),
                (1, 2, "yes", 0.5, 0.8333),
            )

    def test_refuses_to_overwrite_edge_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / ".rbfe_build" / "A_to_B").mkdir(parents=True)
            with self.assertRaisesRegex(FileExistsError, "Refusing to overwrite"):
                prep_ligand_fep.prepare_edge(
                    "A", None, None, "B", None, None, None, root,
                    gmx="gmx",
                    fepgen="fepgen",
                    force_field="test",
                    water_model="tip3p",
                    fepsuite_root=root,
                )


if __name__ == "__main__":
    unittest.main()
