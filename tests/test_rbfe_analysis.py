import csv
import json
import math
import tempfile
import unittest
from pathlib import Path

from rbfe import analyze_results


def edge(a, b, value, error=0.2):
    return analyze_results.EdgeResult(
        ligand_a=a,
        ligand_b=b,
        delta_delta_g=value,
        uncertainty=error,
        complex_delta_g=value,
        complex_uncertainty=error / math.sqrt(2),
        solvent_delta_g=0.0,
        solvent_uncertainty=error / math.sqrt(2),
        source=f"{a}_to_{b}",
    )


class RbfeAnalysisTests(unittest.TestCase):
    def test_reads_paired_legs_with_correct_sign(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            complex_dir = root / "A_to_B"
            solvent_dir = root / "A_to_B_solvent"
            complex_dir.mkdir()
            solvent_dir.mkdir()
            (complex_dir / "bar1.log").write_text(
                "BAR 3.0 0.3\n", encoding="utf-8"
            )
            (solvent_dir / "bar1.log").write_text(
                "BAR 1.0 0.4\n", encoding="utf-8"
            )
            edge_file = root / "A_to_B.tsv"
            with edge_file.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle, delimiter="\t")
                writer.writerow([
                    "ligand_a", "ligand_b", "complex_directory",
                    "solvent_directory",
                ])
                writer.writerow(["A", "B", complex_dir.name, solvent_dir.name])
            result = analyze_results.read_edge_file(edge_file)[0]
            self.assertEqual(result.delta_delta_g, 2.0)
            self.assertAlmostEqual(result.uncertainty, 0.5)

    def test_cycle_consistent_network_recovers_all_ligands(self):
        fit = analyze_results.fit_network((
            edge("A", "B", 1.0),
            edge("B", "C", 2.0),
            edge("A", "C", 3.0),
        ), reference_ligand="A")
        values = {
            estimate.ligand: estimate.relative_delta_g
            for estimate in fit.ligand_estimates
        }
        self.assertAlmostEqual(values["A"], 0.0)
        self.assertAlmostEqual(values["B"], 1.0)
        self.assertAlmostEqual(values["C"], 3.0)
        self.assertAlmostEqual(fit.chi_square, 0.0)
        self.assertEqual(fit.degrees_of_freedom, 1)

    def test_inconsistent_cycle_uses_all_edges_and_reports_residuals(self):
        fit = analyze_results.fit_network((
            edge("A", "B", 1.0),
            edge("B", "C", 2.0),
            edge("A", "C", 4.0),
        ), reference_ligand="A")
        self.assertGreater(fit.chi_square, 0.0)
        self.assertTrue(all(
            abs(result.residual) > 0 for result in fit.edge_diagnostics
        ))

    def test_reverse_edge_orientation_is_respected(self):
        fit = analyze_results.fit_network(
            (edge("B", "A", -1.5),), reference_ligand="A"
        )
        values = {
            estimate.ligand: estimate.relative_delta_g
            for estimate in fit.ligand_estimates
        }
        self.assertAlmostEqual(values["B"], 1.5)

    def test_disconnected_network_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "disconnected"):
            analyze_results.fit_network((
                edge("A", "B", 1.0), edge("C", "D", 2.0)
            ), reference_ligand="A")

    def test_writes_results_without_overwriting_existing_output(self):
        fit = analyze_results.fit_network((
            edge("A", "B", 1.0),
            edge("B", "C", 2.0),
            edge("A", "C", 4.0),
        ), reference_ligand="A")
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "analysis"
            analyze_results.write_results(fit, output)
            summary = json.loads(
                (output / "rbfe_network_summary.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(summary["edge_count"], 3)
            self.assertEqual(summary["degrees_of_freedom"], 1)
            self.assertGreater(summary["reduced_chi_square"], 0.0)
            with self.assertRaisesRegex(FileExistsError, "refusing to overwrite"):
                analyze_results.write_results(fit, output)


if __name__ == "__main__":
    unittest.main()
