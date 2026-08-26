#!/usr/bin/env python3
"""Combine paired RBFE legs and fit a cycle-aware ligand network."""

import argparse
import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Iterable, Optional, Tuple

import numpy

from feprest.archive_results import parse_bar_result


@dataclass(frozen=True)
class EdgeResult:
    ligand_a: str
    ligand_b: str
    delta_delta_g: float
    uncertainty: float
    complex_delta_g: float
    complex_uncertainty: float
    solvent_delta_g: float
    solvent_uncertainty: float
    source: str


@dataclass(frozen=True)
class LigandEstimate:
    ligand: str
    relative_delta_g: float
    uncertainty: float


@dataclass(frozen=True)
class EdgeDiagnostic:
    edge: EdgeResult
    fitted_delta_delta_g: float
    residual: float
    standardized_residual: float


@dataclass(frozen=True)
class NetworkFit:
    reference_ligand: str
    ligand_estimates: Tuple[LigandEstimate, ...]
    edge_diagnostics: Tuple[EdgeDiagnostic, ...]
    chi_square: float
    degrees_of_freedom: int


def _resolve_leg(edge_file: Path, value: str) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = edge_file.parent / path
    path = path.resolve()
    if not path.is_dir():
        raise FileNotFoundError(path)
    return path


def read_edge_file(path) -> Tuple[EdgeResult, ...]:
    """Read paired leg directories and combine independent BAR uncertainties."""
    edge_file = Path(path).expanduser().resolve()
    if not edge_file.is_file():
        raise FileNotFoundError(edge_file)
    with edge_file.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        required = {
            "ligand_a", "ligand_b", "complex_directory", "solvent_directory"
        }
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(
                f"Edge file must contain columns {sorted(required)}: {edge_file}"
            )
        rows = list(reader)
    if not rows:
        raise ValueError(f"Edge file contains no transformations: {edge_file}")

    results = []
    for row_number, row in enumerate(rows, start=2):
        ligand_a = row["ligand_a"].strip()
        ligand_b = row["ligand_b"].strip()
        if not ligand_a or not ligand_b or ligand_a == ligand_b:
            raise ValueError(f"Invalid ligand pair at {edge_file}:{row_number}")
        complex_dir = _resolve_leg(edge_file, row["complex_directory"].strip())
        solvent_dir = _resolve_leg(edge_file, row["solvent_directory"].strip())
        complex_value, complex_error = parse_bar_result(complex_dir / "bar1.log")
        solvent_value, solvent_error = parse_bar_result(solvent_dir / "bar1.log")
        uncertainty = math.hypot(complex_error, solvent_error)
        if uncertainty <= 0:
            raise ValueError(
                f"Combined uncertainty must be positive at {edge_file}:{row_number}"
            )
        results.append(EdgeResult(
            ligand_a=ligand_a,
            ligand_b=ligand_b,
            delta_delta_g=complex_value - solvent_value,
            uncertainty=uncertainty,
            complex_delta_g=complex_value,
            complex_uncertainty=complex_error,
            solvent_delta_g=solvent_value,
            solvent_uncertainty=solvent_error,
            source=f"{edge_file}:{row_number}",
        ))
    return tuple(results)


def read_edges(paths: Iterable[str]) -> Tuple[EdgeResult, ...]:
    results = []
    for path in paths:
        results.extend(read_edge_file(path))
    if not results:
        raise ValueError("No RBFE edges were loaded")
    return tuple(results)


def _check_connected(edges: Iterable[EdgeResult], ligands, reference: str) -> None:
    adjacency = {ligand: set() for ligand in ligands}
    for edge in edges:
        adjacency[edge.ligand_a].add(edge.ligand_b)
        adjacency[edge.ligand_b].add(edge.ligand_a)
    visited = set()
    pending = [reference]
    while pending:
        ligand = pending.pop()
        if ligand in visited:
            continue
        visited.add(ligand)
        pending.extend(adjacency[ligand] - visited)
    missing = sorted(set(ligands) - visited)
    if missing:
        raise ValueError(
            f"RBFE network is disconnected from {reference!r}: {missing}"
        )


def fit_network(
    edges: Iterable[EdgeResult], reference_ligand: Optional[str] = None
) -> NetworkFit:
    """Fit all directed edge differences using independent Gaussian weights."""
    edges = tuple(edges)
    if not edges:
        raise ValueError("At least one RBFE edge is required")
    for edge in edges:
        if (
            edge.ligand_a == edge.ligand_b
            or not math.isfinite(edge.delta_delta_g)
            or not math.isfinite(edge.uncertainty)
            or edge.uncertainty <= 0
        ):
            raise ValueError(f"Invalid RBFE edge: {edge}")
    ligands = sorted({
        ligand
        for edge in edges
        for ligand in (edge.ligand_a, edge.ligand_b)
    })
    reference = reference_ligand or ligands[0]
    if reference not in ligands:
        raise ValueError(f"Reference ligand is not in the network: {reference}")
    _check_connected(edges, ligands, reference)

    unknowns = [ligand for ligand in ligands if ligand != reference]
    column = {ligand: index for index, ligand in enumerate(unknowns)}
    design = numpy.zeros((len(edges), len(unknowns)), dtype=float)
    observed = numpy.asarray(
        [edge.delta_delta_g for edge in edges], dtype=float
    )
    weights = numpy.asarray(
        [1.0 / edge.uncertainty**2 for edge in edges], dtype=float
    )
    for row, edge in enumerate(edges):
        if edge.ligand_a != reference:
            design[row, column[edge.ligand_a]] -= 1.0
        if edge.ligand_b != reference:
            design[row, column[edge.ligand_b]] += 1.0
    normal = design.T @ (weights[:, None] * design)
    right = design.T @ (weights * observed)
    if numpy.linalg.matrix_rank(normal) != len(unknowns):
        raise ValueError("RBFE network fit is rank deficient")
    values = numpy.linalg.solve(normal, right)
    covariance = numpy.linalg.inv(normal)

    value_by_ligand = {reference: 0.0}
    uncertainty_by_ligand = {reference: 0.0}
    for ligand, index in column.items():
        value_by_ligand[ligand] = float(values[index])
        variance = float(covariance[index, index])
        uncertainty_by_ligand[ligand] = math.sqrt(max(variance, 0.0))
    estimates = tuple(
        LigandEstimate(
            ligand=ligand,
            relative_delta_g=value_by_ligand[ligand],
            uncertainty=uncertainty_by_ligand[ligand],
        )
        for ligand in ligands
    )

    fitted = design @ values
    residuals = observed - fitted
    diagnostics = tuple(
        EdgeDiagnostic(
            edge=edge,
            fitted_delta_delta_g=float(predicted),
            residual=float(residual),
            standardized_residual=float(residual / edge.uncertainty),
        )
        for edge, predicted, residual in zip(edges, fitted, residuals)
    )
    chi_square = float(numpy.sum(weights * residuals**2))
    degrees_of_freedom = len(edges) - len(unknowns)
    return NetworkFit(
        reference_ligand=reference,
        ligand_estimates=estimates,
        edge_diagnostics=diagnostics,
        chi_square=chi_square,
        degrees_of_freedom=degrees_of_freedom,
    )


def write_results(fit: NetworkFit, output_directory) -> None:
    output = Path(output_directory).expanduser().resolve()
    if output.exists():
        if not output.is_dir():
            raise FileExistsError(output)
        if any(output.iterdir()):
            raise FileExistsError(
                f"Output directory is not empty; refusing to overwrite: {output}"
            )
    else:
        output.mkdir(parents=True)
    with (output / "rbfe_ligand_results.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(["ligand", "relative_dG_kcal_per_mol", "uncertainty"])
        for estimate in fit.ligand_estimates:
            writer.writerow([
                estimate.ligand,
                f"{estimate.relative_delta_g:.10g}",
                f"{estimate.uncertainty:.10g}",
            ])
    with (output / "rbfe_edge_results.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "ligand_a", "ligand_b", "complex_dG", "complex_error",
            "solvent_dG", "solvent_error", "observed_ddG", "edge_error",
            "fitted_ddG", "residual", "standardized_residual", "source",
        ])
        for result in fit.edge_diagnostics:
            edge = result.edge
            writer.writerow([
                edge.ligand_a, edge.ligand_b,
                f"{edge.complex_delta_g:.10g}",
                f"{edge.complex_uncertainty:.10g}",
                f"{edge.solvent_delta_g:.10g}",
                f"{edge.solvent_uncertainty:.10g}",
                f"{edge.delta_delta_g:.10g}", f"{edge.uncertainty:.10g}",
                f"{result.fitted_delta_delta_g:.10g}",
                f"{result.residual:.10g}",
                f"{result.standardized_residual:.10g}", edge.source,
            ])
    reduced = (
        fit.chi_square / fit.degrees_of_freedom
        if fit.degrees_of_freedom > 0 else None
    )
    summary = {
        "reference_ligand": fit.reference_ligand,
        "ligand_count": len(fit.ligand_estimates),
        "edge_count": len(fit.edge_diagnostics),
        "chi_square": fit.chi_square,
        "degrees_of_freedom": fit.degrees_of_freedom,
        "reduced_chi_square": reduced,
        "max_absolute_standardized_residual": max(
            abs(result.standardized_residual)
            for result in fit.edge_diagnostics
        ),
        "uncertainty_model": "independent complex and solvent BAR estimates",
    }
    (output / "rbfe_network_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Combine paired RBFE legs and fit all network edges"
    )
    parser.add_argument("edge_files", nargs="+")
    parser.add_argument("--reference-ligand")
    parser.add_argument("--output", default="rbfe_analysis")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    fit = fit_network(read_edges(args.edge_files), args.reference_ligand)
    write_results(fit, args.output)
    reduced = (
        fit.chi_square / fit.degrees_of_freedom
        if fit.degrees_of_freedom > 0 else None
    )
    print(f"Reference ligand: {fit.reference_ligand}")
    print(f"Edges: {len(fit.edge_diagnostics)}")
    print(f"Chi-square: {fit.chi_square:.6g}")
    print(
        "Reduced chi-square: "
        + (f"{reduced:.6g}" if reduced is not None else "not defined (no cycles)")
    )


if __name__ == "__main__":
    main()
