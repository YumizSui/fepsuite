#!/usr/bin/env python3
"""Validated atom mapping for ligand transformations."""

from dataclasses import dataclass
import itertools
import math
from pathlib import Path
from typing import Tuple

from rdkit import Chem
from rdkit.Chem import rdFMCS, rdMolAlign


@dataclass(frozen=True)
class AtomMapping:
    pairs: Tuple[Tuple[int, int], ...]
    heavy_pairs: Tuple[Tuple[int, int], ...]
    mcs_smarts: str
    fit_rmsd: float


def load_single_sdf(path) -> Chem.Mol:
    """Load exactly one valid molecule, retaining explicit hydrogens."""
    sdf_path = Path(path).expanduser().resolve()
    if not sdf_path.is_file():
        raise FileNotFoundError(sdf_path)
    molecules = [
        molecule
        for molecule in Chem.SDMolSupplier(str(sdf_path), removeHs=False)
        if molecule is not None
    ]
    if len(molecules) != 1:
        raise ValueError(
            f"Expected one valid molecule in {sdf_path}, found {len(molecules)}"
        )
    if molecules[0].GetNumConformers() != 1:
        raise ValueError(f"Molecule in {sdf_path} does not have one 3D conformer")
    return molecules[0]


def _read_gro_coordinates(path):
    gro_path = Path(path).expanduser().resolve()
    with gro_path.open(encoding="utf-8") as handle:
        if not handle.readline():
            raise ValueError(f"Empty GRO file: {gro_path}")
        try:
            atom_count = int(handle.readline().strip())
        except ValueError as error:
            raise ValueError(f"Invalid GRO atom count in {gro_path}") from error
        records = []
        for _ in range(atom_count):
            line = handle.readline()
            if not line:
                raise ValueError(f"Truncated GRO coordinates in {gro_path}")
            try:
                position = (
                    float(line[20:28]) * 10.0,
                    float(line[28:36]) * 10.0,
                    float(line[36:44]) * 10.0,
                )
            except ValueError as error:
                raise ValueError(f"Invalid GRO coordinate in {gro_path}") from error
            records.append((line[10:15].strip(), position))
        if not handle.readline():
            raise ValueError(f"Missing GRO box in {gro_path}")
    return records


def _name_matches_element(atom_name: str, symbol: str) -> bool:
    name = atom_name.upper().lstrip("0123456789")
    if symbol in ("Cl", "Br", "Si"):
        return name.startswith(symbol.upper())
    return name.startswith(symbol[0].upper())


def validate_sdf_gro_order(
    molecule: Chem.Mol,
    gro_path,
    *,
    distance_rms_tolerance: float = 0.05,
) -> float:
    """Verify that SDF and GRO atom indices describe the same coordinates."""
    records = _read_gro_coordinates(gro_path)
    if molecule.GetNumAtoms() != len(records):
        raise ValueError(
            f"SDF/GRO atom-count mismatch: {molecule.GetNumAtoms()} and "
            f"{len(records)}"
        )
    conformer = molecule.GetConformer()
    sdf_positions = []
    gro_positions = []
    for index, (atom_name, position) in enumerate(records):
        atom = molecule.GetAtomWithIdx(index)
        if not _name_matches_element(atom_name, atom.GetSymbol()):
            raise ValueError(
                "SDF/GRO atom-order mismatch at atom "
                f"{index + 1}: {atom.GetSymbol()} and {atom_name}"
            )
        point = conformer.GetAtomPosition(index)
        sdf_positions.append((point.x, point.y, point.z))
        gro_positions.append(position)

    squared_error = 0.0
    pair_count = 0
    for first in range(len(records)):
        for second in range(first):
            sdf_distance = math.dist(sdf_positions[first], sdf_positions[second])
            gro_distance = math.dist(gro_positions[first], gro_positions[second])
            squared_error += (sdf_distance - gro_distance) ** 2
            pair_count += 1
    distance_rms = math.sqrt(squared_error / pair_count) if pair_count else 0.0
    if distance_rms > distance_rms_tolerance:
        raise ValueError(
            "SDF/GRO atom order or geometry is inconsistent: pair-distance RMS "
            f"{distance_rms:.4f} A exceeds {distance_rms_tolerance:.4f} A"
        )
    return distance_rms


def _best_heavy_mapping(molecule_a, molecule_b, query):
    heavy_a = Chem.RemoveHs(molecule_a)
    heavy_b = Chem.RemoveHs(molecule_b)
    original_a = [
        atom.GetIdx() for atom in molecule_a.GetAtoms() if atom.GetAtomicNum() != 1
    ]
    original_b = [
        atom.GetIdx() for atom in molecule_b.GetAtoms() if atom.GetAtomicNum() != 1
    ]
    matches_a = heavy_a.GetSubstructMatches(query, uniquify=True, maxMatches=1000)
    matches_b = heavy_b.GetSubstructMatches(query, uniquify=True, maxMatches=1000)
    if not matches_a or not matches_b:
        raise ValueError("MCS could not be matched back to both ligands")
    if len(matches_a) * len(matches_b) > 10000:
        raise ValueError(
            "Atom mapping is too ambiguous: more than 10000 symmetry mappings"
        )

    best_pairs = None
    best_rmsd = math.inf
    for match_a in matches_a:
        for match_b in matches_b:
            pairs = tuple(
                (original_a[index_a], original_b[index_b])
                for index_a, index_b in zip(match_a, match_b)
            )
            rmsd, _ = rdMolAlign.GetAlignmentTransform(
                molecule_b,
                molecule_a,
                atomMap=[(index_b, index_a) for index_a, index_b in pairs],
            )
            if rmsd < best_rmsd:
                best_pairs = pairs
                best_rmsd = float(rmsd)
    return best_pairs, best_rmsd


def _map_attached_hydrogens(molecule_a, molecule_b, heavy_pairs):
    aligned_b = Chem.Mol(molecule_b)
    rdMolAlign.AlignMol(
        aligned_b,
        molecule_a,
        atomMap=[(index_b, index_a) for index_a, index_b in heavy_pairs],
    )
    conformer_a = molecule_a.GetConformer()
    conformer_b = aligned_b.GetConformer()
    hydrogen_pairs = []
    for heavy_a, heavy_b in heavy_pairs:
        hydrogens_a = [
            atom.GetIdx()
            for atom in molecule_a.GetAtomWithIdx(heavy_a).GetNeighbors()
            if atom.GetAtomicNum() == 1
        ]
        hydrogens_b = [
            atom.GetIdx()
            for atom in molecule_b.GetAtomWithIdx(heavy_b).GetNeighbors()
            if atom.GetAtomicNum() == 1
        ]
        if not hydrogens_a or not hydrogens_b:
            continue
        if len(hydrogens_a) <= len(hydrogens_b):
            candidates = (
                tuple(zip(hydrogens_a, permutation))
                for permutation in itertools.permutations(
                    hydrogens_b, len(hydrogens_a)
                )
            )
        else:
            candidates = (
                tuple(zip(permutation, hydrogens_b))
                for permutation in itertools.permutations(
                    hydrogens_a, len(hydrogens_b)
                )
            )
        best = min(
            candidates,
            key=lambda pairs: sum(
                (
                    conformer_a.GetAtomPosition(index_a)
                    - conformer_b.GetAtomPosition(index_b)
                ).LengthSq()
                for index_a, index_b in pairs
            ),
        )
        hydrogen_pairs.extend(best)
    return tuple(hydrogen_pairs)


def find_atom_mapping(
    molecule_a: Chem.Mol,
    molecule_b: Chem.Mol,
    *,
    timeout: int = 60,
    include_hydrogens: bool = True,
) -> AtomMapping:
    """Find a valence- and ring-aware MCS, resolving symmetry by 3D fit."""
    heavy_a = Chem.RemoveHs(molecule_a)
    heavy_b = Chem.RemoveHs(molecule_b)
    result = rdFMCS.FindMCS(
        [heavy_a, heavy_b],
        atomCompare=rdFMCS.AtomCompare.CompareElements,
        bondCompare=rdFMCS.BondCompare.CompareOrder,
        matchValences=True,
        ringMatchesRingOnly=True,
        completeRingsOnly=True,
        matchChiralTag=True,
        timeout=int(timeout),
    )
    if result.canceled:
        raise TimeoutError(f"MCS search exceeded {timeout} seconds")
    if result.numAtoms < 1:
        raise ValueError("Ligands have no common heavy-atom substructure")
    query = Chem.MolFromSmarts(result.smartsString)
    if query is None:
        raise ValueError(f"RDKit returned invalid MCS SMARTS: {result.smartsString}")
    heavy_pairs, fit_rmsd = _best_heavy_mapping(molecule_a, molecule_b, query)
    hydrogen_pairs = ()
    if include_hydrogens:
        hydrogen_pairs = _map_attached_hydrogens(
            molecule_a, molecule_b, heavy_pairs
        )
    pairs = tuple(sorted((*heavy_pairs, *hydrogen_pairs)))
    return AtomMapping(
        pairs=pairs,
        heavy_pairs=tuple(heavy_pairs),
        mcs_smarts=result.smartsString,
        fit_rmsd=fit_rmsd,
    )
