#!/usr/bin/env python3
"""Prepare a validated hybrid ligand topology with FEPsuite fepgen."""

from dataclasses import dataclass
import itertools
import math
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Tuple

from feprest.tools.ligand_param import LigandParameters
from rbfe.tools.atom_mapping import (
    AtomMapping,
    find_atom_mapping,
    load_single_sdf,
    validate_sdf_gro_order,
)


@dataclass(frozen=True)
class HybridLigand:
    topology: Path
    structure: Path
    structure_a: Path
    structure_b: Path
    mapping_file: Path
    mapping: AtomMapping


def _preprocess_topology(input_top: Path, output_top: Path, pp_script: Path) -> None:
    subprocess.run(
        [sys.executable, str(pp_script), "-o", str(output_top), str(input_top)],
        check=True,
    )


def _rewrite_topology_atom_names(
    input_top: Path,
    output_top: Path,
    atom_names: Tuple[str, ...],
) -> None:
    lines = input_top.read_text(encoding="utf-8").splitlines(keepends=True)
    output = []
    section = None
    atom_index = 0
    for line in lines:
        content = line.split(";", 1)[0].strip()
        if content.startswith("[") and content.endswith("]"):
            section = content.strip("[] ").lower()
            output.append(line)
            continue
        if section != "atoms" or not content or content.startswith("#"):
            output.append(line)
            continue
        fields = content.split()
        if len(fields) < 8:
            raise ValueError(f"Malformed [ atoms ] line in {input_top}: {line.rstrip()}")
        if atom_index >= len(atom_names):
            raise ValueError(f"Topology has more atoms than expected: {input_top}")
        fields[2] = "1"
        fields[3] = "LIG"
        fields[4] = atom_names[atom_index]
        comment = ";" + line.split(";", 1)[1].rstrip("\n") if ";" in line else ""
        output.append(" ".join(fields) + (" " + comment if comment else "") + "\n")
        atom_index += 1
    if atom_index != len(atom_names):
        raise ValueError(
            f"Topology has {atom_index} atoms; expected {len(atom_names)} in {input_top}"
        )
    output_top.write_text("".join(output), encoding="utf-8")


def _read_gro_records(path: Path):
    with path.open(encoding="utf-8") as handle:
        handle.readline()
        try:
            atom_count = int(handle.readline().strip())
        except ValueError as error:
            raise ValueError(f"Invalid GRO atom count in {path}") from error
        records = [handle.readline() for _ in range(atom_count)]
    if any(not record for record in records):
        raise ValueError(f"Truncated GRO file: {path}")
    return records


def _gro_atom_names(path: Path):
    return tuple(record[10:15].strip() for record in _read_gro_records(path))


def _reject_nonfinite_output(path: Path) -> None:
    content = path.read_text(encoding="utf-8")
    for token in content.replace(";", " ").split():
        try:
            value = float(token)
        except ValueError:
            continue
        if not math.isfinite(value):
            raise RuntimeError(f"fepgen created a non-finite value in {path}")


def _write_renamed_pdb(molecule, output_path: Path, atom_names: Tuple[str, ...]) -> None:
    if molecule.GetNumAtoms() != len(atom_names):
        raise ValueError(
            f"Molecule has {molecule.GetNumAtoms()} atoms; expected {len(atom_names)}"
        )
    output = []
    conformer = molecule.GetConformer()
    for index, atom_name in enumerate(atom_names, start=1):
        point = conformer.GetAtomPosition(index - 1)
        if not all(math.isfinite(value) for value in (point.x, point.y, point.z)):
            raise ValueError(f"Non-finite SDF coordinate at atom {index}")
        formatted_name = f" {atom_name:<3s}" if len(atom_name) < 4 else atom_name
        element = molecule.GetAtomWithIdx(index - 1).GetSymbol()
        output.append(
            f"HETATM{index:5d} {formatted_name} LIG L   1    "
            f"{point.x:8.3f}{point.y:8.3f}{point.z:8.3f}"
            f"  1.00  0.00          {element:>2s}\n"
        )
    output.append("END\n")
    output_path.write_text("".join(output), encoding="utf-8")


def topology_defaults(path: Path):
    """Return normalized GROMACS [ defaults ] nonbonded settings."""
    in_section = False
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            content = line.split(";", 1)[0].strip()
            if not content or content.startswith("#"):
                continue
            if content.startswith("[") and content.endswith("]"):
                in_section = content.strip("[] ").lower() == "defaults"
                continue
            if in_section:
                fields = content.split()
                if len(fields) < 5:
                    raise ValueError(f"Malformed [ defaults ] in {path}")
                return (
                    int(fields[0]),
                    int(fields[1]),
                    fields[2].lower(),
                    float(fields[3]),
                    float(fields[4]),
                )
    raise ValueError(f"No [ defaults ] entry in {path}")


def _triangle_area_squared(molecule, indices):
    conformer = molecule.GetConformer()
    first, second, third = (
        conformer.GetAtomPosition(index) for index in indices
    )
    ab = second - first
    ac = third - first
    cross_x = ab.y * ac.z - ab.z * ac.y
    cross_y = ab.z * ac.x - ab.x * ac.z
    cross_z = ab.x * ac.y - ab.y * ac.x
    return cross_x * cross_x + cross_y * cross_y + cross_z * cross_z


def _fit_anchor_pairs(mapping: AtomMapping, molecule_a):
    if len(mapping.heavy_pairs) < 3:
        raise ValueError("fepgen requires at least three mapped heavy-atom anchors")
    ordered_candidates = [
        pairs
        for pairs in itertools.combinations(sorted(mapping.heavy_pairs), 3)
        if tuple(index_b for _, index_b in pairs)
        == tuple(sorted(index_b for _, index_b in pairs))
    ]
    if not ordered_candidates:
        raise ValueError(
            "No three mapped heavy atoms retain a common topology order for fitting"
        )
    anchors = max(
        ordered_candidates,
        key=lambda pairs: _triangle_area_squared(
            molecule_a, tuple(index_a for index_a, _ in pairs)
        ),
    )
    area_squared = _triangle_area_squared(
        molecule_a, tuple(index_a for index_a, _ in anchors)
    )
    if math.sqrt(area_squared) < 0.1:
        raise ValueError("Mapped heavy atoms do not provide three stable fit anchors")
    return tuple(anchors)


def _mapped_atom_labels(
    mapping: AtomMapping,
    molecule_a,
    count_a: int,
    count_b: int,
):
    if max(count_a, count_b) > 1000:
        raise ValueError("PDB atom naming supports at most 1000 atoms per ligand")
    names_a = [f"A{index:03d}" for index in range(count_a)]
    names_b = [f"B{index:03d}" for index in range(count_b)]
    for common_index, (index_a, index_b) in enumerate(mapping.pairs):
        if common_index > 999:
            raise ValueError("PDB atom naming supports at most 1000 mapped atoms")
        common_name = f"X{common_index:03d}"
        names_a[index_a] = common_name
        names_b[index_b] = common_name
    for index_a, index_b in _fit_anchor_pairs(mapping, molecule_a):
        names_a[index_a] = "CA"
        names_b[index_b] = "CA"
    return tuple(names_a), tuple(names_b)


def prepare_hybrid_ligand(
    sdf_a,
    parameters_a: LigandParameters,
    sdf_b,
    parameters_b: LigandParameters,
    output_dir,
    *,
    fepgen_executable,
    pp_script,
    mcs_timeout: int = 60,
    max_warning: int = 0,
    max_perturbed_heavy_atoms: int = 10,
    allow_charge_change: bool = False,
) -> HybridLigand:
    """Build one A-to-B hybrid topology after validating all atom orders."""
    if parameters_a.top is None or parameters_b.top is None:
        raise ValueError("RBFE preparation requires a complete TOP for each ligand")
    molecule_a = load_single_sdf(sdf_a)
    molecule_b = load_single_sdf(sdf_b)
    charge_a = sum(atom.GetFormalCharge() for atom in molecule_a.GetAtoms())
    charge_b = sum(atom.GetFormalCharge() for atom in molecule_b.GetAtoms())
    if charge_a != charge_b and not allow_charge_change:
        raise ValueError(
            "Charge-changing RBFE edge is disabled by default: "
            f"state A has charge {charge_a:+d} and state B has charge {charge_b:+d}"
        )
    validate_sdf_gro_order(molecule_a, parameters_a.gro)
    validate_sdf_gro_order(molecule_b, parameters_b.gro)
    mapping = find_atom_mapping(
        molecule_a, molecule_b, timeout=mcs_timeout, include_hydrogens=True
    )
    heavy_a = sum(atom.GetAtomicNum() != 1 for atom in molecule_a.GetAtoms())
    heavy_b = sum(atom.GetAtomicNum() != 1 for atom in molecule_b.GetAtoms())
    perturbed_heavy = heavy_a + heavy_b - 2 * len(mapping.heavy_pairs)
    if perturbed_heavy > max_perturbed_heavy_atoms:
        raise ValueError(
            f"RBFE edge changes {perturbed_heavy} heavy atoms "
            f"({heavy_a} -> {heavy_b}, {len(mapping.heavy_pairs)} mapped); "
            f"the limit is {max_perturbed_heavy_atoms}"
        )
    names_a, names_b = _mapped_atom_labels(
        mapping,
        molecule_a,
        molecule_a.GetNumAtoms(),
        molecule_b.GetNumAtoms(),
    )

    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    pp_path = Path(pp_script).expanduser().resolve()
    state_a_pp = output / "state_a_pp.top"
    state_b_pp = output / "state_b_pp.top"
    _preprocess_topology(parameters_a.top, state_a_pp, pp_path)
    _preprocess_topology(parameters_b.top, state_b_pp, pp_path)
    defaults_a = topology_defaults(state_a_pp)
    defaults_b = topology_defaults(state_b_pp)
    if defaults_a != defaults_b:
        raise ValueError(
            "Ligand topologies use different GROMACS [ defaults ] settings: "
            f"{defaults_a} and {defaults_b}"
        )
    state_a_top = output / "state_a.top"
    state_b_top = output / "state_b.top"
    _rewrite_topology_atom_names(state_a_pp, state_a_top, names_a)
    _rewrite_topology_atom_names(state_b_pp, state_b_top, names_b)
    state_a_pdb = output / "state_a.pdb"
    state_b_pdb = output / "state_b.pdb"
    _write_renamed_pdb(molecule_a, state_a_pdb, names_a)
    _write_renamed_pdb(molecule_b, state_b_pdb, names_b)

    executable = shutil.which(str(fepgen_executable))
    if executable is None:
        raise FileNotFoundError(f"fepgen executable not found: {fepgen_executable}")
    topology = output / "fepbase.top"
    structure = output / "fepbase.pdb"
    structure_a = output / "fepbase_A.pdb"
    structure_b = output / "fepbase_B.pdb"
    command = [
        executable,
        "-A", str(state_a_pdb),
        "-B", str(state_b_pdb),
        "-a", str(state_a_top),
        "-b", str(state_b_top),
        "-O", str(structure),
        "--structureOA", str(structure_a),
        "--structureOB", str(structure_b),
        "-o", str(topology),
        "--honor-resnames",
        "--protein",
        "--gen-exclusion",
        "--disable-pairs-error",
        "--max-warning", str(max_warning),
    ]
    subprocess.run(command, cwd=output, check=True)
    for path in (topology, structure, structure_a, structure_b):
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"fepgen did not create {path}")
        _reject_nonfinite_output(path)

    mapping_file = output / "atom_mapping.tsv"
    original_names_a = _gro_atom_names(parameters_a.gro)
    original_names_b = _gro_atom_names(parameters_b.gro)
    mapping_file.write_text(
        "state_a_index\tstate_b_index\tstate_a_name\tstate_b_name\n"
        + "".join(
            f"{index_a + 1}\t{index_b + 1}\t"
            f"{original_names_a[index_a]}\t{original_names_b[index_b]}\n"
            for index_a, index_b in mapping.pairs
        ),
        encoding="utf-8",
    )
    return HybridLigand(
        topology=topology,
        structure=structure,
        structure_a=structure_a,
        structure_b=structure_b,
        mapping_file=mapping_file,
        mapping=mapping,
    )
