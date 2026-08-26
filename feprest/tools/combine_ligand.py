#!/usr/bin/env python3
"""Combine a protein FEP system with a non-mutating ligand."""

from pathlib import Path


SOLVENT_MOLECULES = {
    "SOL", "HOH", "WAT", "TIP3", "TIP4P", "NA", "CL", "K", "Na", "Cl",
    "SOD", "CLA", "SOL2pos", "SOL2neg",
}


def _section_name(line):
    content = line.split(";", 1)[0].strip()
    if content.startswith("[") and content.endswith("]"):
        return content.strip("[] ").lower()
    return None


def _section_lines(lines, target):
    collected = []
    in_section = False
    for line in lines:
        section = _section_name(line)
        if section is not None:
            if in_section:
                break
            in_section = section == target
            continue
        if in_section and line.split(";", 1)[0].strip():
            collected.append(line)
    return collected


def _split_itp_atomtypes(itp_path):
    lines = Path(itp_path).read_text(encoding="utf-8").splitlines(keepends=True)
    atomtypes = []
    body = []
    in_atomtypes = False
    for line in lines:
        section = _section_name(line)
        if section is not None:
            in_atomtypes = section == "atomtypes"
            if in_atomtypes:
                continue
        if in_atomtypes:
            if line.split(";", 1)[0].strip():
                atomtypes.append(line)
            continue
        body.append(line)
    return atomtypes, body


def _atomtype_map(lines):
    mapping = {}
    for line in lines:
        content = line.split(";", 1)[0].strip()
        if not content or content.startswith("#"):
            continue
        fields = content.split()
        name = fields[0]
        signature = tuple(fields[1:])
        if name in mapping and mapping[name] != signature:
            raise ValueError(f"Conflicting definitions for atom type {name!r}")
        mapping[name] = signature
    return mapping


def _merge_atomtypes(protein_lines, ligand_lines):
    existing_lines = _section_lines(protein_lines, "atomtypes")
    existing = _atomtype_map(existing_lines)
    incoming = _atomtype_map(ligand_lines)
    new_names = []
    for name, signature in incoming.items():
        if name in existing:
            if existing[name] != signature:
                raise ValueError(
                    f"Ligand atom type {name!r} conflicts with the protein topology"
                )
        else:
            new_names.append(name)
    merged = []
    seen = set()
    for line in ligand_lines:
        content = line.split(";", 1)[0].strip()
        if not content or content.startswith("#"):
            continue
        name = content.split()[0]
        if name in new_names and name not in seen:
            merged.append(line)
            seen.add(name)
    return merged


def _insert_atomtypes(lines, atomtype_lines):
    if not atomtype_lines:
        return lines
    atomtypes_start = next(
        (index for index, line in enumerate(lines) if _section_name(line) == "atomtypes"),
        None,
    )
    if atomtypes_start is not None:
        atomtypes_end = next(
            (
                index
                for index in range(atomtypes_start + 1, len(lines))
                if _section_name(lines[index]) is not None
            ),
            len(lines),
        )
        return lines[:atomtypes_end] + atomtype_lines + ["\n"] + lines[atomtypes_end:]

    first_molecule = next(
        (index for index, line in enumerate(lines) if _section_name(line) == "moleculetype"),
        None,
    )
    if first_molecule is None:
        raise ValueError("Protein topology has no [ moleculetype ] section")
    block = ["[ atomtypes ]\n", *atomtype_lines, "\n"]
    return lines[:first_molecule] + block + lines[first_molecule:]


def _insert_include(lines, include_name):
    if any(
        line.lstrip().startswith("#include") and include_name in line
        for line in lines
    ):
        raise ValueError(f"Topology already includes {include_name}")
    system_index = next(
        (index for index, line in enumerate(lines) if _section_name(line) == "system"),
        None,
    )
    if system_index is None:
        raise ValueError("Protein topology has no [ system ] section")
    include = [f'; Include ligand topology\n#include "{include_name}"\n\n']
    return lines[:system_index] + include + lines[system_index:]


def _insert_molecule(lines, molecule_name):
    molecules_start = next(
        (index for index, line in enumerate(lines) if _section_name(line) == "molecules"),
        None,
    )
    if molecules_start is None:
        raise ValueError("Protein topology has no [ molecules ] section")
    molecules_end = next(
        (
            index
            for index in range(molecules_start + 1, len(lines))
            if _section_name(lines[index]) is not None
        ),
        len(lines),
    )
    insertion = molecules_end
    for index in range(molecules_start + 1, molecules_end):
        content = lines[index].split(";", 1)[0].strip()
        if not content or content.startswith("#"):
            continue
        fields = content.split()
        if fields[0] == molecule_name:
            raise ValueError(f"Topology already contains ligand {molecule_name!r}")
        if fields[0] in SOLVENT_MOLECULES:
            insertion = index
            break
    return lines[:insertion] + [f"{molecule_name:<20s} 1\n"] + lines[insertion:]


def combine_topology(
    protein_top,
    ligand_itp,
    molecule_name,
    output_top,
    *,
    ligand_top=None,
    included_itp_name=None,
):
    """Add ligand parameters and one molecule to a protein topology."""
    protein_path = Path(protein_top).resolve()
    ligand_path = Path(ligand_itp).resolve()
    output_path = Path(output_top).resolve()
    if not protein_path.is_file():
        raise FileNotFoundError(protein_path)
    if not ligand_path.is_file():
        raise FileNotFoundError(ligand_path)

    itp_atomtypes, itp_body = _split_itp_atomtypes(ligand_path)
    atomtype_lines = list(itp_atomtypes)
    if ligand_top is not None:
        top_path = Path(ligand_top).resolve()
        if not top_path.is_file():
            raise FileNotFoundError(top_path)
        top_lines = top_path.read_text(encoding="utf-8").splitlines(keepends=True)
        atomtype_lines.extend(_section_lines(top_lines, "atomtypes"))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    include_name = included_itp_name or ligand_path.name
    included_path = output_path.parent / include_name
    if included_path.resolve() == ligand_path:
        include_name = f"{ligand_path.stem}_included{ligand_path.suffix}"
        included_path = output_path.parent / include_name

    protein_lines = protein_path.read_text(encoding="utf-8").splitlines(keepends=True)
    new_atomtypes = _merge_atomtypes(protein_lines, atomtype_lines)
    combined = _insert_atomtypes(protein_lines, new_atomtypes)
    combined = _insert_include(combined, include_name)
    combined = _insert_molecule(combined, molecule_name)

    included_path.write_text("".join(itp_body), encoding="utf-8")
    output_path.write_text("".join(combined), encoding="utf-8")
    return included_path


def _gro_atoms(gro_path):
    path = Path(gro_path)
    with path.open(encoding="utf-8") as handle:
        handle.readline()
        try:
            atom_count = int(handle.readline().strip())
        except ValueError as error:
            raise ValueError(f"Invalid GRO atom count in {path}") from error
        atom_lines = [handle.readline() for _ in range(atom_count)]
        box_line = handle.readline()
    if any(not line for line in atom_lines) or not box_line:
        raise ValueError(f"Truncated GRO file: {path}")
    return atom_lines


def _gro_atom_to_pdb(line, serial):
    residue_number = int(line[0:5])
    residue_name = line[5:10].strip()
    atom_name = line[10:15].strip()
    if not residue_name or len(residue_name) > 3:
        raise ValueError(
            f"Ligand GRO residue name {residue_name!r} cannot be represented in PDB"
        )
    if not atom_name or len(atom_name) > 4:
        raise ValueError(
            f"Ligand GRO atom name {atom_name!r} cannot be represented in PDB"
        )
    x = float(line[20:28]) * 10.0
    y = float(line[28:36]) * 10.0
    z = float(line[36:44]) * 10.0
    formatted_name = f" {atom_name:<3s}" if len(atom_name) < 4 else atom_name[:4]
    return (
        f"HETATM{serial:5d} {formatted_name} {residue_name:>3s} L"
        f"{residue_number:4d}    {x:8.3f}{y:8.3f}{z:8.3f}"
        "  1.00  0.00\n"
    )


def _renumber_pdb_atom(line, serial):
    if serial > 99999:
        raise ValueError("Combined structure exceeds the PDB atom serial limit")
    return f"{line[:6]}{serial:5d}{line[11:]}"


def combine_structure(protein_pdb, ligand_gro, output_pdb):
    """Insert ligand coordinates before solvent and renumber all atoms."""
    protein_path = Path(protein_pdb).resolve()
    output_path = Path(output_pdb).resolve()
    if not protein_path.is_file():
        raise FileNotFoundError(protein_path)
    protein_atoms = [
        line
        for line in protein_path.read_text(encoding="utf-8").splitlines(keepends=True)
        if line.startswith(("ATOM  ", "HETATM"))
    ]
    before_solvent = []
    solvent = []
    found_solvent = False
    for line in protein_atoms:
        residue_name = line[17:20].strip()
        if residue_name in SOLVENT_MOLECULES:
            found_solvent = True
        (solvent if found_solvent else before_solvent).append(line)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    serial = 0
    output_lines = []
    for line in before_solvent:
        serial += 1
        output_lines.append(_renumber_pdb_atom(line, serial))
    for line in _gro_atoms(ligand_gro):
        serial += 1
        output_lines.append(_gro_atom_to_pdb(line, serial))
    for line in solvent:
        serial += 1
        output_lines.append(_renumber_pdb_atom(line, serial))
    output_lines.append("END\n")
    output_path.write_text("".join(output_lines), encoding="utf-8")
