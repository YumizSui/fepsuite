#!/usr/bin/env python3
"""Prepare one ligand RBFE edge for the FEP/REST pipeline."""

import argparse
from dataclasses import dataclass
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys

from feprest.tools.combine_ligand import combine_structure, combine_topology
from feprest.tools.ligand_param import (
    LigandParameters,
    parameterize_ligand,
    use_existing_parameters,
)
from rbfe.tools.fepgen_pair import (
    HybridLigand,
    prepare_hybrid_ligand,
    topology_defaults,
)


@dataclass(frozen=True)
class PreparedEdge:
    complex_directory: Path
    solvent_directory: Path
    build_directory: Path
    mapping_file: Path


def _run(command, *, cwd=None, input_text=None):
    print(">> " + " ".join(str(value) for value in command))
    subprocess.run(
        [str(value) for value in command],
        cwd=cwd,
        input=input_text,
        text=input_text is not None,
        check=True,
    )


def _validate_name(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", value):
        raise ValueError(
            "Ligand name must start with a letter and contain only letters, "
            "digits, or underscores"
        )
    return value


def _link_force_field(
    directory: Path,
    force_field: str,
    force_field_directory,
) -> Path:
    source = Path(force_field_directory).expanduser().resolve()
    if not source.is_dir():
        raise FileNotFoundError(f"Force-field directory not found: {source}")
    expected_name = f"{force_field}.ff"
    if source.name != expected_name:
        raise ValueError(
            f"Force-field directory must be named {expected_name!r}, got "
            f"{source.name!r}"
        )
    link = directory / expected_name
    if link.exists() or link.is_symlink():
        if not link.is_dir() or link.resolve() != source:
            raise FileExistsError(f"Conflicting force-field path: {link}")
    else:
        link.symlink_to(source, target_is_directory=True)
    return link


def _strip_protein_input(input_pdb: Path, output_pdb: Path) -> None:
    output = []
    atom_count = 0
    with input_pdb.open(encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("HETATM") or line.startswith("CONECT"):
                continue
            if line.startswith("ATOM  "):
                atom_count += 1
            output.append(line)
    if atom_count == 0:
        raise ValueError(f"No protein ATOM records found in {input_pdb}")
    output_pdb.write_text("".join(output), encoding="utf-8")


def _remove_solvent_and_restraint_includes(input_top: Path, output_top: Path) -> None:
    output = []
    skipping = False
    found_ions = False
    with input_top.open(encoding="utf-8") as handle:
        for line in handle:
            if re.search(r"^\s*#\s*ifdef\s+POSRES", line):
                skipping = True
            if not skipping:
                output.append(line)
            if skipping and re.search(r"ions\.itp", line):
                skipping = False
                found_ions = True
    if not found_ions:
        raise ValueError(
            f"Could not locate the water/ion include block in {input_top}"
        )
    output_top.write_text("".join(output), encoding="utf-8")


def prepare_protein(
    input_pdb,
    output_dir,
    *,
    gmx,
    force_field: str,
    force_field_directory,
    water_model: str,
    fepsuite_root,
) -> tuple[Path, Path]:
    """Create a canonical protein-only structure and topology."""
    source = Path(input_pdb).expanduser().resolve()
    directory = Path(output_dir).expanduser().resolve()
    directory.mkdir(parents=True, exist_ok=True)
    if not source.is_file():
        raise FileNotFoundError(source)
    protein_input = directory / "protein_only.pdb"
    _strip_protein_input(source, protein_input)
    _link_force_field(directory, force_field, force_field_directory)

    _run(
        [
            gmx,
            "pdb2gmx",
            "-f", protein_input.name,
            "-o", "conf.pdb",
            "-p", "topol.top",
            "-water", water_model,
            "-ignh",
            "-ff", force_field,
            "-merge", "all",
        ],
        cwd=directory,
    )
    stripped_top = directory / "topol_solute.top"
    _remove_solvent_and_restraint_includes(directory / "topol.top", stripped_top)
    pp_top = directory / "topol_pp.top"
    root = Path(fepsuite_root).expanduser().resolve()
    _run(
        [sys.executable, root / "feprest/tools/pp.py", "-o", pp_top, stripped_top]
    )
    canonical_top = directory / "topol_can.top"
    _run(
        [
            sys.executable,
            root / "feprest/rest2py/canonicalize_top.py",
            pp_top,
            canonical_top,
        ]
    )
    return directory / "conf.pdb", canonical_top


def _extract_hybrid_itp(hybrid_top: Path, output_itp: Path) -> None:
    lines = hybrid_top.read_text(encoding="utf-8").splitlines(keepends=True)
    output = []
    keep = False
    found_molecule = False
    for line in lines:
        content = line.split(";", 1)[0].strip()
        section = None
        if content.startswith("[") and content.endswith("]"):
            section = content.strip("[] ").lower()
        if section == "atomtypes":
            keep = True
        elif section == "moleculetype":
            keep = True
            found_molecule = True
        elif section in ("system", "molecules"):
            keep = False
        elif section == "defaults":
            keep = False
        if keep:
            output.append(line)
    if not found_molecule:
        raise ValueError(f"No [ moleculetype ] in hybrid topology {hybrid_top}")
    output_itp.write_text("".join(output), encoding="utf-8")


def _moleculetype_name(itp_path: Path) -> str:
    in_section = False
    with itp_path.open(encoding="utf-8") as handle:
        for line in handle:
            content = line.split(";", 1)[0].strip()
            if not content:
                continue
            if content.startswith("[") and content.endswith("]"):
                in_section = content.strip("[] ").lower() == "moleculetype"
                continue
            if in_section:
                return content.split()[0]
    raise ValueError(f"No [ moleculetype ] entry in {itp_path}")


def _pdb_to_gro(input_pdb: Path, output_gro: Path) -> None:
    atoms = []
    with input_pdb.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.startswith(("ATOM  ", "HETATM")):
                continue
            try:
                atoms.append((
                    int(line[22:26]),
                    line[17:20].strip(),
                    line[12:16].strip(),
                    float(line[30:38]) / 10.0,
                    float(line[38:46]) / 10.0,
                    float(line[46:54]) / 10.0,
                ))
            except ValueError as error:
                raise ValueError(f"Invalid PDB atom line in {input_pdb}: {line}") from error
            if not all(math.isfinite(value) for value in atoms[-1][3:]):
                raise ValueError(f"Non-finite PDB coordinate in {input_pdb}: {line}")
    if not atoms:
        raise ValueError(f"No atoms in {input_pdb}")
    output = [f"Converted from {input_pdb.name}\n", f"{len(atoms)}\n"]
    for index, (resid, resname, atom_name, x, y, z) in enumerate(atoms, start=1):
        if len(resname) > 5 or len(atom_name) > 5:
            raise ValueError("PDB names cannot be represented in GRO")
        output.append(
            f"{resid % 100000:5d}{resname:<5s}{atom_name:>5s}"
            f"{index % 100000:5d}{x:8.3f}{y:8.3f}{z:8.3f}\n"
        )
    output.append("  10.00000  10.00000  10.00000\n")
    output_gro.write_text("".join(output), encoding="utf-8")


def _section_block(path: Path, target: str) -> list[str]:
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    output = []
    in_section = False
    for line in lines:
        content = line.split(";", 1)[0].strip()
        section = None
        if content.startswith("[") and content.endswith("]"):
            section = content.strip("[] ").lower()
            if in_section and section != target:
                break
            in_section = section == target
        if in_section:
            output.append(line)
    if not output:
        raise ValueError(f"No [ {target} ] section in {path}")
    return output


def _prepare_solvent_leg(
    hybrid: HybridLigand,
    destination: Path,
    *,
    force_field_directory: Path,
    pp_script: Path,
) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    hybrid_itp = destination / "hybrid_ligand_source.itp"
    _extract_hybrid_itp(hybrid.topology, hybrid_itp)
    ff_nonbonded = force_field_directory / "ffnonbonded.itp"
    if not ff_nonbonded.is_file():
        raise FileNotFoundError(ff_nonbonded)
    ff_nonbonded_pp = destination / "ffnonbonded_pp.itp"
    _run([sys.executable, pp_script, "-o", ff_nonbonded_pp, ff_nonbonded])
    force_field_base = destination / "solvent_force_field.top"
    force_field_base.write_text(
        "".join(_section_block(hybrid.topology, "defaults"))
        + "\n"
        + ff_nonbonded_pp.read_text(encoding="utf-8")
        + "\n[ system ]\nLigand in solvent\n\n[ molecules ]\n",
        encoding="utf-8",
    )
    combine_topology(
        force_field_base,
        hybrid_itp,
        _moleculetype_name(hybrid_itp),
        destination / "fepbase.top",
        included_itp_name="hybrid_ligand.itp",
    )
    for source, name in (
        (hybrid.structure, "fepbase.pdb"),
        (hybrid.structure_a, "fepbase_A.pdb"),
        (hybrid.structure_b, "fepbase_B.pdb"),
    ):
        shutil.copy2(source, destination / name)


def _prepare_complex_leg(
    hybrid: HybridLigand,
    protein_pdb: Path,
    protein_top: Path,
    destination: Path,
) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    hybrid_itp = destination / "hybrid_ligand_source.itp"
    _extract_hybrid_itp(hybrid.topology, hybrid_itp)
    combine_topology(
        protein_top,
        hybrid_itp,
        _moleculetype_name(hybrid_itp),
        destination / "fepbase.top",
        included_itp_name="hybrid_ligand.itp",
    )
    for source, name in (
        (hybrid.structure, "fepbase.pdb"),
        (hybrid.structure_a, "fepbase_A.pdb"),
        (hybrid.structure_b, "fepbase_B.pdb"),
    ):
        ligand_gro = destination / f"{source.stem}.gro"
        _pdb_to_gro(source, ligand_gro)
        combine_structure(protein_pdb, ligand_gro, destination / name)


def solvate_system(
    directory: Path,
    *,
    gmx,
    force_field: str,
    force_field_directory,
    water_model: str,
    box_distance: float,
    ion_concentration: float,
    positive_ion: str,
    negative_ion: str,
) -> None:
    """Solvate and ionize a prepared fepbase topology in place."""
    directory = directory.resolve()
    ff_link = _link_force_field(
        directory, force_field, force_field_directory
    )
    _run(
        [
            gmx, "editconf", "-f", "fepbase.pdb", "-d", box_distance,
            "-bt", "dodecahedron", "-o", "conf_box.pdb",
        ],
        cwd=directory,
    )
    maybe_relative = "./" if ff_link.exists() else ""
    output = []
    inserted = False
    with (directory / "fepbase.top").open(encoding="utf-8") as handle:
        for line in handle:
            if line.split() == ["[", "system", "]"]:
                output.extend([
                    f'#include "{maybe_relative}{force_field}.ff/{water_model}.itp"\n',
                    f'#include "{maybe_relative}{force_field}.ff/ions.itp"\n',
                ])
                inserted = True
            output.append(line)
    if not inserted:
        raise ValueError(f"No [ system ] section in {directory / 'fepbase.top'}")
    (directory / "topol_solvated.top").write_text(
        "".join(output), encoding="utf-8"
    )
    water_box = "tip4p.gro" if water_model in ("tip4p", "tip4pew") else "spc216.gro"
    _run(
        [
            gmx, "solvate", "-cp", "conf_box.pdb", "-p", "topol_solvated.top",
            "-cs", water_box, "-o", "conf_solvated.pdb",
        ],
        cwd=directory,
    )
    (directory / "dummy.mdp").write_text("", encoding="utf-8")
    _run(
        [
            gmx, "grompp", "-f", "dummy.mdp", "-p", "topol_solvated.top",
            "-c", "conf_solvated.pdb", "-po", "dummy_out.mdp",
            "-o", "topol_solvated.tpr", "-maxwarn", "1",
        ],
        cwd=directory,
    )
    shutil.copy2(
        directory / "topol_solvated.top", directory / "topol_ionized.top"
    )
    _run(
        [
            gmx, "genion", "-s", "topol_solvated.tpr",
            "-o", "conf_ionized.pdb", "-p", "topol_ionized.top",
            "-pname", positive_ion, "-nname", negative_ion,
            "-conc", ion_concentration, "-neutral",
        ],
        cwd=directory,
        input_text="SOL\n",
    )


def prepare_edge(
    name_a: str,
    sdf_a,
    parameters_a: LigandParameters,
    name_b: str,
    sdf_b,
    parameters_b: LigandParameters,
    protein_pdb,
    output_root,
    *,
    gmx,
    fepgen,
    force_field: str,
    force_field_directory=None,
    water_model: str,
    fepsuite_root,
    complex_box_distance: float = 0.5,
    solvent_box_distance: float = 1.2,
    ion_concentration: float = 0.15,
    positive_ion: str = "NA",
    negative_ion: str = "CL",
    mcs_timeout: int = 60,
    max_perturbed_heavy_atoms: int = 10,
    allow_charge_change: bool = False,
) -> PreparedEdge:
    root = Path(output_root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    name_a = _validate_name(name_a)
    name_b = _validate_name(name_b)
    if name_a == name_b:
        raise ValueError("Ligand names must differ")
    if mcs_timeout <= 0:
        raise ValueError("MCS timeout must be positive")
    if max_perturbed_heavy_atoms < 0:
        raise ValueError("Maximum perturbed heavy-atom count cannot be negative")
    if complex_box_distance <= 0 or solvent_box_distance <= 0:
        raise ValueError("Box distances must be positive")
    if ion_concentration < 0:
        raise ValueError("Ion concentration cannot be negative")
    edge_name = f"{name_a}_to_{name_b}"
    build = root / ".rbfe_build" / edge_name
    complex_directory = root / edge_name
    solvent_directory = root / f"{edge_name}_solvent"
    for path in (build, complex_directory, solvent_directory):
        if path.exists() or path.is_symlink():
            raise FileExistsError(
                f"Refusing to overwrite an existing RBFE output: {path}"
            )
    suite_root = Path(fepsuite_root).expanduser().resolve()
    ff_directory = (
        Path(force_field_directory).expanduser().resolve()
        if force_field_directory is not None
        else suite_root / "forcefields" / f"{force_field}.ff"
    )
    hybrid = prepare_hybrid_ligand(
        sdf_a,
        parameters_a,
        sdf_b,
        parameters_b,
        build / "hybrid",
        fepgen_executable=fepgen,
        pp_script=suite_root / "feprest/tools/pp.py",
        mcs_timeout=mcs_timeout,
        max_perturbed_heavy_atoms=max_perturbed_heavy_atoms,
        allow_charge_change=allow_charge_change,
    )
    force_field_top = ff_directory / "forcefield.itp"
    if topology_defaults(hybrid.topology) != topology_defaults(force_field_top):
        raise ValueError(
            "Ligand and protein force fields use incompatible GROMACS "
            "[ defaults ] settings"
        )
    protein_structure, protein_topology = prepare_protein(
        protein_pdb,
        build / "protein",
        gmx=gmx,
        force_field=force_field,
        force_field_directory=ff_directory,
        water_model=water_model,
        fepsuite_root=fepsuite_root,
    )
    _prepare_complex_leg(
        hybrid, protein_structure, protein_topology, complex_directory
    )
    _prepare_solvent_leg(
        hybrid,
        solvent_directory,
        force_field_directory=ff_directory,
        pp_script=suite_root / "feprest/tools/pp.py",
    )
    for directory, distance in (
        (complex_directory, complex_box_distance),
        (solvent_directory, solvent_box_distance),
    ):
        solvate_system(
            directory,
            gmx=gmx,
            force_field=force_field,
            force_field_directory=ff_directory,
            water_model=water_model,
            box_distance=distance,
            ion_concentration=ion_concentration,
            positive_ion=positive_ion,
            negative_ion=negative_ion,
        )
    edge_file = root / f"{edge_name}.tsv"
    edge_file.write_text(
        "ligand_a\tligand_b\tcomplex_directory\tsolvent_directory\n"
        f"{name_a}\t{name_b}\t{complex_directory.name}\t"
        f"{solvent_directory.name}\n",
        encoding="utf-8",
    )
    return PreparedEdge(
        complex_directory=complex_directory,
        solvent_directory=solvent_directory,
        build_directory=build,
        mapping_file=hybrid.mapping_file,
    )


def _ligand_parameters(args, state: str) -> LigandParameters:
    itp = getattr(args, f"ligand_{state}_itp")
    gro = getattr(args, f"ligand_{state}_gro")
    top = getattr(args, f"ligand_{state}_top")
    sdf = getattr(args, f"ligand_{state}_sdf")
    name = getattr(args, f"name_{state}")
    supplied = (itp, gro, top)
    if any(supplied):
        if not all(supplied):
            raise ValueError(
                f"--ligand-{state}-itp, --ligand-{state}-gro, and "
                f"--ligand-{state}-top must be supplied together"
            )
        return use_existing_parameters(itp, gro, top_path=top)
    return parameterize_ligand(
        sdf,
        Path(args.output) / "ligand_parameters" / name,
        acpype_executable=args.acpype,
        net_charge=getattr(args, f"charge_{state}"),
        basename=name,
        atom_type=args.atom_type,
        charge_method=args.charge_method,
    )


def argparse_options(argv=None):
    parser = argparse.ArgumentParser(
        description="Prepare one validated ligand RBFE edge"
    )
    parser.add_argument("--protein", required=True, help="Protein PDB")
    parser.add_argument("--ligand-a-sdf", required=True)
    parser.add_argument("--ligand-b-sdf", required=True)
    parser.add_argument("--name-a", required=True)
    parser.add_argument("--name-b", required=True)
    for state in ("a", "b"):
        parser.add_argument(f"--ligand-{state}-itp")
        parser.add_argument(f"--ligand-{state}-gro")
        parser.add_argument(f"--ligand-{state}-top")
        parser.add_argument(f"--charge-{state}", type=int)
    parser.add_argument("--gmx", required=True)
    parser.add_argument("--fepgen", required=True)
    parser.add_argument("--ff", required=True)
    parser.add_argument(
        "--ff-dir",
        help="Force-field .ff directory (default: FEPSUITE/forcefields/FF.ff)",
    )
    parser.add_argument("--water-model", default="tip3p")
    parser.add_argument("--fepsuite", default=str(Path(__file__).resolve().parents[2]))
    parser.add_argument("--output", default="rbfe_run")
    parser.add_argument("--complex-box-distance", type=float, default=0.5)
    parser.add_argument("--solvent-box-distance", type=float, default=1.2)
    parser.add_argument("--ion", type=float, default=0.15)
    parser.add_argument("--ion-positive", default="NA")
    parser.add_argument("--ion-negative", default="CL")
    parser.add_argument("--mcs-timeout", type=int, default=60)
    parser.add_argument("--max-perturbed-heavy-atoms", type=int, default=10)
    parser.add_argument(
        "--allow-charge-change",
        action="store_true",
        help="Allow a net-charge-changing edge (disabled by default)",
    )
    parser.add_argument("--acpype", default="acpype")
    parser.add_argument(
        "--atom-type", choices=("gaff", "gaff2", "amber", "amber2"),
        default="gaff2",
    )
    parser.add_argument(
        "--charge-method", choices=("bcc", "gas", "user"), default="bcc"
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = argparse_options(argv)
    parameters_a = _ligand_parameters(args, "a")
    parameters_b = _ligand_parameters(args, "b")
    edge = prepare_edge(
        args.name_a,
        args.ligand_a_sdf,
        parameters_a,
        args.name_b,
        args.ligand_b_sdf,
        parameters_b,
        args.protein,
        args.output,
        gmx=args.gmx,
        fepgen=args.fepgen,
        force_field=args.ff,
        force_field_directory=args.ff_dir,
        water_model=args.water_model,
        fepsuite_root=args.fepsuite,
        complex_box_distance=args.complex_box_distance,
        solvent_box_distance=args.solvent_box_distance,
        ion_concentration=args.ion,
        positive_ion=args.ion_positive,
        negative_ion=args.ion_negative,
        mcs_timeout=args.mcs_timeout,
        max_perturbed_heavy_atoms=args.max_perturbed_heavy_atoms,
        allow_charge_change=args.allow_charge_change,
    )
    print(f"Prepared complex leg: {edge.complex_directory}")
    print(f"Prepared solvent leg: {edge.solvent_directory}")
    print(f"Atom mapping: {edge.mapping_file}")


if __name__ == "__main__":
    main()
