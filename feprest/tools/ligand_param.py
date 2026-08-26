#!/usr/bin/env python3
"""Ligand parameterization helpers for protein--ligand mutation FEP.

The ACPYPE invocation is adapted from PyAutoFEP's ``mol_util.py``.
PyAutoFEP is Copyright 2019 Luan Carvalho Martins and distributed under
GPL-2.0-or-later. FEPsuite is distributed under GPL-3.0.
"""

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from typing import Optional


ALLOWED_ATOM_TYPES = {"gaff", "gaff2", "amber", "amber2"}
ALLOWED_CHARGE_METHODS = {"bcc", "gas", "user"}


@dataclass(frozen=True)
class LigandParameters:
    itp: Path
    gro: Path
    molecule_name: str
    top: Optional[Path] = None
    posre: Optional[Path] = None


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_basename(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", value):
        raise ValueError(
            "Ligand basename must start with a letter and contain only "
            "letters, digits, or underscores"
        )
    return value


def _extract_moleculetype_name(itp_path: Path) -> str:
    in_section = False
    with itp_path.open(encoding="utf-8") as handle:
        for line in handle:
            content = line.split(";", 1)[0].strip()
            if not content:
                continue
            if content.startswith("["):
                section = content.strip("[] ").lower()
                in_section = section == "moleculetype"
                continue
            if in_section:
                return content.split()[0]
    raise ValueError(f"No [ moleculetype ] entry in {itp_path}")


def _itp_atom_names(itp_path: Path):
    names = []
    in_atoms = False
    with itp_path.open(encoding="utf-8") as handle:
        for line in handle:
            content = line.split(";", 1)[0].strip()
            if not content:
                continue
            if content.startswith("["):
                section = content.strip("[] ").lower()
                if in_atoms and section != "atoms":
                    break
                in_atoms = section == "atoms"
                continue
            if in_atoms:
                fields = content.split()
                if len(fields) < 5:
                    raise ValueError(f"Malformed [ atoms ] line in {itp_path}: {line.rstrip()}")
                names.append(fields[4])
    if not names:
        raise ValueError(f"No atoms found in {itp_path}")
    return names


def _gro_atom_names(gro_path: Path):
    with gro_path.open(encoding="utf-8") as handle:
        title = handle.readline()
        if not title:
            raise ValueError(f"Empty GRO file: {gro_path}")
        try:
            atom_count = int(handle.readline().strip())
        except ValueError as error:
            raise ValueError(f"Invalid GRO atom count in {gro_path}") from error
        lines = [handle.readline() for _ in range(atom_count)]
        box_line = handle.readline()
    if len(lines) != atom_count or any(not line for line in lines):
        raise ValueError(f"Truncated GRO coordinates in {gro_path}")
    try:
        box_values = [float(value) for value in box_line.split()]
    except ValueError as error:
        raise ValueError(f"Invalid GRO box in {gro_path}") from error
    if len(box_values) not in (3, 9):
        raise ValueError(f"Invalid GRO box in {gro_path}")
    return [line[10:15].strip() for line in lines]


def _existing_outputs(paths: LigandParameters) -> LigandParameters:
    posre = paths.posre if paths.posre is not None and paths.posre.is_file() else None
    return LigandParameters(
        itp=paths.itp,
        gro=paths.gro,
        molecule_name=paths.molecule_name,
        top=paths.top,
        posre=posre,
    )


def validate_ligand_files(itp_path: Path, gro_path: Path) -> None:
    """Require identical atom counts and atom-name order in ITP and GRO."""
    itp_names = _itp_atom_names(itp_path)
    gro_names = _gro_atom_names(gro_path)
    if itp_names != gro_names:
        mismatch = next(
            (
                index
                for index, pair in enumerate(zip(itp_names, gro_names), start=1)
                if pair[0] != pair[1]
            ),
            min(len(itp_names), len(gro_names)) + 1,
        )
        raise ValueError(
            "Ligand ITP/GRO atom order mismatch at atom "
            f"{mismatch}: {len(itp_names)} topology atoms and "
            f"{len(gro_names)} coordinate atoms"
        )


def _formal_charge_from_sdf(sdf_path: Path) -> int:
    try:
        from rdkit import Chem
    except ImportError as error:
        raise RuntimeError(
            "RDKit is required to infer ligand charge; specify --ligand-charge"
        ) from error
    supplier = Chem.SDMolSupplier(str(sdf_path), removeHs=False)
    molecule = next((molecule for molecule in supplier if molecule is not None), None)
    if molecule is None:
        raise ValueError(f"Could not read a molecule from {sdf_path}")
    return int(Chem.GetFormalCharge(molecule))


def use_existing_parameters(
    itp_path,
    gro_path,
    *,
    top_path=None,
    molecule_name=None,
) -> LigandParameters:
    itp = Path(itp_path).expanduser().resolve()
    gro = Path(gro_path).expanduser().resolve()
    top = Path(top_path).expanduser().resolve() if top_path else None
    for path in (itp, gro):
        if not path.is_file():
            raise FileNotFoundError(path)
    if top is not None and not top.is_file():
        raise FileNotFoundError(top)
    parsed_name = _extract_moleculetype_name(itp)
    if molecule_name is not None and molecule_name != parsed_name:
        raise ValueError(
            f"Requested ligand name {molecule_name!r} does not match "
            f"ITP moleculetype {parsed_name!r}"
        )
    validate_ligand_files(itp, gro)
    return LigandParameters(itp=itp, gro=gro, top=top, molecule_name=parsed_name)


def parameterize_ligand(
    sdf_path,
    output_dir,
    *,
    acpype_executable="acpype",
    atom_type="gaff2",
    charge_method="bcc",
    net_charge=None,
    basename=None,
    timeout=None,
) -> LigandParameters:
    sdf = Path(sdf_path).expanduser().resolve()
    output = Path(output_dir).expanduser().resolve()
    if not sdf.is_file():
        raise FileNotFoundError(sdf)
    if atom_type not in ALLOWED_ATOM_TYPES:
        raise ValueError(f"Unsupported ACPYPE atom type: {atom_type}")
    if charge_method not in ALLOWED_CHARGE_METHODS:
        raise ValueError(f"Unsupported ACPYPE charge method: {charge_method}")
    name = _validate_basename(basename or sdf.stem)
    charge = _formal_charge_from_sdf(sdf) if net_charge is None else int(net_charge)
    output.mkdir(parents=True, exist_ok=True)

    paths = LigandParameters(
        itp=output / f"{name}_GMX.itp",
        gro=output / f"{name}_GMX.gro",
        top=output / f"{name}_GMX.top",
        posre=output / f"posre_{name}.itp",
        molecule_name=name,
    )
    manifest_path = output / "ligand_params.json"
    manifest = {
        "source_sha256": _file_sha256(sdf),
        "basename": name,
        "net_charge": charge,
        "atom_type": atom_type,
        "charge_method": charge_method,
    }
    if manifest_path.is_file():
        try:
            cached_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            cached_manifest = None
        if cached_manifest == manifest and all(
            path is not None and path.is_file()
            for path in (paths.itp, paths.gro, paths.top)
        ):
            validate_ligand_files(paths.itp, paths.gro)
            return _existing_outputs(paths)

    executable = shutil.which(str(acpype_executable))
    if executable is None:
        raise FileNotFoundError(f"ACPYPE executable not found: {acpype_executable}")
    command = [
        executable,
        "-i",
        sdf.name,
        "-n",
        str(charge),
        "-o",
        "gmx",
        "-a",
        atom_type,
        "-c",
        charge_method,
        "-b",
        name,
    ]
    environment = os.environ.copy()
    environment["OMP_NUM_THREADS"] = "1"
    executable_directory = str(Path(executable).resolve().parent)
    environment["PATH"] = executable_directory + os.pathsep + environment.get("PATH", "")
    with tempfile.TemporaryDirectory(prefix="fepsuite-acpype-") as tmpdir:
        temporary = Path(tmpdir)
        shutil.copy2(sdf, temporary / sdf.name)
        result = subprocess.run(
            command,
            cwd=temporary,
            env=environment,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"ACPYPE failed with exit code {result.returncode}\n"
                f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
            )
        acpype_output = temporary / f"{name}.acpype"
        sources = {
            "itp": acpype_output / paths.itp.name,
            "gro": acpype_output / paths.gro.name,
            "top": acpype_output / paths.top.name,
            "posre": acpype_output / paths.posre.name,
        }
        for required in ("itp", "gro", "top"):
            if not sources[required].is_file():
                raise RuntimeError(f"ACPYPE did not create {sources[required].name}")
        for key, source in sources.items():
            destination = getattr(paths, key)
            if source.is_file() and destination is not None:
                shutil.copy2(source, destination)

    validate_ligand_files(paths.itp, paths.gro)
    parsed_name = _extract_moleculetype_name(paths.itp)
    if parsed_name != name:
        raise ValueError(
            f"ACPYPE moleculetype {parsed_name!r} differs from basename {name!r}"
        )
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return _existing_outputs(paths)
