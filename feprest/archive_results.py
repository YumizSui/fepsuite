#!/usr/bin/env python3
"""Create and verify lossless archives of completed FEP/REST results."""

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import tarfile
import tempfile
from typing import Iterable, Tuple


MANIFEST_NAME = "FEPSUITE_MANIFEST.json"
ROOT_REQUIRED = (
    "bar1.log",
    "conf_ionized.pdb",
    "topol_ionized.top",
    "fepbase.pdb",
    "fepbase.top",
)
ENDPOINT_REQUIRED = ("fepbase_A.pdb", "fepbase_B.pdb")
ROOT_OPTIONAL = (
    "done_step.txt",
    "para_conf.zsh",
    "jobid.txt",
    "fep_pp.top",
    "fep_underlined.top",
    "fep_underlined_neut.top",
    "for_rest.ndx",
)
PRODRUN_OPTIONAL = (
    "stateA.xtc",
    "stateB.xtc",
    "fepbase_A.ndx",
    "fepbase_B.ndx",
    "replica_index.xvg",
)
REP_DIRECTORY = re.compile(r"rep([0-9]+)$")


@dataclass(frozen=True)
class ArchivePlan:
    target: Path
    files: Tuple[Path, ...]
    prune_paths: Tuple[Path, ...]
    dG_kcal: float
    dG_error_kcal: float
    replica_count: int
    completion_stage: int

    @property
    def total_bytes(self) -> int:
        return sum((self.target / path).stat().st_size for path in self.files)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_bar_result(path: Path) -> tuple[float, float]:
    """Read the last finite ``BAR value error`` record in a log."""
    if not path.is_file():
        raise FileNotFoundError(path)
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    for line in reversed(lines):
        fields = line.split()
        if len(fields) != 3 or fields[0] != "BAR":
            continue
        try:
            value, error = float(fields[1]), float(fields[2])
        except ValueError:
            continue
        if math.isfinite(value) and math.isfinite(error) and error >= 0:
            return value, error
    raise ValueError(f"No finite 'BAR value error' record in {path}")


def completed_stage(path: Path) -> int:
    if not path.is_file():
        raise FileNotFoundError(path)
    stages = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        first = line.split(",", 1)[0].strip()
        try:
            stages.append(int(first))
        except ValueError:
            continue
    if not stages:
        raise ValueError(f"No completed pipeline stage in {path}")
    return max(stages)


def _has_deltae_record(path: Path) -> bool:
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if not line or line[0] in "#@":
                continue
            fields = line.split()
            if len(fields) < 5 or len(fields) % 2 == 0:
                continue
            try:
                timestamp = float(fields[0])
                values = [
                    (int(fields[index]), float(fields[index + 1]))
                    for index in range(1, len(fields), 2)
                ]
            except ValueError:
                continue
            if math.isfinite(timestamp) and all(
                math.isfinite(energy) for _state, energy in values
            ):
                return True
    return False


def _relative_path(value: str) -> Path:
    path = Path(value)
    if path.is_absolute() or not path.parts or any(
        part in ("", ".", "..") for part in path.parts
    ):
        raise ValueError(f"Path must be a non-empty relative path: {value!r}")
    return path


def _files_below(target: Path, relative: Path) -> Iterable[Path]:
    source = target / relative
    if not source.exists() and not source.is_symlink():
        raise FileNotFoundError(source)
    if source.is_symlink():
        raise ValueError(f"Refusing to archive or prune a symlink: {source}")
    resolved = source.resolve()
    if target != resolved and target not in resolved.parents:
        raise ValueError(f"Path escapes the calculation directory: {relative}")
    if source.is_file():
        yield relative
        return
    if not source.is_dir():
        raise ValueError(f"Unsupported filesystem entry: {source}")
    for candidate in sorted(source.rglob("*")):
        candidate_relative = candidate.relative_to(target)
        if candidate.is_symlink():
            raise ValueError(
                f"Refusing to archive or prune a symlink: {candidate_relative}"
            )
        if candidate.is_file():
            yield candidate_relative
        elif not candidate.is_dir():
            raise ValueError(f"Unsupported filesystem entry: {candidate_relative}")


def build_plan(
    directory,
    *,
    reference: bool = False,
    prune_paths: Iterable[str] = (),
    minimum_stage: int = 8,
) -> ArchivePlan:
    if minimum_stage < 1:
        raise ValueError("Minimum completion stage must be at least 1")
    supplied = Path(directory).expanduser()
    if supplied.is_symlink():
        raise ValueError(f"Calculation directory cannot be a symlink: {supplied}")
    target = supplied.resolve()
    if not target.is_dir():
        raise FileNotFoundError(target)

    required = list(ROOT_REQUIRED)
    if not reference:
        required.extend(ENDPOINT_REQUIRED)
    selected = set()
    for name in required:
        path = target / name
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Required completed-result file is missing or empty: {path}")
        selected.add(Path(name))
    dG, dG_error = parse_bar_result(target / "bar1.log")
    stage = completed_stage(target / "done_step.txt")
    if stage < minimum_stage:
        raise ValueError(
            f"Calculation reached stage {stage}, below required stage {minimum_stage}"
        )

    prodrun = target / "prodrun"
    if not prodrun.is_dir():
        raise ValueError(f"Production directory not found: {prodrun}")
    replicas = []
    for candidate in prodrun.iterdir():
        match = REP_DIRECTORY.fullmatch(candidate.name)
        if match:
            if candidate.is_symlink() or not candidate.is_dir():
                raise ValueError(f"Replica entry is not a real directory: {candidate}")
            replicas.append((int(match.group(1)), candidate))
    replicas.sort()
    if not replicas:
        raise ValueError(f"No replica directories found in {prodrun}")
    indices = [index for index, _ in replicas]
    if indices != list(range(len(indices))):
        raise ValueError(f"Replica directories are not contiguous from rep0: {indices}")
    for _index, replica in replicas:
        deltae = replica / "deltae.xvg"
        if not deltae.is_file() or deltae.stat().st_size == 0:
            raise ValueError(f"Missing or empty replica energy file: {deltae}")
        if not _has_deltae_record(deltae):
            raise ValueError(f"No valid energy record in replica file: {deltae}")
        selected.add(deltae.relative_to(target))

    for name in ROOT_OPTIONAL:
        if (target / name).is_file():
            selected.add(Path(name))
    for name in PRODRUN_OPTIONAL:
        if (prodrun / name).is_file():
            selected.add(Path("prodrun") / name)
    bar_directory = target / "bar"
    if bar_directory.is_dir() and not bar_directory.is_symlink():
        selected.update(_files_below(target, Path("bar")))

    normalized_prune = tuple(_relative_path(value) for value in prune_paths)
    if len(set(normalized_prune)) != len(normalized_prune):
        raise ValueError("Duplicate --prune paths are not allowed")
    for relative in normalized_prune:
        selected.update(_files_below(target, relative))

    for relative in selected:
        path = target / relative
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Archive member is not a regular file: {path}")
    return ArchivePlan(
        target=target,
        files=tuple(sorted(selected, key=lambda path: path.as_posix())),
        prune_paths=normalized_prune,
        dG_kcal=dG,
        dG_error_kcal=dG_error,
        replica_count=len(replicas),
        completion_stage=stage,
    )


def _manifest(plan: ArchivePlan) -> dict:
    records = []
    for relative in plan.files:
        source = plan.target / relative
        stat = source.stat()
        records.append({
            "path": relative.as_posix(),
            "size": stat.st_size,
            "sha256": _sha256_file(source),
        })
    return {
        "format": "fepsuite-results-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_directory": str(plan.target),
        "calculation_name": plan.target.name,
        "replica_count": plan.replica_count,
        "completion_stage": plan.completion_stage,
        "bar": {
            "dG_kcal_per_mol": plan.dG_kcal,
            "error_kcal_per_mol": plan.dG_error_kcal,
        },
        "prune_paths": [path.as_posix() for path in plan.prune_paths],
        "files": records,
    }


def verify_archive(archive_path) -> dict:
    archive = Path(archive_path).expanduser().resolve()
    if not archive.is_file():
        raise FileNotFoundError(archive)
    with tarfile.open(archive, "r:*") as handle:
        members = handle.getmembers()
        names = [member.name for member in members]
        if len(names) != len(set(names)):
            raise ValueError("Archive contains duplicate member names")
        manifest_members = [
            member for member in members if member.name.endswith("/" + MANIFEST_NAME)
        ]
        if len(manifest_members) != 1:
            raise ValueError(f"Archive must contain exactly one {MANIFEST_NAME}")
        manifest_file = handle.extractfile(manifest_members[0])
        if manifest_file is None:
            raise ValueError("Manifest is not a regular archive member")
        manifest = json.load(manifest_file)
        if manifest.get("format") != "fepsuite-results-v1":
            raise ValueError("Unsupported FEPsuite archive format")
        prefix = manifest_members[0].name.rsplit("/", 1)[0]
        records = manifest.get("files")
        if not isinstance(records, list):
            raise ValueError("Manifest files entry is invalid")
        expected_names = {f"{prefix}/{record['path']}" for record in records}
        expected_names.add(manifest_members[0].name)
        if set(names) != expected_names:
            raise ValueError("Archive members do not match the manifest")
        for record in records:
            relative = _relative_path(record["path"])
            member = handle.getmember(f"{prefix}/{relative.as_posix()}")
            if not member.isfile() or member.size != record["size"]:
                raise ValueError(f"Archive size mismatch for {relative}")
            source = handle.extractfile(member)
            if source is None:
                raise ValueError(f"Cannot read archive member {relative}")
            digest = hashlib.sha256()
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
            if digest.hexdigest() != record["sha256"]:
                raise ValueError(f"Archive checksum mismatch for {relative}")
    return manifest


def create_archive(plan: ArchivePlan, archive_directory) -> Path:
    destination_dir = Path(archive_directory).expanduser().resolve()
    destination_dir.mkdir(parents=True, exist_ok=True)
    destination = destination_dir / f"{plan.target.name}.fepsuite-results.tar.gz"
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Refusing to overwrite archive: {destination}")
    for relative in plan.prune_paths:
        prune_source = (plan.target / relative).resolve()
        if destination == prune_source or prune_source in destination.parents:
            raise ValueError("Archive destination is inside a path selected for pruning")

    manifest = _manifest(plan)
    manifest_bytes = json.dumps(
        manifest, indent=2, sort_keys=True
    ).encode("utf-8") + b"\n"
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination_dir
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    prefix = plan.target.name
    try:
        with tarfile.open(temporary, "w:gz") as handle:
            for relative in plan.files:
                source = plan.target / relative
                info = handle.gettarinfo(
                    str(source), arcname=f"{prefix}/{relative.as_posix()}"
                )
                if not info.isfile():
                    raise ValueError(f"Archive member changed type: {source}")
                with source.open("rb") as input_handle:
                    handle.addfile(info, input_handle)
            info = tarfile.TarInfo(f"{prefix}/{MANIFEST_NAME}")
            info.size = len(manifest_bytes)
            info.mode = 0o644
            info.mtime = int(datetime.now(timezone.utc).timestamp())
            handle.addfile(info, io.BytesIO(manifest_bytes))
        verify_archive(temporary)
        os.replace(temporary, destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    verify_archive(destination)
    return destination


def prune_archived_paths(plan: ArchivePlan, archive: Path, confirmation: str) -> None:
    """Remove only explicitly named paths after a verified lossless archive."""
    verify_archive(archive)
    expected = str(plan.target)
    if confirmation != expected:
        raise ValueError(
            "Prune confirmation must exactly match the resolved calculation path: "
            f"{expected}"
        )
    for relative in sorted(plan.prune_paths, key=lambda path: len(path.parts), reverse=True):
        target = plan.target / relative
        if target.is_symlink():
            raise ValueError(f"Refusing to prune a symlink: {target}")
        if target.is_dir():
            shutil.rmtree(target)
        elif target.is_file():
            target.unlink()
        else:
            raise FileNotFoundError(target)
    marker = {
        "archive": str(archive.resolve()),
        "verified": True,
        "pruned": [path.as_posix() for path in plan.prune_paths],
    }
    (plan.target / "FEPSUITE_ARCHIVED.json").write_text(
        json.dumps(marker, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _print_plan(plan: ArchivePlan) -> None:
    print(f"Calculation: {plan.target}")
    print(f"BAR: {plan.dG_kcal:.6g} +/- {plan.dG_error_kcal:.6g} kcal/mol")
    print(f"Replicas: {plan.replica_count}")
    print(f"Completed stage: {plan.completion_stage}")
    print(f"Archive files: {len(plan.files)} ({plan.total_bytes} bytes)")
    for relative in plan.prune_paths:
        print(f"Prune after verified archive: {relative}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Plan, create, verify, and optionally prune FEP result archives"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in ("plan", "archive"):
        subparser = subparsers.add_parser(command)
        subparser.add_argument("directory")
        subparser.add_argument("--reference", action="store_true")
        subparser.add_argument("--minimum-stage", type=int, default=8)
        subparser.add_argument(
            "--prune", action="append", default=[], metavar="RELATIVE_PATH",
            help="Losslessly archive and then remove this exact relative path",
        )
        if command == "archive":
            subparser.add_argument("--archive-dir", required=True)
            subparser.add_argument(
                "--confirm-prune",
                help="Resolved calculation path; required when --prune is used",
            )
    verify = subparsers.add_parser("verify")
    verify.add_argument("archive")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.command == "verify":
        manifest = verify_archive(args.archive)
        print(
            f"Verified {len(manifest['files'])} files for "
            f"{manifest['calculation_name']}"
        )
        return
    plan = build_plan(
        args.directory,
        reference=args.reference,
        prune_paths=args.prune,
        minimum_stage=args.minimum_stage,
    )
    _print_plan(plan)
    if args.command == "plan":
        return
    if plan.prune_paths and args.confirm_prune != str(plan.target):
        raise ValueError(
            "--confirm-prune must exactly match the resolved calculation path: "
            f"{plan.target}"
        )
    archive = create_archive(plan, args.archive_dir)
    print(f"Verified archive: {archive}")
    if plan.prune_paths:
        prune_archived_paths(plan, archive, args.confirm_prune)
        print("Pruned explicitly selected paths")


if __name__ == "__main__":
    main()
