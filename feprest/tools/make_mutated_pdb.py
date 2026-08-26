#!/usr/bin/env python3

import argparse
import shutil
import subprocess
from pathlib import Path
from typing import Sequence

try:
    from .mutation import Mutation, parse_mutations
    from .prep_mutation_fep import PDBInfoSummary, parse_pdb, update_mutinfo
except ImportError:
    from mutation import Mutation, parse_mutations
    from prep_mutation_fep import PDBInfoSummary, parse_pdb, update_mutinfo


def write_faspr_sequence(
    path: Path,
    pdb_info: PDBInfoSummary,
    mutations: Sequence[Mutation],
) -> None:
    """Write a FASPR sequence file for the requested mutations."""
    replacements = {(mutation.chain, mutation.resid): mutation for mutation in mutations}
    if len(replacements) != len(mutations):
        raise ValueError("Duplicate mutations target the same residue")

    chain_order = []
    residues_by_chain = {}
    for chain, resid in pdb_info.order:
        if chain not in residues_by_chain:
            chain_order.append(chain)
            residues_by_chain[chain] = []
        residues_by_chain[chain].append(resid)

    labels = [chain.strip() or "X" for chain in chain_order]
    if len(labels) != len(set(labels)):
        raise ValueError("Blank and named chains map to the same FASPR chain label")

    consumed = set()
    lines = []
    for chain, label in zip(chain_order, labels):
        sequence = []
        for resid in residues_by_chain[chain]:
            residue = pdb_info.res_chain_dic[resid][chain]
            mutation = replacements.get((chain, resid))
            if mutation is not None:
                if mutation.before_res is not None and mutation.before_res != residue:
                    raise ValueError(
                        f"Mutation {mutation} does not match chain {chain!r} residue {resid}"
                    )
                residue = mutation.after_res
                consumed.add((chain, resid))
            elif residue == "C":
                residue = "c"
            sequence.append(residue)
        lines.extend((f">{label}", "".join(sequence)))

    if consumed != set(replacements):
        missing = sorted(set(replacements) - consumed)
        raise ValueError(f"Mutation targets are absent from the PDB: {missing}")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_mutated_pdb(
    pdb_path: Path,
    mutation_text: str,
    faspr_binary: Path,
    output_path: Path,
    work_dir: Path,
) -> None:
    """Run FASPR to repack a wild type or mutated protein structure."""
    pdb_path = pdb_path.resolve()
    faspr_binary = faspr_binary.resolve()
    output_path = output_path.resolve()
    work_dir = work_dir.resolve()
    if not pdb_path.is_file():
        raise FileNotFoundError(pdb_path)
    if not faspr_binary.is_file():
        raise FileNotFoundError(faspr_binary)

    pdb_info = parse_pdb(str(pdb_path))
    mutations = parse_mutations(mutation_text) if mutation_text.strip() else []
    mutations = update_mutinfo(mutations, pdb_info)

    sequence_path = work_dir / "seq.txt"
    completed_path = work_dir / "completed.pdb"
    write_faspr_sequence(sequence_path, pdb_info, mutations)
    subprocess.run(
        [
            str(faspr_binary),
            "-i",
            str(pdb_path),
            "-o",
            str(completed_path),
            "-s",
            str(sequence_path),
        ],
        check=True,
    )
    if not completed_path.is_file():
        raise RuntimeError("FASPR completed without producing a PDB file")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(completed_path, output_path)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Generate a repacked mutant structure with FASPR"
    )
    parser.add_argument("--pdb", required=True, type=Path, help="input PDB")
    parser.add_argument(
        "--mut",
        default="",
        help="mutation string such as H:K35A_H:Y50V; empty means wild type",
    )
    parser.add_argument("--faspr", required=True, type=Path, help="FASPR binary")
    parser.add_argument("--out", required=True, type=Path, help="output PDB")
    parser.add_argument(
        "--workdir",
        type=Path,
        default=Path("mutated_build"),
        help="directory for FASPR intermediate files",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    make_mutated_pdb(args.pdb, args.mut, args.faspr, args.out, args.workdir)


if __name__ == "__main__":
    main()
