# Ligand relative binding free energy preparation

This directory prepares one ligand A-to-B transformation for the existing
[FEP/REST pipeline](../feprest/README.md). It creates both the protein--ligand
complex leg and the ligand-in-solvent leg. It does not choose a ligand network
or decide whether a transformation is scientifically suitable.

## Requirements and input checks

Preparation requires Python 3 with RDKit, GROMACS, and a built
`feprest/fepgen/fepgen`. Ligand parameters can either be supplied as matching
ACPYPE ITP/GRO/TOP files or generated from each SDF with ACPYPE.

The command checks all of the following before creating the hybrid topology:

* each SDF contains one 3D molecule with explicit hydrogens;
* SDF and GRO atom order and pairwise geometry agree;
* the common substructure preserves element, valence, bond order, rings, and
  chirality;
* the two ligands have the same net charge, unless explicitly overridden;
* no more than 10 heavy atoms are changed by default;
* all generated coordinates and topology values are finite.

The state A SDF coordinates define the bound pose and must be in the same
coordinate frame as the protein PDB. GRO coordinates are used to validate atom
order, but do not replace that pose. State B is fitted onto the mapped state A
core. Ligand and protein force fields must also use identical GROMACS
`[ defaults ]` settings, including 1--4 scaling.

The heavy-atom limit is a screening guard, not proof that an accepted edge is
reliable. Inspect `atom_mapping.tsv`, the structures, and the chemical change
before starting a calculation.

## Example using existing ligand parameters

Run from the FEPsuite repository root:

```bash
python3 -m rbfe.tools.prep_ligand_fep \
  --protein complex.pdb \
  --name-a ligandA --ligand-a-sdf ligandA.sdf \
  --ligand-a-itp ligandA_GMX.itp \
  --ligand-a-gro ligandA_GMX.gro \
  --ligand-a-top ligandA_GMX.top \
  --name-b ligandB --ligand-b-sdf ligandB.sdf \
  --ligand-b-itp ligandB_GMX.itp \
  --ligand-b-gro ligandB_GMX.gro \
  --ligand-b-top ligandB_GMX.top \
  --gmx /path/to/gmx \
  --fepgen ./feprest/fepgen/fepgen \
  --ff amber14sb_OL15_fs1 \
  --output rbfe_run
```

If ITP/GRO/TOP arguments are omitted for a ligand, the command invokes ACPYPE
and caches the parameters under `OUTPUT/ligand_parameters/`. Use `--charge-a`
or `--charge-b` when the formal charge cannot be inferred from the SDF.

The output contains:

```text
rbfe_run/
  ligandA_to_ligandB/          # complex leg
  ligandA_to_ligandB_solvent/  # solvent leg
  .rbfe_build/                 # mapping and intermediate files
  ligandA_to_ligandB.tsv       # paired-leg record
```

Both leg directories contain `conf_ionized.pdb`, `topol_ionized.top`, and the
A/B reference structures expected by FEP/REST. Copy and configure
`feprest/rundir_template/run.zsh` and `para_conf.zsh` in `rbfe_run`, then run
the two directories as separate FEP/REST jobs. The relative binding result is
the complex-leg free-energy change minus the solvent-leg free-energy change.

After both legs of every edge have a final `bar1.log`, fit the ligand network
with all available edges:

```bash
python3 -m rbfe.analyze_results rbfe_run/*_to_*.tsv \
  --reference-ligand ligandA --output rbfe_analysis
```

The analysis propagates independent complex/solvent BAR uncertainties and uses
a weighted least-squares network fit. It writes ligand values, per-edge fitted
values and residuals, and cycle consistency statistics. It does not select a
single shortest path. A high standardized residual or reduced chi-square is a
diagnostic of inconsistent edges, not a reason to silently discard them.
The analysis output directory must be new or empty; existing results are not
overwritten.

Existing edge directories are never overwritten. Use a new output directory,
or explicitly remove an obsolete generated directory after reviewing it.
