# AIMNet2-2025 versus ANI2x on the same conformers

**Current behavior in descriptors 0.16.0.** Both PSA tools use RDKit van der Waals
radii for the entire ligand. Recompute older PSA values before comparing them.
AIMNet2 optimizes conformers by default with hydrogen restraints and molecular
identity checks. Set `optimize_geometry: false` to score MMFF geometries, or
`water_shell: true` to optimize in a small, temporary water cluster.
See the [workflow settings](../README.md#geometry-settings-for-both-aimnet2-workflows).

## Corrected 3D PSA and guarded geometry optimization

The table reports Boltzmann-weighted polar surface areas in Å² at 298.15 K.
ANI2x and AIMNet2 scoring used the same MMFF94s coordinates. The last two
columns use AIMNet2-2025 member 0 for optimization and scoring. In the water
experiment, four waters relaxed with the ligand and were removed before
scoring and surface calculation. A dash means the input was outside the
chosen test subset for that column.

| Input | ANI2x | AIMNet2 scoring only | AIMNet2 default | AIMNet2 with waters |
| --- | ---: | ---: | ---: | ---: |
| Ethanol | 58.68 | 58.68 | 59.33 | 59.90 |
| Ethylamine | 69.70 | 69.70 | 69.92 | — |
| Hexane | 0.00 | 0.00 | 0.00 | — |
| 1,4-Butanediol | 104.23 | 107.37 | 108.86 | — |
| Aspirin | 126.60 | 126.60 | 120.60 | — |
| Salicylic acid | 126.32 | 126.32 | 127.98 | — |
| Ethylammonium | — | 77.08 | 77.70 | 77.65 |
| Acetate | — | 103.52 | 103.52 | 103.66 |
| Glycine zwitterion | — | 163.82 | 161.18 | 162.04 |
| Bromobenzene | — | 0.00 | 0.00 | 0.00 |

All 38 representatives across ten molecules converged and passed the identity
checks in vacuum. All five representatives in the four-molecule water subset
also passed. Both glycine representatives retained their zwitterionic state
in both runs. The earlier unrestrained optimization transferred a proton in
each. Hexane and bromobenzene still give zero PSA because neither contains
an atom counted as polar under this definition.

With optimization disabled, all ten AIMNet2 selections and weighted areas
reproduced column D below. Correcting the radii alone changed ANI2x's result
for 1,4-butanediol from 48.23 to 104.23 Å². These checks measure the effects
of the workflow changes. Establishing predictive accuracy requires independent
reference data. One local water arrangement cannot establish equilibrium
solution populations.

### Reproducing the corrected workflow comparison

Run from the descriptor checkout with Python 3.11+ and the TorchANI ANI2x
weights available. The script reuses the original panel, seed 42, 24 requested
conformers, up to 200 MMFF94s iterations, a 0.1 Å cluster threshold and up to
five ranked conformers per molecule.

```bash
python -m pip install ".[aimnet2]"
aimnet download aimnet2-2025
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python benchmarks/current_psa.py --output report.json
```

The [current CPU results](current_psa_cpu.json) include per-conformer areas,
energies, selected IDs, optimizer steps, rejected conformers and package versions.

## Original comparison before the correction

This small CPU run measures differences between methods. There is no experimental
or independent quantum reference here to establish which ranking is more accurate.
See the [full numerical results](aimnet2_cpu.json) for the per-conformer values,
normalized weights, timings, versions and failures.

### Ranking on identical MMFF94s geometries

Only hexane and 1,4-butanediol provided more than five representatives in the
common ANI2x and AIMNet2 domain. Both engines used the same cluster representatives
and atom order. Each model's minimum energy within each molecule defines its zero.

| Molecule | Representatives | Spearman ρ | Shared top five | Mean absolute difference in relative energies (kcal/mol) |
| --- | ---: | ---: | ---: | ---: |
| Hexane | 12 | 0.648 | 2 | 0.102 |
| 1,4-Butanediol | 15 | 0.740 | 4 | 0.679 |

Hexane has several near-ties at the selection boundary, making the exact overlap
sensitive to numerical precision. For the diol, ANI2x ranked conformer 3 first
and AIMNet2 ranked conformer 13 first. The diol's top five span 1.130 kcal/mol
with ANI2x and 0.195 kcal/mol with AIMNet2. The narrower spread makes the latter
weights more uniform at 298.15 K. Aspirin's three ANI2x energies tied at the
reported precision. Single-representative inputs provide no ranking evidence.

### Weighted polar surface areas (Å²)

| Input | Representatives | A | B | C | D | E |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ethanol | 1 | 24.34 | 24.34 | 24.84 | 58.68 | 59.33 |
| Ethylamine | 1 | 33.32 | 33.32 | 33.46 | 69.70 | 69.92 |
| Hexane | 12 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 1,4-Butanediol | 15 | 48.23 | 48.88 | 48.84 | 107.37 | 108.86 |
| Aspirin | 3 | 68.65 | 68.65 | 68.57 | 126.60 | 120.60 |
| Salicylic acid | 1 | 58.35 | 58.35 | 58.82 | 126.32 | 127.98 |
| Ethylammonium | 1 | — | 39.81 | 40.30 | 77.08 | 77.70 |
| Acetate | 1 | — | 34.65 | 34.81 | 103.52 | 103.52 |
| Glycine zwitterion | 2 | — | 69.27 | — | 163.82 | — |
| Bromobenzene | 1 | — | 0.00 | 0.00 | 0.00 | 0.00 |

- **A** uses ANI2x on MMFF geometries with legacy radii. Omit molecules with
  formal atomic charges or elements outside H, C, N, O, F, S, Cl.
- **B** uses AIMNet2-2025 member 0 on the same geometries with legacy radii.
- **C** relaxes each representative without restraints, then reranks and reweights.
- **D** uses B's coordinates and weights with RDKit van der Waals radii. This is
  the current AIMNet2 workflow with optimization disabled.
- **E** applies those radii to C's coordinates and weights.

The PSA includes N, O, P, S and hydrogens bonded to them. Both surface calculations
use Lee–Richards with a 1.4 Å probe. Legacy RDKit classification can assign zero
radii to small-molecule atoms. Rechecking these ten inputs with RDKit 2026.09.3
gave zero for every atom under the original classifier. On the diol, switching energy models changed the
weighted average by +0.65 Å², relaxation by −0.04 Å² and changing only the
radii by +58.49 Å². Neither surface definition has been calibrated here.

### Coverage and relaxation

Ten of eleven molecules had MMFF94s parameters. Phenylboronic acid failed this
preparation check before scoring. Use a separately prepared 3D SDF and the
single-point tool for such inputs. Both glycine zwitterion representatives
passed single-point scoring but failed the bond-length check after relaxation.
A follow-up run showed an N–H distance increasing from 1.055 to 1.881 Å while
the same hydrogen approached a carboxylate oxygen from 1.702 to 0.990 Å in both
conformers. These distances are consistent with proton transfer.

ASE BFGS used a 0.01 eV/Å maximum force tolerance and 200 steps. The benchmark
rejects non-finite coordinates, interatomic distances below 0.6 Å and changes
above 0.4 Å in any original bond length. These are screening heuristics.
36 of 38 geometries passed. Heavy-atom RMSD after alignment reached 0.20 Å for
aspirin. On the diol, three of the top five survived reranking after relaxation.
The experiment keeps each representative's original ID, even if minimization
brings two structures to the same minimum.

### Reproducing the original comparison

Run from the descriptor checkout on Linux with Python 3.11+.

```bash
python -m pip install ".[aimnet2,benchmark]"
aimnet download aimnet2-2025
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python benchmarks/aimnet2.py --output report.json
```

TorchANI also needs its ANI2x weights. The script writes a checkpoint for every
molecule and exits nonzero after the last record if any geometry fails its checks.
This happened for glycine in the reference run. Within each arm, arrays of relative
energies and areas follow `ids`, and `weights` follow the first five entries of
`rank`. An undefined correlation is recorded as null.

The run used RDKit ETKDGv3 with seed 42, 24 requested conformers, up to 200 MMFF94s
iterations and Butina clustering at 0.1 Å. The shared clustering code uses RDKit's
RMS matrix on the hydrogenated molecule. The post-relaxation RMSD uses only heavy atoms.

The shared Linux machine had an Intel Celeron J4125 without AVX. The adapter used
PyTorch neighbor matrices and upstream deterministic D3 to avoid Warp's F16C
instruction requirement. The run took 804.5 s with a process peak RSS of 1001 MiB.
Initialization took 161.8 s and relaxation took 622.0 s. Across the six paired
inputs, scoring took 4.88 s for ANI2x and 5.09 s for AIMNet2. These are single
observations under varying machine load. Use repeated runs on the intended
worker to estimate throughput.
