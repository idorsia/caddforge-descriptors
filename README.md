# CADDForge Descriptors Plugin

Install this plugin with `python -m pip install caddforge-descriptors`. It depends directly
on `caddforge-core>=0.27.0`; Python imports and CLI commands still use `caddforge`.
For the complete public toolbox, including user-facing extras, install
`python -m pip install caddforge`. When migrating an existing environment, uninstall
the former `caddforge` core distribution before installing renamed core and updated plugins.

`caddforge-descriptors` provides descriptor and clustering workflows as plugins for the CADDForge framework.

## Implemented Tools
- [`aimnet2-single-point`](#aimnet2-single-point)
- [`aimnet2-conformers`](#aimnet2-conformers)
- [`aimnet2-psa`](#aimnet2-psa)
- [`ani-psa`](#tool-ani-psa)
- [`ani-conformers`](#tool-ani-conformers)
- [`cluster-molecules`](#tool-cluster-molecules)
- [`dimorphite`](#tool-dimorphite)
- [`phesa`](#tool-phesa)

## AIMNet2-2025 runtime

The AIMNet2 extra installs AIMNet 0.2.6, PyTorch 2.10+ and ASE for Python 3.11+.
ANI workflows remain available on Python 3.10.

```bash
python -m pip install "caddforge-descriptors[aimnet2]"
aimnet download aimnet2-2025
```

The full bundle includes the runtime on supported Python versions. Set `AIMNET_CACHE_DIR`
before downloading and point offline workers to that same cache. Otherwise the first
calculation downloads weights. Discovery and configuration need no model download.
The [AIMNet2-2025 model](https://isayevlab.github.io/aimnetcentral/models/aimnet2_2025/)
uses B97-3c member `aimnet2-b973c-2025-d3_0`. Each run records the model, package
version, device and formal charge. Supported closed-shell molecules contain H, B, C,
N, O, F, Si, P, S, Cl, As, Se, Br or I. Choose protonation upstream. The net charge
comes from the supplied molecular graph. Use `device: cpu` (default), `cuda`,
`cuda:0` or `null` for automatic selection.

Each tool writes `results/results.json` and `results/result_record.json` alongside
its tables. Successful records retain one-based input positions even if other
molecules fail. Any record failure marks the job failed. Compare relative energies
only within a molecule at a fixed charge and model.

## `aimnet2-single-point`

Score existing 3D structures without changing atom order, coordinates or protonation.
Use one geometry per SD record with all hydrogens present as atoms. No MMFF parameters
are needed. The tool writes `energies.csv` (eV, Hartree and kcal/mol) and
`atomic_charges.csv` (elementary charges, one-based input atom index), joined
by `source_record`. The charge sum must agree with formal charge within 0.001 e.

```bash
caddforge run descriptors aimnet2-single-point --config descriptors-aimnet2-single-point.yaml
```

```yaml
structure_file: molecules.sdf
device: cpu
```

## `aimnet2-conformers`

Choose exactly one of `smiles`, `smiles_list`, `smiles_file` or `structure_file` (SDF).
The workflow regenerates coordinates, including for SDF inputs. It generates ETKDGv3
conformers, minimizes with MMFF94s, clusters by RMSD and ranks cluster representatives
by isolated-ligand AIMNet2 energy after geometry optimization. The defaults generate
up to 500 conformers and keep up to 50. Each input must be connected and have MMFF
parameters.

### Geometry settings for both AIMNet2 workflows

| `optimize_geometry` | `water_shell` | Geometry used for ranking and PSA |
| --- | --- | --- |
| `true` | `false` | Default. AIMNet2 optimization in vacuum |
| `true` | `true` | Experimental. AIMNet2 optimization with four temporary water molecules |
| `false` | `false` | MMFF94s geometry with AIMNet2 single-point scoring |

Set `optimize_geometry: false` to skip AIMNet2 optimization. Enabling
`water_shell` requires optimization. Both controls are available in the GUI and
Host. Neither applies to `aimnet2-single-point`.

Each MMFF94s cluster representative is optimized before the top-N selection.
ASE BFGS targets a maximum force of 0.01 eV/Å including restraints. The limit
is 200 steps in vacuum and 400 with waters. A spring of 100 eV/Å² opposes
stretching a heteroatom–hydrogen bond beyond its starting length plus 0.03 Å.
The workflow preserves the input formal charges and hydrogen counts and
checks the original hydrogen attachments, covalent contacts, bond lengths and
specified stereochemistry. These geometry checks are heuristics. Select the
intended protonation state before running the tool.

A failed or unconverged representative is excluded. Check the run metrics
`conformers_optimized` and `conformers_rejected`, then inspect `optimization_steps`
and `rejected_conformers` in the molecule's JSON record. If all fail, the record
fails with the rejection reason. Optimized geometries that coincide within
0.05 Å aligned all-atom RMSD (or a smaller requested clustering threshold)
contribute once, keeping the lowest-energy representative. Conformer IDs refer to
the initial MMFF ensemble.

With `water_shell: true`, the workflow places four waters deterministically,
prioritizing exposed charged and hydrogen-bonding sites and filling remaining
positions on the ligand surface. A 0.5 eV/Å² spring holds each water atom near
its starting position while the entire cluster relaxes. A water oxygen more than
5 Å from its original ligand site fails the check. Hydrogen attachments and
connectivity are checked before stripping the waters.

The exported coordinates, MMFF energies, AIMNet2 energies, ranking and PSA all
use the ligand alone. The scores exclude restraint energies. This small cluster
samples one local water arrangement. It cannot predict bulk hydration free energies
or solution-state populations. Optimization can cost substantially more than scoring.

Use `ranked_conformers.csv` and `ranked_conformers.sdf` together via `sdf_record`.
Each conformer includes a within-molecule rank, AIMNet2 energies in Hartree and
kcal/mol, relative energy in kcal/mol, formal charge and MMFF energy evaluated
at the final ligand geometry. The CSV and SDF report `optimize_geometry`,
`optimization_steps` and `water_count`.

```bash
caddforge run descriptors aimnet2-conformers --config descriptors-aimnet2-conformers.yaml
```

```yaml
smiles: "OCCCCO"
num_confs: 50
top_n: 5
rmsd_cluster_thresh: 0.5
max_mmff_iters: 200
optimize_geometry: true
water_shell: false
output_sdf_name: ranked_conformers.sdf
device: cpu
```

## `aimnet2-psa`

Choose one SMILES, a list or a SMILES file. File inputs support named SMILES and
CSV/TSV with a configurable `smiles_column`. The conformer settings and MMFF
requirements match `aimnet2-conformers`. The workflow calculates polar surface area
on the top representatives, sums contributions from N, O, P, S and their attached
hydrogens, and weights by relative AIMNet2 energies at the selected temperature.

Inspect `results.csv` for `boltzmann_avg_psa` in Å², conformer IDs, individual areas,
energies in Hartree and normalized weights. Both PSA tools use only the corrected
surface definition below. The CSV and JSON results record `surface_method`.

```bash
caddforge run descriptors aimnet2-psa --config descriptors-aimnet2-psa.yaml
```

```yaml
smiles_list: ["OCCCCO", "CC[NH3+]"]
num_confs: 50
top_n: 5
rmsd_cluster_thresh: 0.5
max_mmff_iters: 200
optimize_geometry: true
water_shell: false
temperature: 298.15
device: cpu
```

### Python and benchmarks

```python
from cadd_descriptors import Aimnet2PsaConfig, Aimnet2PsaWorkflow

worker = Aimnet2PsaWorkflow(Aimnet2PsaConfig.from_smiles("OCCCCO", num_confs=24))
result = worker.run(worker.prepare_job())
print(result.metrics)
```

To compare the corrected ANI2x and AIMNet2 workflows, install `.[aimnet2]` from
the checkout and run `python benchmarks/current_psa.py --output report.json`.
The [benchmark notes](benchmarks/README.md) include the CPU results, limitations
and the original unrestrained comparison.

## Tool: `ani-psa`

### What it does
The `ani-psa` tool computes ANI-weighted 3D polar surface area values from one molecule or a batch of molecules. The workflow:
- accepts one SMILES, an inline SMILES list, or a SMILES file
- generates conformers with RDKit, optimizes them with MMFF, clusters them, and re-ranks them with TorchANI
- computes 3D PSA on the selected conformers and reports the Boltzmann-weighted average
- writes standardized CADDForge outputs plus per-molecule JSON/CSV summaries

### Corrected 3D PSA in descriptors 0.16.0

ANI and AIMNet2 both use positive RDKit van der Waals radii for **every** ligand
atom. FreeSASA uses Lee–Richards with a 1.4 Å probe. Only N, O, P, S and their
attached hydrogens contribute to the polar sum, while all atoms shield the
surface. An absent or nonpositive radius fails the record.

Earlier ANI results could use zero radii for unclassified ligand atoms. Recompute
older values before pooling data, applying cutoffs or training models. The
`boltzmann_avg_psa` column remains in Å². ANI still scores MMFF94s geometries.

### External dependencies
No external command-line tools are required beyond the Python environment.

Runtime notes:
- TorchANI and PyTorch must be available in the environment.
- CUDA is optional; set `device: cuda` or `device: cuda:0` if you want GPU execution.

### CLI usage
```bash
caddforge run descriptors ani-psa --config ani_psa.yaml
```

### Python API usage
```python
from cadd_descriptors import AniPsaConfig, AniPsaWorkflow

cfg = AniPsaConfig(
    smiles="CC(=O)Oc1ccccc1C(=O)O",
    top_n=25,
    backend="local",
)

workflow = AniPsaWorkflow(cfg)
job = workflow.prepare_job()
result = workflow.run(job)
print(result.status.value, result.metrics)
```

### Example config
```yaml
smiles: "CCO"
num_confs: 100
top_n: 10
rmsd_cluster_thresh: 0.5
max_mmff_iters: 200
temperature: 298.15
model_name: ANI2x
device: cpu
```

### Tool-specific config options
Only one input source must be set:
- `smiles`
- `smiles_list`
- `smiles_file`

#### Input options
- `smiles` (`str | None`): Single SMILES string.
- `smiles_list` (`list[str] | None`): Inline batch of SMILES strings.
- `smiles_file` (`Path | None`): SMILES input file.
- `smiles_column` (`str`, default `smiles`): Column to read from CSV/TSV input.

#### Conformer and ANI options
- `num_confs` (`int`, default `500`): Number of conformers to generate.
- `rmsd_cluster_thresh` (`float`, default `0.5`): RMSD threshold for conformer clustering.
- `max_mmff_iters` (`int`, default `200`): MMFF optimization steps per conformer.
- `top_n` (`int`, default `50`): Number of ANI-ranked conformers kept for PSA averaging.
- `temperature` (`float`, default `298.15`): Boltzmann weighting temperature in Kelvin.
- `model_name` (`str`, default `ANI2x`): TorchANI model name.
- `device` (`str | None`, default `cpu`): Torch device string.

### Outputs
For each run, artifacts are written under `runs/<date>/<job-id>/`:
- `results/results.json`: per-molecule PSA summary payload
- `results/results.csv`: tabular per-molecule PSA summary
- `results/result_record.json`: standardized CADDForge `Result`
- `stdout.log`: workflow log

## Tool: `phesa`

### What it does
The `phesa` tool computes OpenChemLib PheSA shape/pharmacophore similarities between one reference
molecule and one or more candidates. It supports:
- a reference molecule from SMILES, SDF, or an encoded PheSA text file
- candidate molecules from either SMILES strings or single-/multi-compound SDF files
- configurable maximum conformer count and pharmacophore point weight
- aligned SDF outputs for the reference and candidates
- pipeline outputs for scores and aligned candidate collections

### External dependencies
PheSA imports `pyocl`, provided by the public `pyocl-idor>=0.8.3` distribution.
The OpenChemLib runtime requires Java 21 or newer with `JAVA_HOME` configured.

### CLI usage
```bash
caddforge run descriptors phesa --config phesa.yaml
```

### Python API usage
```python
from cadd_descriptors import PhesaConfig, PhesaWorkflow

cfg = PhesaConfig(
    reference_smiles="CCO",
    candidate_smiles=["CCCO", "CCCCO"],
    max_confs=200,
    pp_weight=0.5,
)

workflow = PhesaWorkflow(cfg)
job = workflow.prepare_job()
result = workflow.run(job)
print(result.status.value, result.metrics)
```

### Example configs
```yaml
reference_smiles: "CCO"
candidate_smiles:
  - "CCCO"
  - "CCCCO"
max_confs: 200
pp_weight: 0.5
```

```yaml
reference_sdf: reference.sdf
candidate_sdf_files:
  - candidates.sdf
  - extra_candidate.sdf
max_confs: 200
pp_weight: 0.5
write_merged_aligned_candidates_sdf: true
```

```yaml
reference_phesa_file: reference_phesa.txt
candidate_smiles:
  - "CCCO"
  - "CCCCO"
max_confs: 200
pp_weight: 0.5
```

### Tool-specific config options
Exactly one reference source must be set:
- `reference_smiles`
- `reference_sdf`
- `reference_phesa_file`

Exactly one candidate source must be set:
- `candidate_smiles`
- `candidate_sdf_files`

`candidate_sdf_files` may contain single- or multi-compound SDF files. Each valid SDF molecule
record is scored as one candidate; record names are used as candidate IDs when present, otherwise
IDs fall back to the source file stem plus the record index.

#### PheSA options
- `max_confs` (`int`, default `200`): Maximum number of conformers for generated PheSA descriptors.
- `pp_weight` (`float`, default `0.5`): Pharmacophore point weight.
- `scores_csv_name` (`str`, default `scores.csv`): Scores CSV filename under `results/`.
- `aligned_dir_name` (`str`, default `aligned`): Aligned SDF output directory under `results/`.
- `write_merged_aligned_candidates_sdf` (`bool`, default `false`): Write one SDF containing all
  successfully aligned candidate molecules.
- `merged_aligned_candidates_sdf_name` (`str`, default `aligned_candidates.sdf`): Filename for the
  merged aligned candidate SDF under the aligned output directory.

When `reference_smiles` is used, both the reference and candidates use OpenChemLib's generated-shape
handler with `max_confs` and `pp_weight`. When `reference_sdf` is used, the reference uses
OpenChemLib's one-conformation handler; candidates still use `max_confs` and `pp_weight`.

With `reference_phesa_file`, the entire UTF-8 text file must contain one encoded PheSA descriptor.
Surrounding whitespace is stripped before decoding with `DescriptorHandlerShape.decode()`.
The decoded reference is used directly, without generating reference conformers. Candidates still
use `max_confs` and `pp_weight`. Empty, unreadable, or invalid descriptor files fail the run.

**Reference coordinate frame:** With `reference_phesa_file`, the aligned reference and candidate
SDFs, including the optional merged candidate SDF, remain in the PheSA alignment coordinate frame.
They are not restored to the coordinates of the original molecule used to create the encoded
descriptor. If downstream calculations need alignment in an input reference SDF's coordinate frame,
use `reference_sdf`; coordinate restoration applies only to that reference mode.

### Outputs
For each run, artifacts are written under `runs/<date>/<job-id>/`:
- `results/phesa_results.json`: per-candidate PheSA similarity payload
- `results/scores.csv`: tabular candidate scores
- `results/aligned/reference.sdf`: aligned reference structure
- `results/aligned/candidates/*.sdf`: aligned candidate structures
- `results/aligned/aligned_candidates.sdf`: optional merged aligned candidate SDF
- `results/aligned/manifest.csv`: candidate scores and aligned SDF paths
- `results/result_record.json`: standardized CADDForge `Result`

### Pipeline artifacts
The plugin exposes:
- input `reference_sdf` mapped to config field `reference_sdf`
- input `reference_phesa_file` mapped to config field `reference_phesa_file`
- input `candidates` mapped to config field `candidate_sdf_files`
- output `scores` from `scores_csv`
- output `aligned_reference` from `aligned_reference_sdf`
- output `aligned_candidates` from `aligned_manifest_csv` using column `aligned_candidate_sdf`
- optional output `merged_aligned_candidates` from `merged_aligned_candidates_sdf`


### PheSA workbench and progress

Install `caddforge-descriptors[gui]==0.15.0` with core 0.27.0 and GUI 0.12.0;
update allocated worker environments as well. The
workbench exposes reference SMILES/SDF/encoded descriptors and candidate inline
SMILES, SMILES files or SDF files through the standard setup and compute controls.
Existing running jobs do not gain instrumentation retrospectively.

For a candidate file, use:

```yaml
reference_smiles: "CCO"
candidate_smiles_file: candidates.smi
candidate_smiles_column: smiles
max_confs: 200
pp_weight: 0.5
```

Run with `caddforge run descriptors phesa --config phesa.yaml`. Choose exactly one
candidate source. `.smi`, `.smiles` and `.txt` accept one SMILES per line plus an
optional whitespace-separated name; blank lines and comments beginning with `#`
are ignored. CSV/TSV require a header, the configured SMILES column and optionally
`name`. Duplicate names receive deterministic unique candidate IDs. Standard core
gzip handling applies to declared file inputs.

Both GUI monitoring and `caddforge logs <job_id> --follow` show stages, activity
heartbeats and completed candidate attempts. The measured scoring-stage ETA starts
after the first completed attempt, includes failed attempts, varies with molecular
complexity and excludes scheduler waiting and later stages. Native reference and
conformer operations have no internal work counter; activity is separate from
scientific advancement. Reporting intervals use inherited configuration settings.

The results table supports numeric similarity sorting and paginated selection.
Each overlay loads the exact recorded candidate/reference pair with separate SDF
record indices, retained chemistry and original alignment coordinates. SDF-reference
mode restores the input reference frame; other modes retain the native PheSA frame.
The representative shared reference SDF remains available, while pair-specific
references live under `aligned/references/`. `alignment_manifest_csv` identifies
these pairs and candidate failures. Partial success retains the existing FAILED job
status and is displayed as incomplete diagnostics. Legacy results retain scores and
downloads without guessing missing pair provenance.

The `results_json` result path now points to `results/phesa_results.json`, avoiding
collision with core's canonical `results/results.json`; `result_record.json` remains
the canonical result record. Existing score CSV, aligned candidate and merged SDF
artifacts remain available.


### Distributed PhESa execution

Enable automatic candidate partitioning through the ordinary CLI, Python
`submit_workflow` API, or shared workbench Compute settings:

```yaml
distribution:
  enabled: true
  chunk_size: 1000
  submission: auto
  max_concurrent: 20
  array_task_limit: 1000
```

Choose exactly one of `chunk_size` (molecules per task) and `chunks`.
All candidate sources and reference modes are supported. SDF collections are
partitioned by valid molecule record, retaining original candidate IDs and record
indices. The same reference and scientific settings apply to every chunk.
Local execution remains serial; Slurm uses arrays with `auto` or `array`, or
separate jobs with `individual`. Set `array_task_limit` to your site's permitted
array size. Array groups run in order to keep the concurrency limit global.

One parent job owns coordination, registered tasks and collection. Parent score
and alignment tables reference the exact paired files in task directories;
retain the entire run directory together. `aligned_candidates_dir` is unavailable
for distributed results: use the `aligned_candidates` path-collection manifest.
Optional merged SDF output is still explicit. Candidate failures make the parent
unsuccessful and block downstream stages. Direct `Workflow.run` stays inline;
use `submit_workflow` to request distribution.

Pipeline stages can enable the same tool configuration, or select explicit
contract-based scatter:

```yaml
scatter:
  by: candidate_sdf_files
  chunk_size: 1000
  submission: array
  max_concurrent: 20
```

Do not combine stage scatter and enabled tool distribution. Legacy scatter
without `submission` retains its existing behavior. Recovery uses the shared
reviewed resume flow; completed chunks are retained, and uncertain execution must
be reconciled before retrying. No status request performs scientific collection.

## Tool: `ani-conformers`

### What it does
The `ani-conformers` tool generates ANI re-ranked conformers and writes the selected conformers to SDF. It supports:
- one SMILES, an inline SMILES list, a SMILES file, or an input SDF file
- RDKit conformer generation and MMFF optimization
- ANI re-ranking of clustered conformer representatives
- batch processing with per-molecule summaries and a combined ranked-conformer SDF

### External dependencies
No external command-line tools are required beyond the Python environment.

Runtime notes:
- TorchANI and PyTorch must be available in the environment.
- CUDA is optional.

### CLI usage
```bash
caddforge run descriptors ani-conformers --config ani_conformers.yaml
```

### Python API usage
```python
from cadd_descriptors import AniConformersConfig, AniConformersWorkflow

cfg = AniConformersConfig(
    smiles="CCO",
    top_n=10,
    num_confs=50,
    backend="local",
)

workflow = AniConformersWorkflow(cfg)
job = workflow.prepare_job()
result = workflow.run(job)
print(result.status.value, result.paths["ranked_conformers_sdf"])
```

### Example config
```yaml
smiles: "CCO"
num_confs: 100
top_n: 10
rmsd_cluster_thresh: 0.5
max_mmff_iters: 200
model_name: ANI2x
device: cpu
output_sdf_name: ranked_conformers.sdf
```

### Tool-specific config options
Only one input source must be set:
- `smiles`
- `smiles_list`
- `smiles_file`
- `structure_file`

#### Input options
- `smiles` (`str | None`): Single SMILES string.
- `smiles_list` (`list[str] | None`): Inline batch of SMILES strings.
- `smiles_file` (`Path | None`): SMILES input file.
- `structure_file` (`Path | None`): Input SDF file.
- `smiles_column` (`str`, default `smiles`): Column to read from CSV/TSV SMILES input.

#### Conformer and ANI options
- `num_confs` (`int`, default `500`): Number of conformers to generate.
- `rmsd_cluster_thresh` (`float`, default `0.5`): RMSD threshold for conformer clustering.
- `max_mmff_iters` (`int`, default `200`): MMFF optimization steps per conformer.
- `top_n` (`int`, default `50`): Number of ANI-ranked conformers to keep.
- `model_name` (`str`, default `ANI2x`): TorchANI model name.
- `device` (`str | None`, default `cpu`): Torch device string.
- `output_sdf_name` (`str`, default `ranked_conformers.sdf`): Output SDF filename under `results/`.

### Outputs
For each run, artifacts are written under `runs/<date>/<job-id>/`:
- `results/results.json`: per-molecule conformer summary payload
- `results/<output_sdf_name>`: ranked conformers SDF
- `results/result_record.json`: standardized CADDForge `Result`
- `stdout.log`: workflow log

## Tool: `cluster-molecules`

### What it does
The `cluster-molecules` tool clusters molecules from SMILES input using fingerprint-based and scaffold-based algorithms. It supports:
- SMILES input from `.smi`, `.smiles`, `.sdf`, `.csv`, or `.tsv`
- multiple clustering algorithms: Butina, agglomerative, DBSCAN, HDBSCAN, k-medoids, scaffold, and affinity propagation
- medoid/centroid reporting for each cluster
- automatic k-medoids planning that chooses exact in-memory, exact disk-backed, or approximate execution modes

### External dependencies
No external command-line tools are required beyond the Python environment.

Runtime notes:
- `hdbscan` is required only for `algorithm: hdbscan`.
- The approximate `kmedoids` fallback uses sparse `MiniBatchKMeans` and then snaps cluster centers back to actual medoids.

### CLI usage
```bash
caddforge run descriptors cluster-molecules --config cluster.yaml
```

### Python API usage
```python
from cadd_descriptors import ClusterMoleculesConfig, ClusterMoleculesWorkflow

cfg = ClusterMoleculesConfig(
    input_path="molecules.csv",
    smiles_column="smiles",
    algorithm="kmedoids",
    kmedoids_n_clusters=100,
    kmedoids_mode="auto",
    backend="local",
)

workflow = ClusterMoleculesWorkflow(cfg)
job = workflow.prepare_job()
result = workflow.run(job)
print(result.status.value, result.metrics)
```

### Example config
```yaml
input_path: molecules.csv
smiles_column: smiles
algorithm: kmedoids       # butina|agglomerative|dbscan|hdbscan|kmedoids|scaffold|affinity_propagation
fingerprint_radius: 2
fingerprint_bits: 2048
kmedoids_n_clusters: 100
kmedoids_mode: auto       # auto|exact_ram|exact_disk|approximate
kmedoids_memory_budget_gb: null
kmedoids_disk_budget_gb: null
kmedoids_max_exact_n: 5000
kmedoids_max_exact_pairs: 25000000
kmedoids_max_exact_disk_n: 20000
kmedoids_max_exact_disk_pairs: 100000000
kmedoids_batch_size: 1024
kmedoids_max_iter: 20
kmedoids_minibatch_size: 4096
kmedoids_local_refine_limit: 128
kmedoids_temp_dir: null
```

### Tool-specific config options
#### Input options
- `input_path` (`Path`): Input file containing molecules.
- `smiles_column` (`str`, default `smiles`): SMILES column for CSV/TSV input.
- `id_column` (`str | None`): Optional identifier column copied into outputs.

#### Fingerprint options
- `fingerprint_radius` (`int`, default `2`): Morgan fingerprint radius.
- `fingerprint_bits` (`int`, default `2048`): Morgan fingerprint size.

#### Algorithm selection
- `algorithm` (`butina | agglomerative | dbscan | hdbscan | kmedoids | scaffold | affinity_propagation`): Clustering algorithm.

#### Algorithm-specific options
- `butina_cutoff` (`float`, default `0.6`): Butina Tanimoto similarity cutoff.
- `agglomerative_n_clusters` (`int | None`): Agglomerative cluster count.
- `agglomerative_distance_threshold` (`float | None`): Agglomerative distance threshold.
- `dbscan_eps` (`float`, default `0.4`): DBSCAN epsilon in distance space.
- `dbscan_min_samples` (`int`, default `3`): DBSCAN minimum samples.
- `hdbscan_min_cluster_size` (`int`, default `5`): HDBSCAN minimum cluster size.
- `affinity_preference` (`float | None`): Affinity propagation preference.
- `scaffold_use_generic` (`bool`, default `true`): Use generic Bemis-Murcko scaffolds.

#### K-medoids planning options
- `kmedoids_n_clusters` (`int`, default `5`): Target number of medoid clusters.
- `kmedoids_mode` (`auto | exact_ram | exact_disk | approximate`, default `auto`): Force or auto-select the execution strategy.
- `kmedoids_memory_budget_gb` (`float | None`): Optional RAM budget for planning.
- `kmedoids_disk_budget_gb` (`float | None`): Optional temp-disk budget for planning.
- `kmedoids_max_exact_n` (`int`, default `5000`): Max size for exact in-memory planning.
- `kmedoids_max_exact_pairs` (`int`, default `25000000`): Max pair count for exact in-memory planning.
- `kmedoids_max_exact_disk_n` (`int`, default `20000`): Max size for exact disk-backed planning.
- `kmedoids_max_exact_disk_pairs` (`int`, default `100000000`): Max pair count for exact disk-backed planning.
- `kmedoids_batch_size` (`int`, default `1024`): Batch size for exact assignment/cost evaluation.
- `kmedoids_max_iter` (`int`, default `20`): PAM swap-iteration limit.
- `kmedoids_minibatch_size` (`int`, default `4096`): Mini-batch size for approximate mode.
- `kmedoids_local_refine_limit` (`int`, default `128`): Max cluster size for exact local medoid refinement in approximate mode.
- `kmedoids_temp_dir` (`Path | None`): Optional temp directory for disk-backed exact mode.

### Outputs
For each run, artifacts are written under `runs/<date>/<job-id>/`:
- `results/assignments.csv`: molecule-to-cluster assignments
- `results/centroids.csv`: per-cluster medoid/centroid summary
- `results/summary.json`: clustering summary
- `results/planning.json`: k-medoids planning summary when `algorithm: kmedoids`
- `results/result_record.json`: standardized CADDForge `Result`
- `stdout.log`: workflow log

## Tool: `dimorphite`

### What it does
The `dimorphite` tool enumerates small-molecule ionization states for a pH window
with [Dimorphite-DL](https://github.com/durrantlab/dimorphite_dl). The workflow:
- accepts one SMILES, an inline SMILES list, a SMILES file, or an SDF file
- adds or removes hydrogens at detected ionizable sites using the engine's curated
  SMARTS/pKa substructure set
- writes one tab-delimited SMILES file of predicted states plus a provenance table
  joining every state back to its input molecule
- streams its outputs and reports measured stage progress, so large libraries do
  not have to fit in memory and `caddforge logs <job-id> --follow` shows activity
- declares pipeline ports and split contracts, so a library can be scattered over
  shard jobs and the state tables merged again

### Scientific limitations
The output is a **prediction from substructure pKa statistics**, not a measurement
and not a pKa calculation:
- group-level pKa values ignore the wider molecular environment, which can shift a
  real pKa by several units
- the default window (pH 6.4-8.4 with `precision: 1.0`, one pKa standard deviation
  on each side) deliberately returns several microstates per molecule; pin
  `ph_min == ph_max` with `precision: 0.0` for one predicted state per molecule
- tautomers are not enumerated
- protonation changes hydrogen counts, so no 3D coordinates are produced or carried
  over from an input SDF; generate conformers downstream (for example with
  `ani-conformers`) when 3D structures are needed
- a molecule the engine cannot protonate is returned unchanged through its internal
  fallback; those molecules are reported as `engine_fallback` instead of being
  accepted silently, because an unchanged SMILES is otherwise indistinguishable
  from a molecule that genuinely has no ionizable site

### External dependencies
`dimorphite-dl>=2.1.0,<3` (Apache-2.0) is a declared Python dependency. No external
command-line tools are required.

### CLI usage
```bash
caddforge run descriptors dimorphite --config dimorphite.yaml
```

### Python API usage
```python
from cadd_descriptors import DimorphiteConfig, DimorphiteWorkflow

# One predicted state per molecule at physiological pH.
cfg = DimorphiteConfig.at_ph(7.4, smiles_file="library.smi", backend="local")

workflow = DimorphiteWorkflow(cfg)
job = workflow.prepare_job()
result = workflow.run(job)
print(result.status.value, result.metrics)
```

The engine wrapper is also usable directly, without the job infrastructure:

```python
from cadd_descriptors import ProtonationSettings, enumerate_protonation_states

outcome = enumerate_protonation_states(
    "CC(=O)Oc1ccccc1C(=O)O",
    ProtonationSettings(ph_min=7.4, ph_max=7.4, precision=0.0),
)
print([(v.smiles, v.formal_charge) for v in outcome.variants])
```

### Example configs
```yaml
smiles_file: library.smi
smiles_column: smiles
ph_min: 7.4
ph_max: 7.4
precision: 0.0
max_variants: 128
validate_output: true
canonicalize_output: true
ignore_failed_inputs: false
```

```yaml
# Engine defaults: enumerate every microstate in the widened window.
structure_file: library.sdf
ph_min: 6.4
ph_max: 8.4
precision: 1.0
```

### Tool-specific config options
Only one input source must be set:
- `smiles`
- `smiles_list`
- `smiles_file`
- `structure_file`

#### Input options
- `smiles` (`str | None`): Single SMILES string.
- `smiles_list` (`list[str] | None`): Inline batch of SMILES strings.
- `smiles_file` (`Path | None`): SMILES input file (headerless, or CSV/TSV with a column).
- `structure_file` (`Path | None`): Input SDF file; each record contributes its SMILES.
- `smiles_column` (`str`, default `smiles`): Column to read from CSV/TSV SMILES input.

#### Protonation options
- `ph_min` (`float`, default `6.4`): Lower bound of the enumerated pH window.
- `ph_max` (`float`, default `8.4`): Upper bound of the enumerated pH window.
- `precision` (`float`, default `1.0`): pKa standard deviations added around the window.
- `max_variants` (`int`, default `128`): Maximum states kept per input molecule.
- `validate_output` (`bool`, default `true`): Discard states RDKit cannot re-parse.
- `canonicalize_output` (`bool`, default `true`): Re-canonicalize states and drop duplicates.

#### Run options
- `ignore_failed_inputs` (`bool`, default `false`): Complete the job when some inputs
  fail. Failures are always recorded; the default fails the job so a partially
  protonated library is not mistaken for a complete one. A run where every input
  fails always fails.
- `smiles_filename` (`str`, default `protonated.smi`): Protonated SMILES filename under `results/`.
- `table_filename` (`str`, default `protonation_states.csv`): Provenance table filename.
- `summary_filename` (`str`, default `summary.json`): Run summary filename.
- `progress_interval_seconds` (`float`, default `30.0`): Minimum interval between
  progress and heartbeat log records.

### Outputs
For each run, artifacts are written under `runs/<date>/<job-id>/`:
- `results/protonated.smi`: tab-delimited predicted SMILES and state ID
- `results/protonation_states.csv`: one row per predicted state, one row per failed input
- `results/summary.json`: engine version, settings and run counters
- `results/result_record.json`: standardized CADDForge `Result`
- `worker.log`: workflow events and stage progress

The provenance table carries `input_source`, `input_index`, `input_id`,
`input_name`, `input_smiles`, `variant_index`, `variant_id`, `protonated_smiles`,
`protonation_states`, `formal_charge`, `num_variants`, `has_ionizable_site`,
`engine_fallback`, `status` and `error`. Record and variant IDs use the
original input position. The original name remains in `input_name`.
Malformed records and engine fallbacks remain in the audit and count as
failures. The SMILES output contains only successful states. Labels such as
`BOTH` describe an ionizable site across the pH window.

### Pipeline artifacts
The plugin exposes:
- input `smiles_file` mapped to config field `smiles_file`
- input `structure_file` mapped to config field `structure_file`
- output `protonated_smiles` from `protonated_smi`
- output `protonation_table` from `protonation_csv`
- output `summary` from `summary_json`

File inputs support `distribution` and pipeline scatter with explicit `submission`. The collector publishes a single audit table and one SMILES file in original input order.

```yaml
stages:
  - id: protonate
    tool: descriptors/dimorphite
    config:
      smiles_file: data/library.smi
      ph_min: 7.4
      ph_max: 7.4
      precision: 0.0
    scatter:
      by: smiles_file
      submission: individual
      chunk_size: 5000
    outputs:
      states: protonation_csv
      protonated: protonated_smi

  - id: anions
    type: filter.tabular
    inputs:
      table: protonate.states
    config:
      where: "formal_charge < 0"
```

## Compressed inputs

File-based SMILES, SDF, CSV, and TSV inputs may be supplied with a trailing `.gz`. CADDForge
expands these wrappers in job-local runtime scratch before invoking the descriptor workflow. Plain
inputs and native tool formats retain their existing behavior.

## Continuous integration and releases

`.github/workflows/release.yml` builds a wheel and source archive, validates
metadata, and tests the installed wheel on Linux with Python 3.10 and 3.12.
The lightweight test selection is recorded in `scripts/ci_tests.json`;
external scientific engines are validated separately.

Pushing a matching `v*` release tag publishes the tested artifacts to PyPI.
Branch pushes, pull requests and manual runs never publish. Configure a
PyPI Trusted Publisher for the `idorsia` repository, `release.yml` workflow
and `pypi` environment before pushing release tags. Runtime CADDForge
dependencies must already be available publicly; publish core first,
and publish docking/descriptors before MD.


Standalone distributed Slurm PhESa submissions now retain the PhESa parent identity
and schedule collection directly on Slurm. The CLI returns after all arrays and
the collector are acknowledged; no local completion monitor is needed. Retain the
shared run directory and its owned tasks for pooled alignment references.

### Portable PheSA

With a Host API capable Core, select exactly one reference (inline SMILES,
one SDF record or an encoded descriptor) and one ordered candidate source
(inline SMILES, a SMILES file or a list of SDF files). The retained chunk
manifest is private. Check Java 21 or newer and pyocl-idor 0.8.3 or newer on
the worker. Confirm the JVM selected by the runtime in a native test.

Use the alignment manifest for pair identity. Source IDs encode port, one-based
item and physical record ordinal. The reference ID identifies the reviewed
source. Each successful pair records its own reference and candidate checksums.
The frame is input_reference_sdf after restoring both aligned structures for
an SDF reference, otherwise native_phesa_alignment. The representative reference
is unsuitable for overlaying all pairs. Only successes have a one-based
merged_record_index when merged SDF output is enabled. Retain failed rows.

The candidate search regenerates conformers. For SDF candidates with assigned
stereochemistry, the correction passes a 2D molfile with absolute
stereo to the native generator. The original SDF reference still defines the
alignment frame. The worker checks the candidate graph and assigned stereo
against native descriptor coordinates before scoring and against the final
aligned block before publication. Relative and mixed stereo groups are
unsupported. Failed checks produce a failed candidate without a score or
merged record. Recompute affected chiral SDF candidates from earlier builds.
Changing displayed coordinates alone cannot repair a score for the wrong
stereoisomer.

## Local Workbench and Host v1 profiles

The installed environment can expose ANI PSA, ANI conformers, clustering and
Dimorphite alongside PheSA. Select a molecule source in Inputs, review the
method settings and use local execution. The Workbench uses the existing
configuration models and CSV result views. Host v1 uses the same producer
through `python -m caddforge.host`. The GUI and Host profiles keep output
paths and temporary directories under producer control.

- For ANI PSA or conformers choose one SMILES, a list or a SMILES file.
  Conformer generation also accepts SDF. Stage TorchANI's ANI2x weights
  in the execution user's model cache before offline runs. Package checks
  alone do not verify weights or an accelerator. CPU qualification uses
  `device: cpu`. Generated coordinates have their own frame. Never overlay
  them on the original SDF as aligned structures.
- Read one-based `source_record` in the PSA or conformer table. In
  `ranked_conformers.csv`, `rank` starts at one for each seed in ascending
  ANI energy order. `sdf_record` identifies the exact one-based output SDF
  position. The worker also retains `ani_summary.json` for the scientific
  data independently of the CLI job record.
- Clustering accepts CSV, TSV, SMILES files or SDF. Use `source_record` for
  membership and `centroid_source_record` to join representatives. Skipped
  invalid molecules leave gaps. Names and user IDs can repeat.
- Dimorphite accepts the same input alternatives as ANI conformers. Use
  `input_index` and `variant_index` to join states to their seed. Variant
  order carries no energy ranking. The SMILES file contains no coordinates.
  Select `ignore_failed_inputs` to retain successful products in mixed runs
  and inspect failed rows in the CSV before reuse.

The installed Host tests use the frozen client. Set
`CADDFORGE_NATIVE_ANI_TEST=1` with cached weights for real CPU calculations.

For density-based clustering, label -1 denotes noise. Those rows have no
representative and are excluded from the cluster count.

For ANI PSA, relative energies are calculated in double precision before
converting Hartree to kJ/mol. Use the CSV or JSON surface definition to
distinguish corrected values from historical results.

For Dimorphite, join the CSV `input_id` to the exact reviewed record ID
(including failures). The one-based `input_index` can have gaps for skipped
SMILES lines. Successful variants use `ok` and failed inputs use `failed`.
