# SmartNeuMA — reproducibility code and benchmark data (v1.0.0)

Companion materials for *SmartNeuMA: An Asymmetric Physics-Guided Neural Architecture with Hard Structural Constraints for Sparse Force–Displacement Curve Reconstruction* (manuscript under revision). This package contains CPU experiment code, synthetic data-generation scripts, frozen benchmark datasets and results, and numerical audits. The authors have authorized release of their own software and data under the terms below. No acceptance, publication DOI or independently verified remote repository access is asserted. The scientific results are unchanged.

**License:** author-owned software is MIT; author-owned synthetic datasets and numerical results are CC BY 4.0. See [LICENSE](LICENSE), [DATA_LICENSE.md](DATA_LICENSE.md), and [LICENSE_SCOPE.md](LICENSE_SCOPE.md) for the precise scope and third-party exclusions. [CITATION.cff](CITATION.cff) supplies project-level versioned citation metadata. [RELEASE_NOTES.md](RELEASE_NOTES.md) summarizes this version.

No manuscript, reviewer correspondence, response matrix, private formal acceptance archive or machine-local acceptance log is included. The retained historical archives contain ten original numerical progress logs; they were checked for common personal paths, email addresses and credential patterns. The archived numerical evidence and its hashes are preserved.

## Start here

Extract to a fresh folder. Existing author environment users can directly run `python run_reproduction.py --mode quick` without changing dependencies. The runner checks imports, CPU numerical primitives, package hashes, 12 archives and restores 90 frozen inputs. It never installs packages. The standard-library-only command `python verify_package.py` can also be run separately; repeated execution does not overwrite files. Legacy ZIP backslashes are normalized without modifying original archive bytes. Never edit hashes to bypass verification. Do not use `python -O` or disable assertions.

### Environment setup for new users

Preferred independently exercised version set: Python 3.13.5, NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0, PyTorch 2.10.0+cpu, Matplotlib 3.10.8. Create a separate environment (do not upgrade an existing research environment in place):

```sh
conda env create -f environment.yml
conda activate smartneuma-repro
python check_environment.py
```

Alternatively, use a fresh Python 3.13 environment and `python -m pip install -r requirements.txt`. The configuration pins direct dependencies, not a fully resolved lockfile. Fresh installation and Windows execution of this version set are not yet certified. The Linux x86_64 environment used for the STEP10.3 execution tests already had these dependencies installed. CPU execution only; no CUDA required. `check_environment.py` reports version differences without silently installing anything; successful primitive tests are not evidence of full numerical compatibility.

Recorded historical benchmark environment: Python 3.9.25, NumPy 2.0.2, pandas 2.3.3, SciPy 1.13.1, PyTorch 2.8.0+cpu, Windows 10, AMD Ryzen 7 4800H, one numerical thread. Historical plotting environment: Matplotlib 3.9.4. For the original environment, see `repro/requirements.txt`; install CPU PyTorch separately from the official CPU index. Matplotlib 3.10.8 requires Python >=3.10, so do not install that version into Python 3.9. Figures produced with other font/library versions need not match the final manuscript visually. The optional historical Taichi lattice generator used 1.7.4; do not install Taichi for normal frozen-data reproduction. It is not part of the new default environment and must not be run in the frozen source tree.

### Safe unified runner

```sh
python run_reproduction.py --list
python run_reproduction.py --mode quick
# full protocol for a selected experiment, e.g. E06:
python run_reproduction.py --mode full --confirm-full --tasks E06
# complete non-external suite, including separate generator checks:
python run_reproduction.py --mode full --confirm-full
# optional FEM generation smoke test (12 specimens):
python run_reproduction.py --mode quick --tasks E08-data
```

Each invocation creates a new `runs/<timestamp>_<mode>_<id>/` directory. Each historical computation uses a fresh copy of verified frozen inputs; only the selected output directory is cleared inside that disposable copy. Successful generated outputs are retained under each task's `output/`, logs under `run.log`; redundant copied inputs are removed. Failed workspaces are retained for diagnosis. `summary.json` reports per-task status, row counts, numerical comparisons, environment, and post-run integrity. Use a new invocation rather than modifying past results. `PASS` means the checks executed for that task passed, `REVIEW` means the selected numerical comparison exceeded its screening threshold, `FAIL` means execution/schema/check failure. REVIEW and FAIL return a nonzero exit code; do not treat them as scientific validation. Runtime logs contain local paths and must not be published without review. Default quick suite has 14 tasks, including E05 and R6 full frozen-data diagnostics and figure/table generation. R1/E06 quick tests exercise reduced core functions (5 updates, 3 test specimens); they are not runs of the original full main scripts. E01 quick retains 450 training updates for one seed with 3 evaluated curves per condition. Other quick sizes use the existing scripts' flags. No quick result replaces a paper result.

Full mode runs the original scripts with their formal defaults; tasks use their original **frozen prerequisites independently**, not newly regenerated upstream files. E08-data regenerates the dataset in isolation while E08 and E08-budget use the archived dataset and B2 outputs by design. E09 regenerates its own formal fiber dataset. E05 recomputes intervals from frozen score files; figures and historical table fragments use frozen numerical evidence. The full suite is not a fresh end-to-end pipeline replacing every upstream result. No offline timing equivalence is claimed: new timing values are hardware specific, and not subjected to equality checks. Comparisons use exact key coverage and finite metrics, and an absolute screening tolerance of 1e-4 for selected error/gradient/statistic columns in their own units; E08-data forces use 1e-8. These are conservative project screening thresholds, not journal rules or guarantees of cross-platform reproducibility. Full run checks for E07/E08/E09 include the saved paired-bootstrap tables. Not every saved field is tested. The original sources and outputs remain byte-for-byte unchanged. Separate `--tasks` runs allow review of a specific failure without repeating the full suite.

```sh
python run_reproduction.py --mode full --confirm-full --tasks external --source /path/to/aligned_fiber.xlsx
```

The external test is opt-in and subject to data rights; without `--source` the exact upstream workbook is retrieved and checked. The 11 non-external figures are reproduced from frozen evidence. Figure 1 and Figure 4 have reconstructed editable final-layout sources, not recovered historical scripts. Exact original manuscript figure PDFs are retained in `published_figures/` except the withheld external figure; regenerated PDFs are not claimed byte-identical. The table task produces 16 historical table fragments, plus additional task-specific tables produced by drawing scripts; it does not claim automatic reconstruction of all 28 final typeset manuscript tables. Do not automatically replace the manuscript figures or tables.

## Detailed formal audits and evidence (no training is needed to inspect the evidence)

```sh
# Check all final 28 tables from frozen data; no training or third-party workbook required.
python run_reproduction.py --audit tables
# Re-run selected detailed formal audits only when needed:
python run_reproduction.py --audit gradients --confirm-full
python run_reproduction.py --audit core --confirm-full
python run_reproduction.py --audit extensions --confirm-full
```

The detailed core and extension audits require the recorded historical Windows version stack; they are optional, not part of the quick default. The gradient audit can be used to investigate other environments and may return REVIEW. Use `--resume PATH` after the audit and confirmation flags to reuse an existing audit run (for gradients, an existing full E02 run). Never reuse a different package version's incomplete workspaces. Logs/acceptance archives produced by these commands contain machine-local paths and are for private verification only. The generic full runner remains available for individual tasks and other operating systems, with the more limited metric screens documented above.

- `gradients`: 15 runs, 6,750 steps, 30 reconstruction records; checks all saved gradient fields, cosine signs, counts and summaries against the frozen results.
- `core`: R1 benchmark/report (not the legacy separate diagnostics timing), E01, E03, E04, E07; captures all 210,800 prediction rows (3,162,000 ordinates), verifies observed noise, independently recomputes errors and shape indicators, checks 16 historical representative arrays, recomputes E05 on the fresh scores, and audits the 14 related final tables. CPU timings are recorded separately and are not equality-gated. Full historical prediction arrays for E01/E03/E04/E07 were not retained.
- `extensions`: E08-B2/B3 and E09, 105,000 rows (1,925,000 ordinates); complete stored prediction comparisons, numerical/shape checks, 74 paired intervals and 10 related tables. E09 regenerates its dataset; E08-B2 uses the frozen FEM data; E08-B3 uses its original frozen B2 prerequisite and checks the fresh B2 anchors against it.
- `tables`: checks 28 tables and 2,108 numerical items against their original printed precision (1,173 core items, 703 extension items, 232 other items). This is numerical verification, not automatic regeneration of the 28 final LaTeX tables. For the frozen-only command, columns named fresh are populated by the frozen inputs; no claim of a new training run is made. All 20 historical timing entries are checked against their frozen values, not new timing equality.

`evidence/formal_evidence_index.json` records the three independently examined Windows acceptance archives' SHA-256 hashes, member hashes and result summaries. The source acceptance ZIPs and runtime logs are not distributed in this release, to avoid duplication and personal paths; they remain in the authors' private archive. `evidence/core_table_checks.csv`, `extension_table_checks.csv`, `remaining_table_checks.csv`, and `table_audit.json` contain the integrated numeric verification against the final manuscript source fingerprints. S10 is independently aggregated from frozen E06 scores (prior Linux full run passed); S11 is independently derived from the accepted E02 steps; S12 uses the historical full-information diagnostic; S13 uses frozen author-computed external scalar errors (the external five-seed training was separately rerun with an exact local workbook). These are different evidence types and do not imply that all historical experiments were newly rerun in the same batch. The source files and computed values are identified by the table manifests and experiment map. The paper itself is not bundled.

In the historical Windows stack, all eight formal core/extension tasks reproduced their checked numerical error fields; E02 reproduced four core files byte for byte; all three extension prediction NPZ files and the E09 dataset NPZ were byte-identical. All 122 paired comparisons across E05/E07/E08/E09 were covered by the formal audits. Independent recalculation of floating-point metrics may show rounding-level differences. The 14-task quick suite also passed in that historical Windows stack. E06 was fully rerun in the newer Linux environment, and E05/R6 were fully recomputed in Windows. The full historical lattice and FEM datasets were not regenerated during the formal audit. No guarantee of byte-identical results on different software/hardware is made.

The release `repro/report.py` now guards its optional external-result console print. The original and patched hashes are recorded in `release_provenance.json`; no numerical computation was changed. The correction applies to both the generic and detailed core runners. No separate recovery patch is needed for new runs.

## Evidence and experiment map

All experiment scripts are in `repro/`. Eleven original ZIPs remain byte-identical; `report_verified.zip` is a filtered numerical-only archive with its own new hash, and `release_provenance.json` records the original hash and hashes of all four retained numerical members. The E07 drawing entry now checks the filtered archive. `materialize.json` maps deduplicated files to exact members. Original archives are retained by the authors.

| Evidence | Scripts | Frozen results |
|---|---|---|
| Main lattice benchmark | benchmark.py, diagnostics.py, report.py | fem_fabric_dataset.csv, results/ |
| E01 accuracy and latency | supplement_trf.py | supplement_trf_results/ |
| E02 gradients | supplement_gradients.py | supplement_gradients_results/ |
| E03 affine/ridge | supplement_simple.py | supplement_simple_results/ |
| E04 capacity/penalty | supplement_ablation.py | supplement_ablation_results/ |
| E05 paired uncertainty | supplement_statistics.py | supplement_statistics_results/ |
| E06 layout | supplement_layouts.py | supplement_layouts_results/ |
| E07 GNN/Transformer | supplement_structured.py | supplement_structured_results/ |
| E08 FEM | e08_membrane_pilot.py, e08_membrane_dataset.py, e08_membrane_train.py, e08_membrane_budget.py | e08_membrane_*_results/ |
| E09 crimp | e09_crimp_pilot.py, e09_crimp_train.py | e09_crimp_*_results/ |
| External profiles | external_profiles.py, r7_external_family_diagnostic.py | results/external.csv (author-computed scalar errors only); optional local rerun |
| Model mismatch/noise | r6_mismatch_noise_diagnostic.py | r6_mismatch_noise_results/ |
| Tables | draw_final_tables.py and E07/E08/E09 drawing scripts | frozen numerical summaries |

Lattice: 2000 curves, 1500/300/200 split (20261127); E08: 1000, 750/150/100 (82029); E09: 2000, 1500/300/200 (93003). Five main seeds 13,29,43,67,89; E06 uses three. Full-information fits are diagnostic only; Dense-Ridge uses privileged clean dense labels. CPU timing is hardware-specific. Standalone trained weights were not present in the supplied archives; training scripts and frozen predictions support reproduction.

## Optional external test: source and rights

McCulloch and Kuhl, Automated model discovery for textile structures: The unique mechanical signature of warp knitted fabrics, Acta Biomaterialia 189 (2024) 461–477, https://doi.org/10.1016/j.actbio.2024.09.051. Source: https://github.com/LivingMatterLab/CANN/tree/main/MESH/input ; the repository requests citation of https://doi.org/10.1016/j.cma.2022.115731 and relevant papers. No explicit workbook redistribution license was confirmed. Raw workbook, frozen coordinate-level external predictions/reference curves, external fit coefficients and external figure PDFs are excluded. Scalar error statistics calculated by the authors are retained; they do not contain raw response ordinates. No new license is asserted over third-party data. Use source data only as permitted by its rights holders. Obtain any necessary permission before redistribution.

```sh
python reproduce_external.py
# or, if upstream access fails, with an independently obtained exact workbook:
python reproduce_external.py --source /path/to/aligned_fiber.xlsx
```

This optional workflow downloads/verifies the original workbook (SHA-256 408bf3d5c50a3062c9371c0a238deba65d13fc260a42bb67c824d33bb817cc28), trains the original five scalar models, computes eight normalized profiles and the external diagnostic, and creates a local external plot. It operates in `external_check/` rather than overwriting frozen results. Exact historical predictions are not included, so the optional rerun is not a byte-exact frozen external replay. Compare regenerated scores against `repro/results/external.csv`; no guaranteed cross-platform equality. A local test using the exact archived workbook (not a live download) completed in Python 3.13.5, NumPy 2.3.5, SciPy 1.17.0, pandas 2.2.3, PyTorch 2.10.0 CPU, Matplotlib 3.10.8. All 120 score records matched by profile/seed/model; max absolute discrepancies in percentage points: SmartNeuMA 6.75e-6, TRF 7.99e-15, PCHIP 0. Upstream availability and network retrieval require separate verification. Do not publish downloaded or derived coordinate-level data as part of the code repository. `fetch_external.py --source PATH` can verify a local workbook independently.

## Known reproduction boundary

The original optional `generate_dataset.py` uses Taichi (historical version 1.7.4) and writes a new CSV; the historical seed was not recorded and parallel updates do not guarantee deterministic regeneration. Use the frozen lattice CSV for the reported benchmark. Never launch original scripts directly in `repro/` if they write outputs; use the unified runner. In Linux STEP10.3 tests the default quick suite passed all 14 tasks. Full E06 and E09 pilot passed the selected numerical comparison. E02 full training completed but the strict cross-version gradient comparison flagged REVIEW (maximum summary gradient-norm difference 2.24203e-4; maximum hidden-error difference 0.00138790 percentage points; negative-cosine fraction unchanged). Do not widen tolerance or replace the original evidence. The subsequent historical Windows run reproduced all four E02 core output files byte for byte. Cross-environment differences remain documented. The historical Windows stack subsequently reproduced the core and extension experiments and E02; see the formal evidence section above. Complete FEM regeneration, fresh installation and reviewer access are not certified.

## Versioned release and safe use

The v1.0.0 package was prepared from the verified STEP10.4D distribution, not from a used working directory. The original author-private evidence remains separate. Do not commit generated `runs/`, `external_check/`, local workbook files, credentials, personal logs or acceptance archives. Preserve `.gitattributes` and the `SHA256.json` file; line-ending conversion changes frozen file hashes. Use Git rather than editing or re-saving protected files via the GitHub web editor. The named versioned release ZIP is the exact distribution; GitHub's automatically generated source archive can differ at the ZIP container level. Individual file hashes are checked by `verify_package.py`.

The package is prepared for the authorized GitHub release. Repository visibility, the actual URL, tag and public download must be verified after upload; no remote access test is claimed here. Live upstream workbook retrieval remains network-dependent and was not independently confirmed at package preparation. The historical archive SHA-256 and packaging changes are recorded in `release_provenance.json`. No scientific data or computation scripts changed in this packaging step.
