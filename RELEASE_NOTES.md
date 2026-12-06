# SmartNeuMA v1.0.0 — Reproducibility release

Reproducibility materials for *SmartNeuMA: An Asymmetric Physics-Guided Neural Architecture with Hard Structural Constraints for Sparse Force–Displacement Curve Reconstruction* (manuscript under revision; no publication or acceptance is asserted).

- Experimental source code and data-generation scripts; three frozen synthetic benchmark datasets and their splits.
- CPU environment instructions, unified quick/full execution, and detailed gradient, core, extension and table audits.
- Verification of 28 manuscript tables and 2,108 reported numerical entries using frozen results; principal formal experiments were rerun in the historical environment as documented in the README and evidence index.
- Author-owned software: MIT; author-owned synthetic data and numerical results: CC BY 4.0, with the scope and exclusions in `LICENSE_SCOPE.md`.
- Optional external workbook: independently acquire the exact version; no third-party source or coordinate-level data redistributed.

Start with `python verify_package.py`, then `python run_reproduction.py --audit tables` after environment setup. The latter performs numerical checks without training. See README for limits, cross-environment variability and full experimental commands.

Use the named release ZIP attached to the GitHub Release for byte-level archive verification. GitHub's automatically generated source archive may have different ZIP bytes even when individual files match. Keep the release tag and attachment unchanged; use a new version for changes.
