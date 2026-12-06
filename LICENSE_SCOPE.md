# Licensing scope and third-party notices

This release uses separate licenses; the root MIT license does not license the entire mixed-material archive.

| Material | Terms |
|---|---|
| Author-owned Python source code and associated software instructions/configuration, including copies of source scripts in historical ZIPs | MIT (`LICENSE`) |
| Author-owned synthetic lattice, FEM and crimp-fiber datasets, splits, predictions, numerical results and numerical table-verification records, including corresponding numeric members of the historical ZIPs | CC BY 4.0 (`DATA_LICENSE.md`) |
| Author-computed scalar external-material error statistics, e.g. `repro/results/external.csv` and corresponding numerical summaries | CC BY 4.0 only as to the contributors' own rights in these computed statistics; no license to underlying third-party responses |
| `published_figures/` reference PDFs | Supplied for research verification and inspection; no additional blanket reuse license is granted for the artwork by this release |
| Other third-party materials, libraries, datasets, trademarks, and material not owned by the contributors | No new license is granted; original rights and terms apply |

Archives contain mixed file types. Apply the above terms to each constituent file, not to the ZIP as an undifferentiated work. Historical progress logs and provenance metadata are supplied for verification; the package does not contain the private formal acceptance ZIPs or their machine-local execution logs. No third-party package binaries are vendored; dependency names in configuration files do not change their licenses.

## External material-response source

McCulloch and Kuhl, *Automated model discovery for textile structures: The unique mechanical signature of warp knitted fabrics*, Acta Biomaterialia 189 (2024), 461–477, <https://doi.org/10.1016/j.actbio.2024.09.051>.

Upstream: <https://github.com/LivingMatterLab/CANN/tree/main/MESH/input>, file `aligned_fiber.xlsx`. The repository also requests citation of <https://doi.org/10.1016/j.cma.2022.115731> and relevant papers. No explicit permission to redistribute the workbook was confirmed. It, external coordinate-level reference/prediction arrays, external fit coefficients, and the external figure are **not distributed**. Obtain the original independently and use it only as permitted by its rights holders; `fetch_external.py` checks the exact expected SHA-256. Do not treat MIT or CC BY 4.0 here as permission to redistribute the upstream workbook or derived coordinate-level responses.

No rights are asserted in the cited third-party work. The citation metadata for SmartNeuMA refers to the software release and must not be mistaken for a published paper citation.
