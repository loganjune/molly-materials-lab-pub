LiPS-25 data provenance
=======================

Molly Materials Lab uses LiPS-25 as an external benchmark dataset. The dataset and original benchmark files are not vendored into this repository.

- Source: https://github.com/nfragapane/lips-25
- Dataset release: 1.0.0 (2025-07-08)
- Pinned upstream commit: ``78c7bfa8519b5b40976aa3c779b198be6d482308``
- Paper: N. L. Fragapane and V. L. Deringer, “Li–P–S Electrolyte Materials as a Benchmark for Machine-Learned Interatomic Potentials,” *J. Chem. Theory Comput.* 22 (2026), 3646–3659.
- DOI: https://doi.org/10.1021/acs.jctc.5c02006

The upstream repository provides the dataset, predefined splits, benchmark notebooks, LAMMPS inputs, and citation metadata. Users should review and comply with the upstream terms and cite the dataset and paper when using the materials benchmark.

``molly-lips-fetch`` downloads only the required upstream files and verifies their SHA-256 hashes before moving them into place. The generated audit and benchmark reports preserve those hashes. The published fine-tuned MACE-OMat repeat-1 checkpoint is likewise fetched from the pinned upstream commit and is not redistributed in this repository.
