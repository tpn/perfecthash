# Citing PerfectHash

Please cite the version that produced your results. For example, a
publication using the 1.0.0 release could cite the software as follows.

> Nelson, Trent. *PerfectHash*. Version 1.0.0, 2026.
> [Source and release artifacts](https://github.com/tpn/perfecthash/releases/tag/v1.0.0).

The [README](README.md#citing-perfecthash) includes a BibTeX example.
GitHub's **Cite this repository** feature reads [CITATION.cff](CITATION.cff).
Check that the version in the exported record matches the release you used.

## Identifying the source

- For a published build, link the exact [release tag](https://github.com/tpn/perfecthash/releases)
  and give the artifact name. Keep the `rc` suffix for a release candidate.
  If you used the Rust bindings, also record the crate version.
- For a development build, report `git rev-parse HEAD` and describe local
  changes. Record `ph --version` when using the Python package.
- If the release notes include a verified Software Heritage identifier
  beginning with `swh:1:rel:`, copy it in full. It identifies the archived
  annotated tag. The commit, the archive snapshot and other releases each
  have distinct identifiers. See the [archive verification steps](skills/perfecthash-release-engineering/SKILL.md#release-workflow).

## Reproducing a benchmark

Include enough information for someone else to repeat both runs.

- Identify the baseline and candidate revisions, build profiles, compiler
  flags, operating system, processor, thread count and affinity. For GPU
  runs, include the device model and count, driver and toolkit.
- Name the key corpus or publish the generator and seed. Give the key
  count, width and ordering, the hash, algorithm, table dimensions,
  solve budget and selected backend.
- Separate construction, compilation, transfer and lookup times. Give the
  batch size, hit rate, exact or unchecked mode, warm-up, repetitions,
  units and summary statistic. Report failures and timeouts.
- For bits per key, say whether verification keys, remapping and values
  are included. Link the commands and raw results where possible.

The [benchmark browser](https://perfecthash.trent.me/benchmarks/) can help
you locate a comparison. Cite the specific dataset and configuration so
readers can recover it as new results arrive.
