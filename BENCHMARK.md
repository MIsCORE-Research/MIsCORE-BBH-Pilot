# Representative NR comparison supplement

This supplement leaves the frozen MIsCORE-BBH v0.1 pilot and its engine, weights, inverse solver, scorer and existing DOI unchanged.

[Open the benchmark in Google Colab](https://colab.research.google.com/github/MIsCORE-Research/MIsCORE-BBH-Pilot/blob/main/benchmark.ipynb) and choose **Runtime > Run all** on a CPU runtime. It freshly generates the published R5 waveform and LALSimulation IMRPhenomXPHM for seven previously opened SXS configurations selected by geometry, then evaluates both against the embedded NR reference using PyCBC's standard match. Two fixed inclinations per configuration are included. No custom scorer, no cached model outputs, and no sealed cases.

For Linux Python 3.12:
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r benchmark_requirements.txt
python benchmark_run.py
```

The public engine ZIP and internal file hashes are verified before generation. Output contains per-case NR mismatch, model generation timing and total wall time. Dependency installation and cold JIT are separate from warm generation; runtime depends on the machine.

End-to-end standalone execution on Ubuntu 24.04 / Python 3.12 / PyCBC 2.12.1 / LALSuite 8.0.2 completed 7/7 cases and all 14 fixed-view comparisons in 197.34 seconds after dependencies were installed on the validation machine. The observed R5 warm generation times ranged from approximately 15 to 266 ms. The measured local results are in benchmark_validation.csv. Colab runtime is not guaranteed to match local runtime. These opened-case results are illustrative, not a population estimate, blind validation, or independent external reproduction. Some cases are development data. The comparison uses an explicit common set of l=2,3 modes, projection, time grid, PSD, taper and band; it is not the earlier full-mode benchmark.

References: SXS simulation IDs, original source file/version/hash and initial parameters are documented in the notebook; see the [SXS catalog](https://data.black-holes.org/waveforms/) and simulation-specific publications. The embedded reference consists of derived projections of publicly available SXS NR data. Original third-party terms apply to SXS and PyCBC/LALSuite; the MIsCORE engine remains subject to its existing [research license](LICENSE.md). The original pilot archive: https://doi.org/10.5281/zenodo.25675461.
