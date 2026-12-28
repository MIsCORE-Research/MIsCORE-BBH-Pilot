# MIsCORE-BBH v0.1 — Pilot
Waveform generation, inverse inference, and waveform scoring. The companion manuscript is forthcoming.

## Research artifacts
- [Waveform model](MIsCORE-BBH-Waveform-v0.1.zip) — portable frozen 12-mode waveform generator and reproduction evidence. Engine files/weights unchanged from the private frozen archive; distribution documentation refreshed.
- [Inverse solver](MIsCORE-BBH-Inverse-v0.1.zip) — separate physics-informed observational inverse solver (public GWOSC inputs required).
- [Scorer](MIsCORE-BBH-Scorer-v0.1.zip) — standalone canonical v2.1 scorer; 48 synthetic comparison metrics matched the archived reference exactly.

## Waveform benchmark
![Waveform benchmark](MIsCORE-BBH-Benchmark-v0.1.png)

790 newly generated waveforms. In the core, 572 wins and 185 losses against the strongest eligible external model across 757 official-range, fair-length cases; no ties. The cumulative replay includes development cases and mixed external-score provenance (see waveform archive). The original locked new 100-case holdout was 66 wins and 34 losses, mean mismatch 0.081814%. These are internal results, not peer-reviewed or an independent external verification.

## Reproduce
[Run the waveform smoke test on Colab](https://colab.research.google.com/github/MIsCORE-Research/MIsCORE-BBH-Pilot/blob/main/reproduce.ipynb), or extract the waveform ZIP and follow the README. The notebook verifies the ZIP hash and runs two synthetic cases. To reproduce inverse/scorer experiments, follow their respective READMEs. The observatory is not part of this distribution.

See [LICENSE.md](LICENSE.md) for permitted noncommercial research use. Third-party software/data retain their own terms.

This research was completed on 26 December 2026, my daughter’s birthday. I love you, Miso.

## Representative NR comparison supplement

[Run the NR comparison on Google Colab](https://colab.research.google.com/github/MIsCORE-Research/MIsCORE-BBH-Pilot/blob/main/benchmark.ipynb) or use the [standalone Python benchmark](benchmark_run.py). Seven opened SXS geometries, two fixed inclinations, and standard PyCBC mismatch versus IMRPhenomXPHM. See [benchmark instructions and limits](BENCHMARK.md). The frozen pilot engine and existing three archives are unchanged.

## All-Star 16 standard comparison

[Run all 16 models on Colab](https://colab.research.google.com/github/MIsCORE-Research/MIsCORE-BBH-Pilot/blob/main/allstar16.ipynb) or use [Python instructions](ALLSTAR16.md). The common-range comparison includes 16 variants from the original roster, seven representative cases and two inclinations. Fast replay or full regeneration is selectable; all scores and unsupported statuses are shown. The original pilot is unchanged.
