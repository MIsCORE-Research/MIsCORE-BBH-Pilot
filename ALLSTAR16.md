# All-Star 16 standard NR benchmark supplement

[Open in Google Colab](https://colab.research.google.com/github/MIsCORE-Research/MIsCORE-BBH-Pilot/blob/main/allstar16.ipynb) and choose **Runtime > Run all** (CPU). The default run freshly generates MIsCORE-BBH R5 and scores its waveforms and the newly generated, stored comparison projections from all 16 original rival model variants using PyCBC match. Enable FULL_REGEN to regenerate all external model waveforms as well. No previously computed scores are used as scoring inputs.

Seven already-opened SXS geometries and two fixed inclinations per case. Three cases have 16/16 applicable models; other cases have 15, 10, 9 or 7, depending on ordinary model support. Unsupported/extrapolated cases are not counted. Each case uses the intersection of available waveform time spans for *all* eligible models and NR. The common window can truncate inspiral; this is not the original full-length, full-mode, or blind test. The original frozen R5/three ZIPs are unmodified, and the original archival benchmark remains distinct.

The standalone benchmark uses the same explicit initial parameters, l=2,3 projections, sample rate, taper, PSD, band and phase/time match implementation. The embedded projections are derived from public SXS NR; see [SXS catalog](https://data.black-holes.org/waveforms/) and simulation-specific publications referenced by ID, version, and original file SHA in the manifest. Comparator source mode time-series hashes and generation timings are recorded. The 16 external waveforms were newly generated using one CPU core under Ubuntu 24.04 in 100.7 seconds in an already-installed environment; additional setup, large surrogate downloads, and JIT can make a first-run Colab longer.

## Standalone Python
Download this folder or clone the repository. In an isolated Linux Python 3.12 environment:

```bash
python -m venv .venv
source .venv/bin/activate
python allstar16_run.py --install
# To recreate all 16 competitor waveforms, instead:
python allstar16_run.py --install --full
```

The full option creates a separate dependency environment and obtains public external model sources/data, including the pinned TEOBResumS Dali commit, pyseobnr 0.3.7, gwsurrogate 1.2.0 and LALSuite 8.0.2. Linux full regeneration needs the system build toolchain and libgsl-dev. No external package or surrogate weights are redistributed; third-party terms apply. NRSur7dq4 and NRHybSur3dq8 original datasets are downloaded through their published distributions.

Outputs: allstar16_results.csv (all 14 views and model mismatch values or explicit unsupported/failure), allstar16_model_summary.csv (per-model direct wins, losses, ties and mean mismatches), first-place view rank and runtime. Comparison projections are checked against SHA-256 before calculation. R5 is checked against the published ZIP and internal model-file manifest. The original [pilot archive](https://doi.org/10.5281/zenodo.25675461) and [license](LICENSE.md) remain unchanged. The results are internal demonstrations, not independent peer review.

Local standalone end-to-end validation: the 16-model external generation stage completed in 100.7 s; subsequently the public runner freshly generated R5 and scored all 178 comparisons from the generated external arrays in 189.89 s (about 291 s total after dependencies). The cold Colab installer and downloads may take longer. The same roster completed 164 wins, 14 losses and zero ties; all-16 common cases 94 wins / 2 losses; first-place views 11/14. The raw local result table and per-model summary are included. This is an opened-case, common-window demonstration, not an estimate of field-wide superiority. The separate full installation option has not yet been measured on a fresh Colab VM.
