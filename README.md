# Precursor-Reconfig-for-MAS-2026

Code, results and figures for the manuscript

> "Precursor-Triggered Reconfiguration of Safety Contracts and Communication
> Structures for Safe Recovery in Multi-Agent Systems"
> (Tohru Kawabe; submitted to Asian Journal of Control)

Pure Python (NumPy + matplotlib only). One-dimensional formation-keeping
benchmark, split-conformal precursor detection, Kruskal structure selection,
Jacobi-type DMPC with discrete-time CBF constraints, latched safety contract
and one-step shield.

## Environment (as used for the reported results)

| item | version |
|---|---|
| OS | Windows 11 |
| CPU | Intel Core i7-12700 (2.10 GHz), single thread, 32 GB RAM |
| Python | 3.14.7 |
| NumPy | 2.5.3 |
| matplotlib | 3.11.2 |

```
pip install -r requirements.txt
```

Run every script from the repository root, with UTF-8 forced
(`python -X utf8 ...` or `PYTHONUTF8=1`); on Windows the default code page
(CP932) breaks the log output.

## Repository layout

```
masrecon/      core library (config, structure, plant, risk, qp, select,
               control, runner, metrics)
experiments/   experiment and plotting scripts
results/       result files used in the paper + SHA256SUMS.txt
figs/          figures (PDF/PNG); the ones used in the manuscript are
               fig2_timeseries, fig8_wsafety (main text) and
               fig4_scaling, fig6_mechanism, fig7_conformal (Supporting
               Information)
tools/         sha256sums.py (write / verify the hash list)
```

## Reproducing the paper

Numbers refer to the manuscript; "S" items are in the Supporting Information.
The command-line options of each script are described by its `--help`.

| Paper item | Produced by | Result file |
|---|---|---|
| Fig. 1 (single trial) | `experiments/fig_v12.py fig2` (runs the simulation; default `--fig2-run 10` is run (u,2,2)/0) | none |
| Fig. 2 (ablation over w_s) | `experiments/fig_v12.py fig8` (210 runs) | `results/fig8_v12.npz` |
| Table 1 (Campaign I) | `experiments/exp1_main.py` | `results/exp1.npz` |
| Table 1 / Sec. 6.2 (w_s = 0) | `experiments/exp1_ws0.py` | `results/exp1_ws0.npz`, `results/exp1_ws2.npz` |
| Table 2 (oracle lead, abrupt faults, static spacing) | `experiments/exp11_lead.py --N 4` | `results/exp11_lead.npz` |
| Table 3, violation and detection rows | `experiments/exp11_lead.py --N 8`, `--N 16` (and `--N 4`) | `results/exp11_lead.npz`, `results/exp11_lead_N8.npz`, `results/exp11_lead_N16.npz` |
| Table 3, threshold rank, FAR, calibration band and iso-alpha rows | `experiments/exp4_campaign2.py` | `results/exp4_campaign2.npz` |
| Sec. 6.3, (P1)-(P3) | `experiments/exp11b_check.py` (prints; nothing is stored) | uses the runs of `exp11_lead.py` |
| Sec. 6.4 text numbers | `experiments/exp8_wsafety.py` | `results/exp8_wsafety.csv` |
| Table S1 (selection rule x fallback) | `experiments/exp9_remedies.py` (run set c1) | `results/exp9_c1.npz` |
| Table S2, Fig. S2 | `experiments/exp5_mechanism.py`, `figures.py` | `results/exp5_mechanism.npy` |
| Fig. S1 | `experiments/exp2b_seltime.py`, `fig4_scaling.py` | `results/exp2b_seltime.npz` |
| Fig. S3 | `experiments/exp3b_conformal.py`, `fig7_conformal.py` | `results/exp3b_conformal.npz` |

Other result files (`exp9_cc30.npz`, `exp9_onset.npz`, `exp9_onset_dbg.npz`,
`exp11_lead_smoke.npz`) are produced by the scripts above but are not used for
any table or figure of the manuscript.

`exp8_wsafety.py` also writes `results/exp8_wsafety.npy`; it is not used by
any figure and is not archived.

### Superseded scripts and cautions

* `figures.py` (its `fig2_timeseries` branch), `fig8_wsafety.py`,
  `fig5_nscale.py`, `fig1_concept.py` and `fig3_safety` (from `figures.py`)
  belong to an earlier version of the figures and are not used in the
  manuscript. Running them can overwrite `figs/fig2_timeseries.*`,
  `figs/fig8_wsafety.*` and `figs/fig5_nscale.*` with the old versions.
  `figures.py` is still needed for Fig. S2.
* `fig_v12.py` has four targets (`fig1`, `fig2`, `fig5`, `fig8`). Only `fig2`
  and `fig8` are used in the manuscript. Always give the target explicitly;
  running it without an argument also regenerates the unused `fig1` and
  `fig5`.

### Suggested order

```
python -X utf8 experiments/exp1_main.py           # ~4 min, 600 runs
python -X utf8 experiments/exp1_ws0.py
python -X utf8 experiments/exp8_wsafety.py
python -X utf8 experiments/exp4_campaign2.py
python -X utf8 experiments/exp2b_seltime.py
python -X utf8 experiments/exp3b_conformal.py
python -X utf8 experiments/exp5_mechanism.py
python -X utf8 experiments/exp9_remedies.py       # run sets: see --help
python -X utf8 experiments/exp11_lead.py --N 4
python -X utf8 experiments/exp11_lead.py --N 8
python -X utf8 experiments/exp11_lead.py --N 16
python -X utf8 experiments/exp11b_check.py
python -X utf8 experiments/fig4_scaling.py
python -X utf8 experiments/fig7_conformal.py
python -X utf8 experiments/figures.py             # Fig. S2 only
python -X utf8 experiments/fig_v12.py fig2        # Fig. 1
python -X utf8 experiments/fig_v12.py fig8        # Fig. 2
```

## Built-in checks

* `exp4_campaign2.py` asserts, before saving, that its N = 4 column
  reproduces the w_s = 2 column of the weight sweep (`exp8`) run for run
  in violation, violation area and recovery time. A mismatch aborts the run.
* `exp1_main.py` draws the initial condition once and passes it to all
  methods, so the paired tests are valid.
* `fig_v12.py fig8` prints the number of violating runs per weight
  (13 at w_s = 0, 3 for w_s >= 1) as a check.

## Result files and hashes

`results/SHA256SUMS.txt` lists the SHA-256 of every file in `results/`.

```
python -X utf8 tools/sha256sums.py verify
```

The hash identifies the files used for the manuscript. It does **not**
guarantee that a re-run reproduces the same bytes: NumPy's `Generator` is not
bit-reproducible across versions, and `.npz` archives embed timestamps.
Aggregate statistics are insensitive to this; individual run values may differ
slightly between environments. Figs. 1 and 2 are generated by running the
simulations and are not drawn from a stored result file (Fig. 2 additionally
stores `results/fig8_v12.npz`).

## Scope and known limitations

* One-dimensional benchmark, N <= 16 (selection-time test up to |C| = 2144).
* The selection rules and fallbacks evaluated in the manuscript are listed in
  Table S1 (`exp9_remedies.py`), including forced critical edges
  (`FORCE = True`).
* The nominal-drift fallback (used when a critical edge is lost) is kept
  deliberately: it is the configuration the paper analyses as violating the
  tube condition (G2).
* Barrier constraints are softened with a quadratic penalty; the paper makes
  no claim about the magnitude of the slack (Remark S2 and Lemma S2 of the
  Supporting Information).

## License

Code: MIT (see `LICENSE`). Result files in `results/`: CC BY 4.0.

## Citation

See `CITATION.cff`. Please cite the manuscript (reference to be added on
acceptance) and the archived release (Zenodo DOI in `CITATION.cff`).