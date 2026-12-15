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
results/       result files (17) + SHA256SUMS.txt
figs/          figures (PDF/PNG); the ones used in the manuscript are
               fig2_timeseries and fig8_wsafety (main text) and
               fig4_scaling, fig6_mechanism, fig7_conformal (Supporting
               Information)
tools/         sha256sums.py (hash list), lstar_check.py (reach time L* and
               sup L*)
```

## Reproducing the paper

Numbers refer to the manuscript; "S" items are in the Supporting Information.
The command-line options of each script are described by its `--help`.

| Paper item | Produced by | Result file |
|---|---|---|
| Fig. 1 (single trial) | `experiments/fig_v12.py fig2` (runs the simulation; default `--fig2-run 10` is run (u,2,2)/0) | none |
| Fig. 2 (ablation over w_s) | `experiments/fig_v12.py fig8` (210 runs; rewrites `results/fig8_v12.npz`) | `results/fig8_v12.npz`, `results/exp8_wsafety.csv` |
| Table 1 (Campaign I), Sec. 6.2 detection statistics, Table S1 (selection rule x fallback) | `experiments/exp9_remedies.py --set c1` | `results/exp9_c1.npz` |
| Table 2 (oracle lead, abrupt faults, static spacing) | `experiments/exp11_lead.py --N 4` | `results/exp11_lead.npz` |
| Table 3, violation rows (proposed, latch-reconf, post-oracle) | `experiments/exp11_lead.py --N 4`, `--N 8`, `--N 16` | `results/exp11_lead.npz`, `results/exp11_lead_N8.npz`, `results/exp11_lead_N16.npz` |
| Table 3, detection per run, mean lead time, raw FAR, selection time | `experiments/exp4_campaign2.py` | `results/exp4_campaign2.npz` |
| Table 3, threshold rank, 90% calibration band, iso-alpha | closed-form functions of n = 1200, alpha and abs(C) (Beta(l, n+1-l) quantiles; no stored result) | none |
| Sec. 6.3, (P1)-(P3) | `experiments/exp11b_check.py` (prints; nothing is stored) | uses the runs of `exp11_lead.py` |
| Sec. 6.3 and S5, run (u,2,2)/7 | `experiments/exp11c_run7.py` (prints; nothing is stored) | uses the runs of `exp11_lead.py` |
| Sec. 6.4 text numbers | `experiments/exp8_wsafety.py` | `results/exp8_wsafety.csv` |
| Sec. 5.5 and S3: braking distance, L*, margin of F_stop, sup L* | `tools/lstar_check.py [grid step]` (prints) | none |
| S5, latch variable and tube after the failure | `experiments/fig_v12.py chk` (prints) | none |
| Table S2, Fig. S2 | `experiments/exp5_mechanism.py`, `figures.py` | `results/exp5_mechanism.npy` |
| Fig. S1 | `experiments/exp2b_seltime.py`, `fig4_scaling.py` | `results/exp2b_seltime.npz` |
| Fig. S3 | `experiments/exp3b_conformal.py`, `fig7_conformal.py` | `results/exp3b_conformal.npz` |

### Names used in the manuscript and in the code

| Manuscript | condition in `exp9_remedies.py` (Tables 1, S1) / `exp11_lead.py` (Tables 2, 3) |
|---|---|
| post-oracle | `B1_post` |
| always-stop | `B2_always_stop` |
| tighten-only | `C5_tighten_only` |
| latch-held | `T_latch_stop` |
| proposed | `T_latch_rel10` |
| latch-reconf | `T_latch_reconf` (`exp11_lead.py`) |
| static | `S_static` (`exp11_lead.py`) |
| ablation (weighted, drift) | `C0_weight` |

`exp4_campaign2.py` uses its own condition names `fixed`, `post` and `prop`. There,
`prop` is the weighted selection with w_s = 2 and the invalid nominal-drift
fallback (the "ablation (weighted, drift)" condition above; its violation
counts 3/8/17 at N = 4/8/16 equal those of `C0_weight` run for run), not the
proposed latch condition `T_latch_rel10` (2/7/17).

### Other files

* `exp9_cc30.npz`, `exp9_onset.npz`, `exp9_onset_dbg.npz` (other run sets of
  `exp9_remedies.py`, `--set cc30` and `--set onset`) and
  `exp11_lead_smoke.npz` are not used for any table or figure of the
  manuscript.
* `exp9_c1.npz` also contains conditions that are not reported in the
  manuscript (`C4_twotier`, `T_latch_soft`, `C1_force_ws0`).
* `exp11_lead*.npz` and the printout of `exp11b_check.py` also contain the
  condition `T_rel10_prefail`, which is not reported in the manuscript.
* `exp1_main.py` and `exp1_ws0.py` (results `exp1.npz`, `exp1_ws0.npz`,
  `exp1_ws2.npz`) are the Campaign I experiments of an earlier version of the
  manuscript (three methods: fixed, post-oracle, proposed); they are not used
  by any current table.
* `exp8_wsafety.py` also writes `results/exp8_wsafety.npy`; it is not used by
  any figure and is not archived (`sha256sums.py verify` reports it as
  UNLISTED if it is created).
* `masrecon/plant.py` implements three failure modes (`fail_mode` = `freeze`,
  `coast`, `brake`). All results in the manuscript use the default `freeze`
  (position held, velocity zero from the failure step on); the other two are
  not used by any script here.

### Superseded scripts and cautions

* `figures.py` (its `fig2_timeseries` branch), `fig8_wsafety.py`,
  `fig5_nscale.py`, `fig1_concept.py` and `fig3_safety` (from `figures.py`)
  belong to an earlier version of the figures and are not used in the
  manuscript. Running them can overwrite `figs/fig2_timeseries.*` and
  `figs/fig8_wsafety.*` with the old versions. `figures.py` is still needed
  for Fig. S2.
* `fig_v12.py` has three targets (`fig2`, `fig8`, `chk`); the target is
  required. `fig8` rewrites `results/fig8_v12.npz`, which changes its hash
  (see below).

### Suggested order

```
python -X utf8 experiments/exp9_remedies.py --set c1
python -X utf8 experiments/exp11_lead.py --N 4
python -X utf8 experiments/exp11_lead.py --N 8
python -X utf8 experiments/exp11_lead.py --N 16
python -X utf8 experiments/exp11b_check.py
python -X utf8 experiments/exp11c_run7.py
python -X utf8 experiments/exp8_wsafety.py
python -X utf8 experiments/exp4_campaign2.py
python -X utf8 experiments/exp2b_seltime.py
python -X utf8 experiments/exp3b_conformal.py
python -X utf8 experiments/exp5_mechanism.py
python -X utf8 tools/lstar_check.py
python -X utf8 experiments/fig4_scaling.py
python -X utf8 experiments/fig7_conformal.py
python -X utf8 experiments/figures.py             # Fig. S2 only
python -X utf8 experiments/fig_v12.py fig2        # Fig. 1
python -X utf8 experiments/fig_v12.py fig8        # Fig. 2
python -X utf8 experiments/fig_v12.py chk         # S5
```

## Built-in checks

* `exp4_campaign2.py` asserts, before saving, that its N = 4 column
  reproduces the w_s = 2 column of the weight sweep (`exp8`) run for run
  in violation, violation area and recovery time. A mismatch aborts the run.
* `exp11b_check.py` prints, for every latched condition and lead setting, the
  violations, the violating pair, the reach time k_r - k_l and the runs
  inside the event of Theorem 1. The last line reports the number of runs in
  that event that violate; it must be 0.
* `fig_v12.py fig8` prints the number of violating runs per weight
  (13 at w_s = 0, 3 for w_s >= 1) as a check.
* `fig_v12.py chk` runs the 30 collision-capable runs of Campaign II (N = 4)
  in the proposed condition and prints, for each run, the tube kinds used
  after k_f, the number of infeasible selections, and the state of the latch
  variable (in force at k_f - 1, or never latched) and whether it was released
  after k_f. Expected summary: 0 of 30 runs with a non-stop tube or an
  infeasible selection; latch in force at k_f - 1 in 28 runs, of which 10
  released after k_f; 2 runs never latched. It has not been run for
  Campaign I or for N = 8, 16.
* `tools/lstar_check.py [grid step]` (default 0.1 m/s; 0.05 gives the same
  values) prints the braking distance (0.8205 m), L* = 2 steps at the nominal
  formation, the smallest margin of F_stop at the reference speed (0.883 m)
  and sup L* over speeds in [2.6, 3.2] and [2.6, 3.6] m/s for a cruising
  predecessor (two position-increment conventions) and a maximally braking
  one: 7 / 6 / 13 and 7 / 7 / 14.

## Result files and hashes

`results/SHA256SUMS.txt` lists the SHA-256 of every file in `results/`.

```
python -X utf8 tools/sha256sums.py verify
```

`verify` prints OK / FAIL / MISSING per listed file and UNLISTED for files in
`results/` that are not listed. `python -X utf8 tools/sha256sums.py write`
regenerates the list.

The hash identifies the files used for the manuscript. It does **not**
guarantee that a re-run reproduces the same bytes: NumPy's `Generator` is not
bit-reproducible across versions, and `.npz` archives embed timestamps.
Aggregate statistics are insensitive to this; individual run values may differ
slightly between environments. Fig. 1 is generated by running the simulation
and is not drawn from a stored result file; Fig. 2 additionally stores
`results/fig8_v12.npz`.

`results/fig8_v12.npz` was regenerated with `fig_v12.py fig8` on 2026-12-11
(the run that produced the manuscript figure on 2026-10-07 was not archived);
it reproduces the check values printed by the script and the published figure.

## Scope and known limitations

* One-dimensional benchmark, N <= 16 (selection-time test up to |C| = 2144).
* The failure is an abrupt stop (`freeze`): position held, velocity zero.
  Failures inside the braking envelope are not evaluated in the manuscript.
* The selection rules and fallbacks evaluated in the manuscript are listed in
  Table S1 (`exp9_remedies.py`), including forced critical edges
  (`FORCE = True`).
* The nominal-drift fallback (used when a critical edge is lost) is kept
  deliberately: it is the configuration the paper analyses as violating the
  tube condition (G2).
* The latch variable can be released after a failure, but the stop contract
  stays in force: after k_f the failed actuator is removed from the structure
  and the follower guards it with the stop tube and the stop-type shield
  (checked by `fig_v12.py chk` for Campaign II, N = 4).
* Barrier constraints are softened with a quadratic penalty; the paper makes
  no claim about the magnitude of the slack (Remark S2 and Lemma S2 of the
  Supporting Information).

## License

Code: MIT (see `LICENSE`). Result files in `results/`: CC BY 4.0.

## Citation

See `CITATION.cff`. Please cite the manuscript (reference to be added on
acceptance) and the archived release (Zenodo DOI in `CITATION.cff`).