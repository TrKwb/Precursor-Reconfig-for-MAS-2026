# -*- coding: utf-8 -*-
"""Figures and checks for the manuscript (Asian Journal of Control version).

    python -X utf8 experiments/fig_v12.py fig2 [--fig2-run N]   # Fig. 1 (single trial) -> figs/fig2_timeseries.*
    python -X utf8 experiments/fig_v12.py fig8                  # Fig. 2 (ablation over w_s) -> figs/fig8_wsafety.*,
                                                                #   results/fig8_v12.npz  (rewrites the result file)
    python -X utf8 experiments/fig_v12.py chk                   # latch / tube check after the failure (prints only)

The target is required. Run from the repository root."""
import sys, os, copy, math, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("which", choices=["fig2", "fig8", "chk"])
ap.add_argument("--fig2-run", type=int, default=10, help="index into cc30 runs (10 = run (u,2,2)/0)")
args = ap.parse_args()
os.makedirs("figs", exist_ok=True); os.makedirs("results", exist_ok=True)
plt.rcParams.update({"font.size": 8, "font.family": "serif", "mathtext.fontset": "cm"})

def save(fig, name):
    fn = "figs/%s.pdf" % name
    fig.savefig(fn, bbox_inches="tight"); fig.savefig(fn[:-4] + ".png", dpi=150, bbox_inches="tight")
    plt.close(fig); print("saved", fn)

def wilson(k, n, z=1.959964):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * p, 100 * (c - h), 100 * (c + h)

_S = {}
def setup():
    if _S: return _S
    from masrecon.config import Cfg
    from masrecon.structure import Elements
    from masrecon.plant import Plant
    from masrecon.risk import build_calibration, risk_trace
    from masrecon.runner import run
    from masrecon.metrics import safety_stats, recovery_time
    base = Cfg(); N = base.plant.N; el = Elements(N); rc = base.risk
    _S.update(Cfg=Cfg, Plant=Plant, run=run, risk_trace=risk_trace, safety_stats=safety_stats,
              recovery_time=recovery_time, el=el, rc=rc, N=N, dt=base.plant.dt,
              rho=1.0 - rc.alpha / len(el), cr=build_calibration(base, Elements, N, runs=30))
    return _S
def mk(S, **over):
    c = S["Cfg"]()
    for k, v in over.items(): setattr(c, k, v)
    return c
def cc_runs(N):
    return [("%s/%d" % (e, tr), e, 10000 + 131 * (si + 1) + tr)
            for si, e in enumerate([("u", i, i) for i in range(1, min(N, 4))]) for tr in range(10)]
def first_flag(ks, R, rho, P, j):
    cnt = 0
    for i, a in enumerate(np.asarray(R)[:, j] > rho):
        cnt = cnt + 1 if a else 0
        if cnt >= P: return int(ks[i])
    return -1
def prep(S, e_f, seed):
    pl = S["Plant"](mk(S), S["el"], failing=[e_f], rng=np.random.default_rng(seed))
    ks, R = S["risk_trace"](pl, S["cr"], S["rc"])
    return pl, np.asarray(ks), np.asarray(R, float), pl.x0()

TP = dict(w_safety=2.0, policy_T=True, nonretreat=True, hard_barrier=True)
PROP = dict(TP, freeze_structure=True, latch_release=10)

# ------------------------------------------------------------------ Fig. 1
def fig2():
    S = setup(); el, dt, rho = S["el"], S["dt"], S["rho"]
    lab, e_f, seed = cc_runs(S["N"])[args.fig2_run]
    pl, ks, R, x0 = prep(S, e_f, seed); kf = pl.k_fail; jf = e_f[1]; i_f = jf - 1; idx = el.index[e_f]
    kd = first_flag(ks, R, rho, S["rc"].persistence, idx)
    if not (0 <= kd <= kf): print("WARNING: run %s not detected; choose another --fig2-run" % lab)
    Hs = {nm: S["run"](copy.deepcopy(pl), el, mk(S, **ov), mt, ks, R, rho, x0=x0)
          for nm, mt, ov in (("fixed", "fixed", dict(w_safety=2.0)),
                             ("post-oracle", "post", dict(w_safety=2.0)),
                             ("proposed", "prop", PROP))}
    fig, axs = plt.subplots(3, 1, figsize=(3.5, 5.0), sharex=True)
    for j in range(R.shape[1]):
        if j != idx: axs[0].plot(ks * dt, R[:, j], color="0.82", lw=0.5)
    axs[0].plot(ks * dt, R[:, idx], "k", lw=1.1, label="failing element")
    axs[0].axhline(rho, ls="--", color="k", lw=0.7, label=r"$1-\alpha_e$")
    axs[0].set_ylabel(r"$\bar r_e$"); axs[0].legend(loc="lower right", fontsize=6.5, frameon=True, framealpha=0.9)
    H = Hs["proposed"]
    kind = np.asarray(H["tube_fwd"])[:, i_f]               # tube actually used by the follower
    stop_used = np.isin(kind, ["stop", "stopdead", "reach"])
    axs[1].step(np.arange(len(stop_used)) * dt, stop_used.astype(int), where="post", color="k", lw=1)
    sh = np.asarray(H["shield"]); shv = sh[:, i_f] if sh.ndim == 2 else sh
    k_sh = np.flatnonzero(np.asarray(shv) > 0)
    axs[1].plot(k_sh * dt, np.full(len(k_sh), 0.5), "|", color="0.4", ms=7, label="shield intervention")
    axs[1].set_yticks([0, 1]); axs[1].set_yticklabels(["env", "stop"]); axs[1].set_ylim(-0.3, 1.3)
    axs[1].set_ylabel("contract"); axs[1].legend(loc="center left", fontsize=6.5, frameon=True, framealpha=0.9)
    lo = 0
    for nm, st in (("fixed", ":"), ("post-oracle", "--"), ("proposed", "-")):
        hm = np.asarray(Hs[nm]["h"], float).min(axis=1); lo = min(lo, hm.min())
        axs[2].plot(np.arange(len(hm)) * dt, hm, st, color="k", lw=1, label=nm)
    axs[2].axhspan(lo - 0.2, 0, color="0.9", lw=0); axs[2].set_ylim(lo - 0.2, None)
    axs[2].set_ylabel(r"$\min_i h_i$ [m]"); axs[2].set_xlabel("time $t$ [s]")
    axs[2].legend(loc="lower left", fontsize=6.5, frameon=False)
    for a in axs:
        a.axvline(kf * dt, color="k", lw=0.6)
        if 0 <= kd <= kf: a.axvline(kd * dt, color="k", lw=0.6, ls="-.")
    for a, t in zip(axs, "abc"): a.text(0.01, 1.02, "(%s)" % t, transform=a.transAxes, weight="bold")
    print("fig2 run %s  lead %.2f s  min h: %s" % (lab, (kf - kd) * dt if kd >= 0 else float("nan"),
          {nm: round(float(np.asarray(Hs[nm]["h"]).min()), 3) for nm in Hs}))
    save(fig, "fig2_timeseries")

# ------------------------------------------------------------------ Fig. 2
WS = [0, 0.25, 0.5, 1, 2, 4, 8]
def fig8():
    S = setup(); el, dt, rho = S["el"], S["dt"], S["rho"]; rows = []; shown = False
    for ri, (lab, e_f, seed) in enumerate(cc_runs(4)):
        pl, ks, R, x0 = prep(S, e_f, seed); kf = pl.k_fail
        kd = first_flag(ks, R, rho, S["rc"].persistence, el.index[e_f]); miss = not (0 <= kd <= kf)
        for ws in WS:
            H = S["run"](copy.deepcopy(pl), el, mk(S, w_safety=ws), "prop", ks, R, rho, x0=x0)
            ck = H.get("crit_kept")
            if not shown: print("crit_kept repr:", repr(ck)[:120]); shown = True
            ck = -9 if ck is None else int(np.max(np.asarray(ck)))
            rows.append((ws, ri, S["safety_stats"](H)["nviol"] > 0, miss, ck,
                         S["recovery_time"](H, kf, dt), len(H["switch"])))
        print("  fig8 %d/30" % (ri + 1), flush=True)
    A = np.array(rows, dtype=float)
    np.savez("results/fig8_v12.npz", ws=A[:, 0], run=A[:, 1], viol=A[:, 2], miss=A[:, 3],
             crit_kept=A[:, 4], rec=A[:, 5], nsw=A[:, 6])
    x = np.arange(len(WS)); rng = np.random.default_rng(0)
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.0))
    vm, vs, ret, rec, nsw = [], [], [], [], []
    for ws in WS:
        B = A[A[:, 0] == ws]; v = B[:, 2] > 0; m = B[:, 3] > 0
        vm.append(int((v & m).sum())); vs.append(int((v & ~m).sum()))
        dd = B[B[:, 4] >= 0]; ret.append((int((dd[:, 4] == 1).sum()), len(dd)))
        r = B[:, 5][np.isfinite(B[:, 5])]
        bs = [rng.choice(r, len(r)).mean() for _ in range(2000)]
        rec.append((r.mean(), *np.percentile(bs, [2.5, 97.5]))); nsw.append(B[:, 6].mean())
    print("fig8 violations per ws:", [a + b for a, b in zip(vm, vs)], " (expect 13 at ws=0, 3 at ws>=1)")
    print("fig8 miss/struct:", list(zip(vm, vs)), " retention (kept/detected):", ret)
    print("fig8 recovery mean [CI]:", [tuple(round(q, 3) for q in r) for r in rec], " switches:", nsw)
    tot = [wilson(a + b, 30) for a, b in zip(vm, vs)]
    axs[0].bar(x, [100 * a / 30 for a in vm], 0.6, color="0.8", ec="k", lw=0.5, label="precursor missed")
    axs[0].bar(x, [100 * b / 30 for b in vs], 0.6, bottom=[100 * a / 30 for a in vm], color="0.3",
               ec="k", lw=0.5, label="critical edge lost")
    axs[0].errorbar(x, [q[0] for q in tot], yerr=[[q[0] - q[1] for q in tot], [q[2] - q[0] for q in tot]],
                    fmt="none", color="k", capsize=2, lw=0.6)
    axs[0].set_ylabel("runs with violation [%]"); axs[0].legend(fontsize=6, frameon=False)
    Wr = [wilson(a, b) if b else (np.nan,) * 3 for a, b in ret]
    axs[1].errorbar(x, [q[0] for q in Wr], yerr=[[q[0] - q[1] for q in Wr], [q[2] - q[0] for q in Wr]],
                    fmt="s-", color="k", ms=3, capsize=2, lw=0.8)
    axs[1].set_ylim(0, 105); axs[1].set_ylabel("critical edge kept\nat failure [%]")
    axs[2].errorbar(x, [r[0] for r in rec], yerr=[[r[0] - r[1] for r in rec], [r[2] - r[0] for r in rec]],
                    fmt="o-", color="k", ms=3, capsize=2, lw=0.8, label="recovery (left)")
    axs[2].set_ylim(0, 4); axs[2].set_ylabel("recovery time [s]")
    a2 = axs[2].twinx(); a2.plot(x, nsw, "s--", color="0.5", ms=3, lw=0.8, label="switches (right)")
    a2.set_ylim(0, 4); a2.set_ylabel("structure switches", color="0.4")
    for a, t in zip(axs, "abc"):
        a.set_xticks(x); a.set_xticklabels([str(w) for w in WS]); a.set_xlabel(r"$w_{\mathrm{s}}$")
        a.text(0.02, 1.03, "(%s)" % t, transform=a.transAxes, weight="bold")
    fig.tight_layout(); save(fig, "fig8_wsafety")

# ------------------------------------------------------------------ check (Supporting Information S5)
def chk():
    """Campaign II, N = 4, 30 cc runs, proposed condition. After k_f: which tube does the follower use,
    is the selection feasible, and what is the state of the latch variable of the failing agent."""
    S = setup(); el, dt, rho = S["el"], S["dt"], S["rho"]
    n_bad = n_inforce = n_rel = n_old = n_before = n_never = 0
    for lab, e_f, seed in cc_runs(4):
        pl, ks, R, x0 = prep(S, e_f, seed); kf = pl.k_fail; jf = e_f[1]
        H = S["run"](copy.deepcopy(pl), el, mk(S, **PROP), "prop", ks, R, rho, x0=x0)
        kinds = set(str(s) for s in np.asarray(H["tube_fwd"])[kf:, jf - 1])
        lat = np.asarray(H["latched"]).astype(bool)[:, jf]
        in_force = bool(lat[kf - 1]) if kf > 0 else False        # latch in force at the last step before k_f
        ever = bool(lat[:kf].any())                              # latched at some step before k_f
        released = in_force and bool((~lat[kf:]).any())          # in force at k_f - 1, released after k_f
        old = bool((~lat[kf:]).any())                            # previous definition: any unlatched step after k_f
        ok = kinds <= {"stop", "stopdead", "reach"} and H["infeas"] == 0
        n_bad += (not ok); n_inforce += in_force; n_rel += released; n_old += old
        n_before += (ever and not in_force); n_never += (not ever)
        state = "in force" if in_force else ("released before k_f" if ever else "never latched before k_f")
        print(lab, sorted(kinds), "infeas", H["infeas"], "| latch at k_f-1:", state,
              "| released after k_f:", released, "| (old def.:", old, ")")
    print("runs with a non-stop tube or infeasible selection after k_f: %d of 30" % n_bad)
    print("latch in force at k_f-1: %d of 30;  of these released after k_f: %d" % (n_inforce, n_rel))
    print("latch released before k_f and not in force at k_f-1: %d;  never latched before k_f: %d" % (n_before, n_never))
    print("previous definition (any unlatched step after k_f): %d of 30" % n_old)

{"fig2": fig2, "fig8": fig8, "chk": chk}[args.which]()