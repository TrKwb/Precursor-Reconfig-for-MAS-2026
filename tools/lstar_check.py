"""Offline computation for Sec. 5.5 and Supporting Information S3: braking distance, reach time L*,
margin of F_stop at the reference speed, and the supremum sup L* of L* over F_env on a speed grid.
Usage: python -X utf8 tools/lstar_check.py [grid step in m/s, default 0.1]"""
import sys

# Benchmark of Sec. 6.1. Failure model: freeze (v := 0 at k_f), i.e. outside the braking envelope.
dt, c, umax, vref, delta, dmin, gam, Nh = 0.05, 1.0, 3.6, 3.0, 1.9, 1.2, 0.25, 10
a = 1 - c * dt


def step(p, v, u):
    return p + dt * v + 0.5 * dt * dt * u, a * v + dt * u


def brake(v):                      # max braking, clipped so that v_next >= 0 (Assumption 2)
    u = -umax
    return -a * v / dt if a * v + dt * u < 0 else u


def max_brake_traj(p, v, n):
    out = [p]
    for _ in range(n):
        p, v = step(p, v, brake(v)); out.append(p)
    return out


def stop_feasible(g, v):
    """Leader frozen at gap g; follower at speed v. Max braking minimises the follower position at every
    future step, hence is the best plan; check the DCBF decay h(t+1) >= (1-gam) h(t) until rest."""
    h, p = g - dmin, 0.0
    if h < 0:
        return False
    while v > 1e-12:
        p, v = step(p, v, brake(v)); hn = g - p - dmin
        if hn < (1 - gam) * h - 1e-12:
            return False
        h = hn
    return True


def env_plan_feasible(g, vf, vl, u0, n=60):
    """Envelope tube of the leader; follower applies u0 then max-brakes."""
    L = max_brake_traj(g, vl, n); p, v = 0.0, vf; h = L[0] - dmin
    for t in range(n):
        p, v = step(p, v, u0 if t == 0 else brake(v)); hn = L[t + 1] - p - dmin
        if hn < (1 - gam) * h - 1e-12:
            return False
        h = hn
    return True


def lstar(d0):
    g, v = d0, vref
    for k in range(400):
        if stop_feasible(g, v):
            return k
        pf, v = step(0.0, v, brake(v)); g += dt * vref - pf
    return None


# ---------------------------------------------------------------- grid computation of sup L*
def in_env(g, vf, vl):
    """State (g, vf, vl) lies in F_env: max braking of the follower keeps h >= 0 and the DCBF decay
    against a leader that brakes maximally."""
    return g - dmin >= 0.0 and env_plan_feasible(g, vf, vl, brake(vf))


def min_gap(pred, lo=dmin, hi=dmin + 20.0, tol=1e-9):
    """Smallest g with pred(g) True; pred is monotone in g (Lemma 3). Returns the feasible end."""
    if not pred(hi):
        return None
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if pred(mid):
            hi = mid
        else:
            lo = mid
        if hi - lo < tol:
            break
    return hi


CRUISE_EXACT = False   # False: leader advances dt*vl per step, as in lstar(); True: exact plant increment


def lstar_from(g, vf, vl, leader):
    """Number of max-braking steps of the follower until the state enters F_stop;
    leader = 'cruise' (constant speed vl) or 'brake' (max braking)."""
    for k in range(400):
        if stop_feasible(g, vf):
            return k
        pf, vf = step(0.0, vf, brake(vf))
        if leader == "cruise":
            pl = dt * vl + (0.5 * dt * dt * c * vl if CRUISE_EXACT else 0.0)
        else:
            pl, vl = step(0.0, vl, brake(vl))
        g += pl - pf
    return None


def sup_lstar(vf_rng, vl_rng, leaders=("cruise", "brake"), dv=0.1):
    """Supremum of L* over the boundary of F_env on a speed grid."""
    def grid(r):
        lo, hi = r
        return [lo + i * dv for i in range(int(round((hi - lo) / dv)) + 1)]
    best = (-1, None)
    for vf in grid(vf_rng):
        for vl in grid(vl_rng):
            g = min_gap(lambda gg: in_env(gg, vf, vl))
            if g is None:
                continue
            for mode in leaders:
                k = lstar_from(g, vf, vl, mode)
                k = 10 ** 6 if k is None else k
                if k > best[0]:
                    best = (k, (round(vf, 3), round(vl, 3), mode, round(g - dmin, 4)))
    return best


if __name__ == "__main__":
    dv = float(sys.argv[1]) if len(sys.argv) > 1 else 0.1
    p, v = 0.0, vref
    while v > 1e-12:
        p, v = step(p, v, brake(v))
    print("braking distance %.4f m" % p)
    print("L* (delta=1.9) = %d steps" % lstar(delta))
    print("nominal cruise feasible under envelope tube:", env_plan_feasible(delta, vref, vref, c * vref))
    print("nominal feasible under stop tube (max brake first):", stop_feasible(delta, vref))
    g_stop = min_gap(lambda gg: stop_feasible(gg, vref))
    print("smallest margin h in F_stop at vref: %.3f m" % (g_stop - dmin))
    for rng in ((2.6, 3.2), (2.6, 3.6)):
        for leader in ("cruise", "brake"):
            for exact in ((False, True) if leader == "cruise" else (False,)):
                CRUISE_EXACT = exact
                k, arg = sup_lstar(rng, rng, leaders=(leader,), dv=dv)
                tag = leader + (" (exact increment)" if exact else "")
                print("sup L* over speeds in [%.1f, %.1f] m/s, predecessor %s: %d steps (%.2f s)"
                      "  [grid %.3g m/s; at vf, vl, mode, h = %s]"
                      % (rng[0], rng[1], tag, k, k * dt, dv, arg))
    CRUISE_EXACT = False