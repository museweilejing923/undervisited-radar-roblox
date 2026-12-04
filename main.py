#!/usr/bin/env python3
"""Undervisited Radar: rank eligible games by breakout probability.

Reads snapshot JSON files from /input/<id>.in and writes /output/<id>.out
with {"ranked": [...]} (at most 10 ids, visits < 25000 only).

Model: per-game features from the 14-day visit series (level, robust log
growth slope, spike and persistence signals), a 30-day saturating-growth
projection, and platform drift from established games. Two fitted scorers
(logistic regression on breakout, ridge regression on log final visits)
are blended, shifted by platform drift, and the number of picks is chosen
to maximise expected test points under the scoring rule.
"""
import json
import math
import os
import sys

W = [1.0 / math.log2(i + 2) for i in range(10)]
DEN = [sum(W[:n]) for n in range(11)]

LOG_FEATS = ["proj20", "proj20_med", "med3_vs_need", "slope_ts", "slope_w", "slope_r",
             "growth_ratio", "fav_rate", "sess", "spike_last", "max_share", "post_ratio",
             "log_dsr", "is_launch", "is_new", "plat_drift", "slope_x_fav", "slope_x_sess",
             "up_frac", "log_visits", "last1_vs_med3", "days_since_max", "resid_std",
             "fit_r2", "pct_slope_ts", "pct_fav_rate", "pct_sess", "top_slope_mean",
             "frac_growing", "new_x_level", "new_x_fav", "new_x_sess", "launch_level",
             "log_last1", "recent_share", "slope_shrunk", "new_x_slope", "g_req",
             "g_margin", "g_margin_raw", "visits_x_level", "persist_x_slope", "proj12",
             "proj30"]
LOG_MU = [-2.297464, -2.323939, -3.346521, 0.0081, 0.020855, 0.015292, 0.191909,
          0.052467, 13.89871, 1.751534, 0.205903, 0.719861, 3.572775, 0.056344,
          0.143656, 0.008036, 0.005381, 0.01552, 0.455682, 8.060291, 0.028252,
          5.462796, 0.241208, 0.384771, 0.5, 0.5, 0.5, 0.212414, 0.216774, 0.840115,
          0.075303, 0.192133, 0.324591, 4.727516, 0.351745, 0.006082, 0.000541,
          0.275445, -0.269363, -0.267345, -2.597703, 0.020901, -2.358097, -2.247297]
LOG_SD = [1.453672, 1.451143, 1.560957, 0.093, 0.108917, 0.151009, 0.820806, 0.029847,
          7.748136, 3.721848, 0.183199, 0.207242, 1.581743, 0.230585, 0.35074, 0.018643,
          0.055084, 0.153554, 0.193915, 1.31499, 0.438973, 4.712191, 0.214997, 0.33523,
          0.290169, 0.290169, 0.290169, 0.056543, 0.104747, 2.087804, 0.21821, 0.551369,
          1.350841, 1.571009, 0.266428, 0.055796, 0.066535, 0.124353, 0.141383, 0.160778,
          1.108438, 0.204375, 1.35996, 1.536898]
LOG_W = [-5.793957, 0.171068, 0.221979, 0.207314, 0.064944, -0.556929, -0.243862,
         0.665633, -0.23798, -0.395707, -0.439576, 0.818616, -0.190703, 0.066258,
         -0.013826, 0.158284, -0.201935, -0.249744, 0.165833, -0.162427, 0.212954,
         0.364037, 0.118069, -1.489641, -0.371491, 0.093832, 0.864841, 0.62723,
         0.044348, 0.926776, -0.260088, 0.178028, 0.178628, 0.221391, 0.38024,
         -0.433725, 1.028694, -0.101578, 0.029187, 0.380296, 0.014991, 0.088073,
         0.057284, 0.088872, 0.23056]

RIDGE_FEATS = ["log_med3", "log_ewma", "slope_ts", "slope_r", "growth_ratio", "fav_rate",
               "sess", "spike_last", "max_share", "post_ratio", "log_dsr", "is_launch",
               "plat_drift", "slope_x_fav", "slope_x_sess", "up_frac", "log_visits",
               "last1_vs_med3", "days_since_max", "log_last1"]
RIDGE_MU = [4.699264, 4.768106, 0.0081, 0.015292, 0.191909, 0.052467, 13.89871,
            1.751534, 0.205903, 0.719861, 3.572775, 0.056344, 0.008036, 0.005381,
            0.01552, 0.455682, 8.060291, 0.028252, 5.462796, 4.727516]
RIDGE_SD = [1.531144, 1.554303, 0.093, 0.151009, 0.820806, 0.029847, 7.748136,
            3.721848, 0.183199, 0.207242, 1.581743, 0.230585, 0.018643, 0.055084,
            0.153554, 0.193915, 1.31499, 0.438973, 4.712191, 1.571009]
RIDGE_W = [9.011081, 0.4609, -0.417149, 0.130216, -0.197698, 0.128536, 0.047873,
           0.03792, -0.151192, 0.200809, 0.235922, -0.120553, 0.012789, 0.056692,
           0.098997, 0.021066, 0.070183, 0.818584, 0.025585, 0.030489, 0.456353]
RIDGE_SIGMA = 0.518493
DRIFT_SHIFT = 40.0
DRIFT_REF = 0.005


def median(vals):
    s = sorted(vals)
    n = len(s)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return float(s[mid])
    return 0.5 * (s[mid - 1] + s[mid])


def mean(vals):
    return sum(vals) / len(vals) if vals else 0.0


def ols_slope(y):
    m = len(y)
    if m < 2:
        return 0.0
    tm = (m - 1) / 2.0
    ym = mean(y)
    num = sum((i - tm) * (y[i] - ym) for i in range(m))
    den = sum((i - tm) ** 2 for i in range(m))
    return num / den if den > 0 else 0.0


def theil_sen(y):
    m = len(y)
    if m < 2:
        return 0.0
    sl = []
    for i in range(m):
        for j in range(i + 1, m):
            sl.append((y[j] - y[i]) / (j - i))
    return median(sl)


SAT = {tau: [tau * (1.0 - math.exp(-t / tau)) for t in range(1, 31)]
       for tau in (12.0, 20.0, 30.0)}


def proj_log_ratio(visits, level, slope_ts, tau):
    level = max(level, 1.0)
    g = min(max(slope_ts, -0.2), 0.35)
    tot = level * sum(math.exp(g * s) for s in SAT[tau])
    return math.log(max(visits + tot, 1.0) / 100000.0)


def required_growth(need, level):
    level = max(level, 1.0)
    target = max(need, 0.0) / (level * 30.0)

    def mult(g):
        return sum(math.exp(g * s) for s in SAT[20.0]) / 30.0

    lo, hi = -0.3, 0.6
    if target <= mult(lo):
        return lo
    if target >= mult(hi):
        return hi
    for _ in range(24):
        mid = 0.5 * (lo + hi)
        if mult(mid) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def game_features(g, drift):
    d = [float(x) for x in (g.get("daily_visits") or [])]
    n = len(d)
    visits = float(g.get("visits") or 0)
    favs = float(g.get("favorites") or 0)
    sess = float(g.get("avg_session_min") or 0.0)
    try:
        dsr = int(g.get("days_since_release") or max(n, 1))
    except (TypeError, ValueError):
        dsr = max(n, 1)
    if n == 0:
        d = [0.0]
        n = 1
    eff_len = min(n, dsr) if dsr >= 1 else n
    eff = d[n - eff_len:] if eff_len >= 1 else d
    m = len(eff)
    y = [math.log(v + 1.0) for v in eff]
    last3 = mean(eff[-3:])
    last1 = eff[-1]
    first3 = mean(eff[:3])
    ew = eff[0]
    for v in eff[1:]:
        ew = 0.35 * v + 0.65 * ew
    slope = ols_slope(y)
    slope_ts = theil_sen(y)
    slope_r = ols_slope(y[-7:]) if m >= 3 else slope
    mx = max(eff)
    med = median(eff)
    ssum = sum(eff)
    imax = eff.index(mx)
    after = eff[imax + 1:]
    post_ratio = (mean(after) / mx) if after and mx > 0 else 1.0
    up_frac = mean([1.0 if eff[i] > eff[i - 1] else 0.0 for i in range(1, m)]) if m > 1 else 0.0
    fav_rate = favs / max(visits, 1.0)
    need = 100000.0 - visits
    med3 = median(eff[-3:])
    if m >= 3:
        spike_last = last1 / (median(eff[:-1]) + 1.0)
    else:
        spike_last = 1.0
    is_launch = 1.0 if dsr <= 2 else 0.0
    is_new = 1.0 if dsr <= 5 else 0.0
    if m >= 3:
        tm = (m - 1) / 2.0
        ym = mean(y)
        den = sum((i - tm) ** 2 for i in range(m))
        b = sum((i - tm) * (y[i] - ym) for i in range(m)) / den if den > 0 else 0.0
        a0 = ym - b * tm
        resid = [y[i] - (a0 + b * i) for i in range(m)]
        rm = mean(resid)
        resid_std = math.sqrt(mean([(r - rm) ** 2 for r in resid]))
        ss = sum((v - ym) ** 2 for v in y)
        fit_r2 = 1.0 - sum(r * r for r in resid) / ss if ss > 1e-9 else 0.0
        wts = [math.sqrt(v + 1.0) for v in eff]
        wsum = sum(wts)
        tw = sum(wts[i] * i for i in range(m)) / wsum
        yw = sum(wts[i] * y[i] for i in range(m)) / wsum
        wden = sum(wts[i] * (i - tw) ** 2 for i in range(m))
        slope_w = (sum(wts[i] * (i - tw) * (y[i] - yw) for i in range(m)) / wden
                   if wden > 0 else slope)
    else:
        resid_std, fit_r2, slope_w = 0.5, 0.0, slope
    slope_shrunk = slope_ts * m / (m + 4.0)
    g_req = required_growth(need, ew)
    persist = fav_rate * 10.0 + sess / 10.0
    f = {
        "visits": visits,
        "log_visits": math.log(visits + 1.0),
        "log_last3": math.log(last3 + 1.0),
        "log_last1": math.log(last1 + 1.0),
        "log_ewma": math.log(ew + 1.0),
        "log_med3": math.log(med3 + 1.0),
        "slope_ts": slope_ts,
        "slope_w": slope_w,
        "slope_r": slope_r,
        "growth_ratio": math.log((last3 + 1.0) / (first3 + 1.0)),
        "spike_last": spike_last,
        "max_share": mx / max(ssum, 1.0),
        "post_ratio": post_ratio,
        "fav_rate": fav_rate,
        "sess": sess,
        "log_dsr": math.log(max(dsr, 1)),
        "up_frac": up_frac,
        "plat_drift": drift,
        "med3_vs_need": math.log((med3 + 1.0) / max(need / 30.0, 1.0)),
        "is_launch": is_launch,
        "is_new": is_new,
        "slope_x_fav": slope_ts * fav_rate * 10.0,
        "slope_x_sess": slope_ts * sess / 10.0,
        "last1_vs_med3": math.log((last1 + 1.0) / (med3 + 1.0)),
        "days_since_max": float(m - 1 - imax),
        "resid_std": resid_std,
        "fit_r2": fit_r2,
        "new_x_level": is_new * math.log(last3 + 1.0),
        "new_x_fav": is_new * fav_rate * 10.0,
        "new_x_sess": is_new * sess / 10.0,
        "launch_level": is_launch * math.log(last1 + 1.0),
        "recent_share": sum(eff[-3:]) / max(ssum, 1.0),
        "slope_shrunk": slope_shrunk,
        "new_x_slope": is_new * slope_ts,
        "g_req": g_req,
        "g_margin": slope_shrunk - g_req,
        "g_margin_raw": slope_ts - g_req,
        "visits_x_level": math.log(visits + 1.0) * math.log((med3 + 1.0) / max(need / 30.0, 1.0)) / 10.0,
        "persist_x_slope": persist * slope_ts,
        "proj20": proj_log_ratio(visits, ew, slope_ts, 20.0),
        "proj20_med": proj_log_ratio(visits, med3, slope_ts, 20.0),
        "proj12": proj_log_ratio(visits, ew, slope_ts, 12.0),
        "proj30": proj_log_ratio(visits, ew, slope_ts, 30.0),
    }
    return f


def platform_drift(games):
    est = [g for g in games
           if float(g.get("visits") or 0) >= 25000 and g.get("daily_visits")]
    if not est:
        return 0.0
    L = max(len(g["daily_visits"]) for g in est)
    agg = [0.0] * L
    for g in est:
        dv = g["daily_visits"]
        off = L - len(dv)
        for i, v in enumerate(dv):
            agg[off + i] += float(v)
    return ols_slope([math.log(v + 1.0) for v in agg])


def add_snapshot_features(rows):
    n = len(rows)
    if n == 0:
        return
    for key in ("slope_ts", "fav_rate", "sess"):
        order = sorted(range(n), key=lambda i: (rows[i][key], i))
        for rank, i in enumerate(order):
            rows[i]["pct_" + key] = rank / max(n - 1, 1)
    slopes = sorted((r["slope_ts"] for r in rows), reverse=True)
    top_mean = mean(slopes[:10]) if slopes else 0.0
    frac = mean([1.0 if r["slope_ts"] > 0.05 else 0.0 for r in rows])
    for r in rows:
        r["top_slope_mean"] = top_mean
        r["frac_growing"] = frac


def sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-min(z, 30.0)))
    e = math.exp(max(z, -30.0))
    return e / (1.0 + e)


def prob_of(f):
    z = LOG_W[0]
    for i, name in enumerate(LOG_FEATS):
        z += LOG_W[i + 1] * (f[name] - LOG_MU[i]) / LOG_SD[i]
    p_log = sigmoid(z)
    mu = RIDGE_W[0]
    for i, name in enumerate(RIDGE_FEATS):
        mu += RIDGE_W[i + 1] * (f[name] - RIDGE_MU[i]) / RIDGE_SD[i]
    p_ridge = 0.5 * (1.0 + math.erf((mu - math.log(100000.0)) / RIDGE_SIGMA / math.sqrt(2.0)))
    p = (2.0 * p_log + p_ridge) / 3.0
    p = min(max(p, 1e-9), 1.0 - 1e-9)
    z = math.log(p / (1.0 - p)) + DRIFT_SHIFT * (f["plat_drift"] - DRIFT_REF)
    return sigmoid(z)


def pb_dist(probs, cap=11):
    dist = [0.0] * (cap + 1)
    dist[0] = 1.0
    for p in probs:
        nd = [0.0] * (cap + 1)
        for t in range(cap):
            nd[t] += dist[t] * (1.0 - p)
        for t in range(cap - 1):
            nd[t + 1] += dist[t] * p
        nd[cap] += dist[cap] + dist[cap - 1] * p
        dist = nd
    return dist


def expected_points(sorted_p, k):
    if k == 0:
        return 5.0 * pb_dist(sorted_p)[0]
    chosen = sorted_p[:k]
    drest = pb_dist(sorted_p[k:])
    total = 0.0
    for mask in range(1 << k):
        pm = 1.0
        gain = 0.0
        c = 0
        for i in range(k):
            if mask >> i & 1:
                pm *= chosen[i]
                gain += W[i]
                c += 1
            else:
                pm *= 1.0 - chosen[i]
        if pm < 1e-12:
            continue
        for tr in range(12):
            pr = drest[tr]
            if pr < 1e-12:
                continue
            T = c + tr
            if T == 0:
                continue
            sc = gain / DEN[max(k, min(T, 10))]
            pts = 6.0 * sum(1 for b in (0.2, 0.4, 0.6) if sc >= b - 1e-9) / 3.0
            total += pm * pr * pts
    return total


def rank_snapshot(snapshot):
    games = snapshot.get("games") or []
    drift = platform_drift(games)
    rows = []
    for g in games:
        try:
            visits = float(g.get("visits") or 0)
        except (TypeError, ValueError):
            continue
        if visits >= 25000:
            continue
        gid = g.get("id")
        if not isinstance(gid, str):
            continue
        try:
            f = game_features(g, drift)
        except Exception:
            continue
        f["id"] = gid
        rows.append(f)
    if not rows:
        return []
    add_snapshot_features(rows)
    scored = [(prob_of(f), f["id"]) for f in rows]
    scored.sort(key=lambda x: (-x[0], x[1]))
    probs = [p for p, _ in scored]
    best_k, best_v = 0, expected_points(probs, 0)
    for k in range(1, min(10, len(probs)) + 1):
        v = expected_points(probs, k)
        if v > best_v:
            best_v, best_k = v, k
    return [gid for _, gid in scored[:best_k]]


def process_file(in_path, out_path):
    try:
        with open(in_path, "r", encoding="utf-8-sig") as fh:
            snapshot = json.load(fh)
        picks = rank_snapshot(snapshot)
    except Exception:
        picks = []
    text = json.dumps({"ranked": picks}, separators=(",", ":")) + "\n"
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(text)
    try:
        os.chmod(out_path, 0o644)
    except OSError:
        pass


def main():
    if len(sys.argv) > 1 and sys.argv[1].endswith(".in"):
        stem = os.path.splitext(os.path.basename(sys.argv[1]))[0]
        out = sys.argv[2] if len(sys.argv) > 2 else os.path.join("/output", stem + ".out")
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        process_file(sys.argv[1], out)
        return
    in_dir = "/input"
    out_dir = "/output"
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        names = []
    try:
        os.makedirs(out_dir, exist_ok=True)
    except OSError:
        pass
    for name in names:
        if name.endswith(".in"):
            stem = name[:-3]
            process_file(os.path.join(in_dir, name), os.path.join(out_dir, stem + ".out"))


if __name__ == "__main__":
    main()
