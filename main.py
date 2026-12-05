#!/usr/bin/env python3
"""Undervisited Radar v2: rank eligible games by breakout probability.
Blend of GBM trees, logistic regression, ridge on log final visits and a
latent-growth model; drift logit shift; list length by expected-points DP
capped at round(expected breakouts). Reads /input/<id>.in, writes
/output/<id>.out {"ranked":[...]} (<=10 ids, visits<25000)."""
import json
import math
import os
import sys

W = [1.0 / math.log2(i + 2) for i in range(10)]
DEN = [sum(W[:n]) for n in range(11)]
SAT = {t: [t * (1.0 - math.exp(-d / t)) for d in range(1, 31)] for t in (12.0, 20.0, 30.0)}
L100 = math.log(100000.0)
LC=[-6.9243,0.1256,0.1174,0.1157,0.721,-2.6371,-3.2633,0.3785,-8.0798,-0.0512,-0.152,4.3411,-0.9292,-0.0891,0.0067,0.4471,-11.8357,-5.2046,1.3388,-0.6965,0.2153,0.7941,0.0107,-6.3117,-1.2079,0.3606,2.9351,2.1474,0.9747,9.096,-0.1205,0.8614,0.3385,0.1488,0.2256,-1.9531,9.2124,-0.9113,-0.4225,1.7616,0.494,0.0339,0.3777,0.1093,0.134,-3.0771,-0.9897,-1.6233,0.7567,-0.2274,3.9991,0.1833]
RC=[1.3688,0.301,-0.2684,1.4002,-1.3092,0.1566,1.6039,0.0049,-0.0406,1.0961,1.1384,-0.0762,0.0555,3.041,1.7972,0.1372,0.3619,0.6225,0.0583,0.0065,0.2905]
GC=[0.0126,-0.1161,-0.0639,-0.1533,1.7332,-0.1063,0.1405,0.0005,-0.0063,-0.0005,0.0033,-0.0418,0.0807,0.0003,0.0142,0.0759,0.026,-0.0172,0.0382,0.0046,0.4343,-0.0046,-0.2723,-0.0362,0.5513,-0.0899,0.0004]
RIDX=[51,52,3,5,6,7,8,9,10,11,12,13,15,16,17,18,19,20,21,33]
GIDX=[3,4,5,35,50,7,8,51,52,19,14,13,9,11,10,18,6,47,53,15,12,22,23,44,45,21]
SIGR=0.518
SIGG=0.061
GBASE=-3.5023
GLR=0.06
DRIFT_A=30.0
DRIFT_REF=0.005
TREES=[[43,-3861,[30,5183,[-807],[789]],[23,5899,[304],[7813]]],[43,-3861,[30,5183,[-795],[740]],[16,330,[-552],[5307]]],[43,-3861,[18,0,[700],[-784]],[23,7324,[339],[4652]]],[1,-239,[1,-9366,[-719],[814]],[23,8062,[477],[4781]]],[39,-535,[37,1406,[477],[-794]],[17,1467,[3],[3370]]],[39,-535,[2,-16045,[-783],[450]],[16,432,[-205],[2730]]],[1,-9599,[30,5211,[-815],[664]],[11,7105,[-682],[2121]]],[38,-415,[38,-1362,[-717],[439]],[41,1327,[-493],[2868]]],[0,-5618,[29,48069,[-710],[447]],[23,6302,[-162],[2037]]],[1,-9599,[30,5211,[-787],[647]],[28,2428,[-44],[1770]]],[38,-1400,[28,3029,[-882],[-75]],[11,6879,[-734],[1379]]],[38,-415,[25,5981,[-770],[135]],[41,1595,[-376],[2080]]],[1,-9599,[30,5211,[-761],[637]],[11,7105,[-695],[1210]]],[38,-1400,[15,172,[-866],[-23]],[7,447,[-199],[1343]]],[38,-1400,[25,7963,[-829],[28]],[22,5001,[990],[-716]]],[38,-415,[28,2428,[-813],[189]],[41,1595,[-398],[1602]]],[38,-1400,[15,172,[-845],[0]],[7,447,[-232],[1093]]],[35,831,[18,0,[886],[-572]],[33,66709,[51],[1760]]],[40,-19071,[33,45217,[-825],[-419]],[47,-85,[-610],[756]]],[28,2428,[40,-14061,[-922],[-27]],[2,-26472,[-411],[1033]]],[40,-19071,[7,727,[-821],[-57]],[7,438,[-305],[855]]],[11,7211,[7,1100,[-813],[-7]],[38,-255,[-33],[1379]]],[28,2428,[2,-19729,[-900],[-162]],[26,6506,[-81],[1214]]],[15,172,[2,-19573,[-790],[23]],[26,6506,[-31],[1449]]],[28,2428,[40,-14061,[-901],[-51]],[7,472,[-277],[894]]],[2,-26285,[28,2514,[-860],[-306]],[27,2425,[-330],[791]]],[15,172,[49,3424,[-609],[375]],[26,6506,[-58],[1212]]],[40,-19071,[15,172,[-797],[-250]],[15,-111,[-789],[581]]],[11,7211,[18,4615,[-873],[-221]],[38,-255,[-49],[1147]]],[2,-26285,[23,1984,[-178],[-876]],[25,4646,[-353],[658]]],[11,7211,[10,980,[-43],[-774]],[28,1233,[-621],[482]]],[40,-19071,[25,7916,[-764],[15]],[49,5461,[28],[1112]]],[11,7211,[18,4615,[-856],[-182]],[26,7989,[-30],[1004]]],[11,7211,[18,4615,[-848],[-176]],[2,-18043,[-217],[657]]],[28,2428,[33,60959,[-849],[-165]],[12,42197,[540],[-728]]],[28,2428,[40,-14061,[-862],[-64]],[12,42197,[501],[-719]]],[7,558,[42,-3998,[-702],[276]],[28,2514,[-250],[868]]],[11,7211,[23,1843,[-99],[-845]],[38,-255,[-83],[894]]],[11,7211,[7,1100,[-721],[79]],[7,439,[-369],[495]]],[2,-26285,[24,3082,[35],[-738]],[25,4646,[-354],[506]]],[15,172,[33,61273,[-752],[-1]],[7,556,[-200],[839]]],[11,7211,[23,1843,[-49],[-829]],[26,7989,[-73],[805]]],[28,1989,[6,7730,[-709],[109]],[12,42055,[389],[-725]]],[12,42577,[22,1402,[-458],[407]],[-796]],[15,-111,[-817],[37,1418,[581],[-200]]],[27,2425,[6,9429,[-698],[362]],[23,2017,[982],[-47]]],[12,42577,[22,1402,[-432],[373]],[-786]],[11,7211,[10,980,[87],[-682]],[26,7989,[-82],[725]]],[15,-111,[-796],[25,4492,[-394],[372]]],[12,42577,[22,1402,[-419],[346]],[-774]],[28,2428,[40,-14061,[-815],[-49]],[26,7011,[-110],[656]]],[12,42577,[15,-111,[-752],[243]],[-764]],[15,-111,[-770],[37,1418,[493],[-202]]],[7,558,[38,-453,[-627],[176]],[11,5715,[-609],[373]]],[11,7211,[23,1843,[56],[-799]],[38,-255,[-108],[678]]],[12,42577,[7,472,[-339],[332]],[-746]],[15,172,[49,3424,[-498],[242]],[22,1524,[-282],[595]]],[15,-111,[-753],[37,1418,[442],[-186]]],[12,42577,[33,66551,[-159],[417]],[-735]],[25,4492,[37,1416,[26],[-705]],[15,-111,[-678],[301]]],[26,7011,[49,4331,[-498],[274]],[28,3029,[-191],[762]]],[7,469,[0,-1228,[-618],[33]],[28,1233,[-582],[316]]],[12,42577,[22,1402,[-398],[282]],[-722]],[11,7211,[1,-28536,[0],[-683]],[15,-111,[-644],[205]]],[12,42577,[22,1402,[-385],[261]],[-710]],[26,7011,[40,-16034,[-595],[19]],[28,3029,[-179],[692]]],[6,-946,[-710],[3,0,[809],[-64]]],[7,263,[32,4,[-661],[-6]],[6,-921,[-668],[201]]],[2,-38819,[-697],[28,2428,[-329],[251]]],[12,42577,[24,5293,[566],[-96]],[-694]],[26,7011,[9,24661,[-503],[298]],[15,172,[-166],[629]]],[11,7211,[23,1843,[162],[-769]],[25,2426,[-473],[230]]],[6,-946,[-687],[16,0,[739],[-67]]],[6,-946,[-678],[4,19,[805],[-76]]],[12,42577,[22,1402,[-363],[236]],[-682]],[28,1233,[20,-1601,[276],[-776]],[46,-227,[-490],[214]]],[15,-111,[-684],[37,1418,[343],[-171]]],[25,4492,[22,1539,[-745],[-117]],[12,41849,[237],[-605]]],[26,7011,[49,4331,[-452],[225]],[26,9576,[451],[-434]]],[2,-38819,[-668],[4,343,[465],[-97]]],[11,5597,[-679],[19,64613,[-563],[148]]],[15,-111,[-675],[2,-38851,[-634],[143]]],[7,263,[12,23026,[-73],[-684]],[6,-921,[-626],[166]]],[7,263,[12,23026,[-71],[-669]],[15,-111,[-640],[159]]],[47,-1705,[-655],[24,5247,[511],[-102]]],[22,1470,[33,66583,[-704],[282]],[22,1980,[488],[-284]]],[12,42577,[26,7014,[-163],[338]],[-651]],[19,66230,[12,-4,[23],[-700]],[12,40774,[166],[-678]]],[6,-946,[-646],[24,5563,[696],[-146]]],[46,-240,[19,80393,[161],[-764]],[3,338,[612],[-90]]],[7,263,[45,1855,[-635],[-38]],[15,-111,[-626],[151]]],[19,66230,[24,2818,[13],[-694]],[12,40774,[161],[-671]]],[11,5597,[-648],[7,266,[-504],[144]]],[2,-38819,[-635],[43,-23610,[801],[-58]]],[22,1470,[33,66583,[-689],[255]],[22,1980,[461],[-271]]],[15,-111,[-642],[38,-306,[-112],[397]]],[19,66230,[19,52870,[-10],[-675]],[47,-1587,[-632],[140]]],[7,263,[12,23026,[-47],[-636]],[23,9409,[-72],[494]]],[22,1535,[45,1748,[-579],[409]],[22,2025,[499],[-268]]],[7,558,[37,1454,[113],[-550]],[24,5723,[707],[-114]]],[26,7011,[9,24661,[-458],[267]],[26,9576,[409],[-437]]],[6,-946,[-623],[24,5563,[642],[-141]]],[46,-240,[22,724,[357],[-598]],[24,5586,[806],[-108]]],[2,-38819,[-622],[43,-23610,[780],[-50]]],[2,-38819,[-613],[43,-23610,[730],[-47]]],[19,66230,[19,52870,[-32],[-658]],[47,-1587,[-613],[142]]],[22,1470,[33,66583,[-661],[256]],[22,1980,[422],[-247]]],[15,-111,[-622],[7,264,[-471],[141]]],[19,66230,[7,976,[-642],[10]],[22,1408,[-297],[191]]],[22,5001,[22,1483,[-303],[220]],[-620]],[46,-679,[7,869,[-707],[198]],[24,5354,[630],[-107]]],[2,-38819,[-605],[33,73103,[136],[-585]]],[15,-111,[-610],[38,-306,[-103],[372]]],[26,7011,[37,1409,[139],[-496]],[26,9576,[387],[-424]]],[6,-946,[-605],[17,0,[540],[-72]]],[19,66230,[24,2818,[2],[-642]],[11,6832,[-465],[146]]],[12,42577,[24,5293,[441],[-107]],[-600]],[7,263,[45,1855,[-592],[-7]],[12,42387,[131],[-571]]],[46,-679,[25,8804,[-696],[177]],[24,5354,[577],[-104]]],[4,-143,[16,-797,[256],[-703]],[24,5357,[758],[-129]]]]


def _dec(nd):
    if len(nd) == 1:
        return [nd[0] / 1000.0]
    return [nd[0], nd[1] / 10000.0, _dec(nd[2]), _dec(nd[3])]


TREES = [_dec(t) for t in TREES]


def med(v):
    s = sorted(v)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    return float(s[m]) if n % 2 else 0.5 * (s[m - 1] + s[m])


def mn(v):
    return sum(v) / len(v) if v else 0.0


def ols(y):
    m = len(y)
    if m < 2:
        return 0.0
    tm = (m - 1) / 2.0
    ym = mn(y)
    den = sum((i - tm) ** 2 for i in range(m))
    return sum((i - tm) * (y[i] - ym) for i in range(m)) / den if den > 0 else 0.0


def tsn(y):
    m = len(y)
    if m < 2:
        return 0.0
    return med([(y[j] - y[i]) / (j - i) for i in range(m) for j in range(i + 1, m)])


def prj(vis, lev, sts, tau):
    g = min(max(sts, -0.2), 0.35)
    return math.log(max(vis + max(lev, 1.0) * sum(math.exp(g * s) for s in SAT[tau]), 1.0) / 100000.0)


def grq(need, lev):
    tgt = max(need, 0.0) / (max(lev, 1.0) * 30.0)
    def mult(g):
        return sum(math.exp(g * s) for s in SAT[20.0]) / 30.0
    lo, hi = -0.3, 0.6
    if tgt <= mult(lo):
        return lo
    if tgt >= mult(hi):
        return hi
    for _ in range(24):
        md = 0.5 * (lo + hi)
        if mult(md) < tgt:
            lo = md
        else:
            hi = md
    return 0.5 * (lo + hi)


def s3(A, b):
    M = [r[:] + [b[i]] for i, r in enumerate(A)]
    for c in range(3):
        pv = max(range(c, 3), key=lambda r: abs(M[r][c]))
        if abs(M[pv][c]) < 1e-12:
            return None
        M[c], M[pv] = M[pv], M[c]
        for r in range(3):
            if r != c:
                f = M[r][c] / M[c][c]
                for k in range(c, 4):
                    M[r][k] -= f * M[c][k]
    return [M[i][3] / M[i][i] for i in range(3)]


def feats(g, dr):
    dv = g.get("daily_visits")
    d = [float(v) for v in dv] if isinstance(dv, list) else []
    n = len(d)
    vis = float(g.get("visits") or 0)
    favs = float(g.get("favorites") or 0)
    ses = float(g.get("avg_session_min") or 0.0)
    try:
        dsr = int(g.get("days_since_release") or max(n, 1))
    except (TypeError, ValueError):
        dsr = max(n, 1)
    if n == 0:
        d = [0.0]
        n = 1
    el = min(n, dsr) if dsr >= 1 else n
    e = d[n - el:] if el >= 1 else d
    m = len(e)
    y = [math.log(v + 1.0) for v in e]
    l3 = mn(e[-3:])
    l1 = e[-1]
    f3 = mn(e[:3])
    ew = e[0]
    for v in e[1:]:
        ew = 0.35 * v + 0.65 * ew
    sl = ols(y)
    st = tsn(y)
    sr = ols(y[-7:]) if m >= 3 else sl
    mx = max(e)
    ss = sum(e)
    im = e.index(mx)
    af = e[im + 1:]
    post = (mn(af) / mx) if af and mx > 0 else 1.0
    up = mn([1.0 if e[i] > e[i - 1] else 0.0 for i in range(1, m)]) if m > 1 else 0.0
    fv = favs / max(vis, 1.0)
    nd = 100000.0 - vis
    m3 = med(e[-3:])
    spk = l1 / (med(e[:-1]) + 1.0) if m >= 3 else 1.0
    il = 1.0 if dsr <= 2 else 0.0
    iw = 1.0 if dsr <= 5 else 0.0
    if m >= 3:
        tm = (m - 1) / 2.0
        ym = mn(y)
        dn = sum((i - tm) ** 2 for i in range(m))
        b = sum((i - tm) * (y[i] - ym) for i in range(m)) / dn if dn > 0 else 0.0
        a0 = ym - b * tm
        rs = [y[i] - (a0 + b * i) for i in range(m)]
        rm = mn(rs)
        rsd = math.sqrt(mn([(r - rm) ** 2 for r in rs]))
        syy = sum((v - ym) ** 2 for v in y)
        r2 = 1.0 - sum(r * r for r in rs) / syy if syy > 1e-9 else 0.0
        wt = [math.sqrt(v + 1.0) for v in e]
        ws = sum(wt)
        tw = sum(wt[i] * i for i in range(m)) / ws
        yw = sum(wt[i] * y[i] for i in range(m)) / ws
        wd = sum(wt[i] * (i - tw) ** 2 for i in range(m))
        sw = (sum(wt[i] * (i - tw) * (y[i] - yw) for i in range(m)) / wd) if wd > 0 else sl
    else:
        rsd, r2, sw = 0.5, 0.0, sl
    if m >= 4:
        s = [0.0] * 5
        sy = [0.0] * 3
        for i in range(m):
            p = 1.0
            for k in range(5):
                s[k] += p
                if k < 3:
                    sy[k] += p * y[i]
                p *= i
        cf = s3([[s[0], s[1], s[2]], [s[1], s[2], s[3]], [s[2], s[3], s[4]]], sy)
        if cf is None:
            qd, se, sb = 0.0, st, st
        else:
            qd, se, sb = cf[2], cf[1] + 2.0 * cf[2] * (m - 1), cf[1]
    else:
        qd, se, sb = 0.0, st, st
    sh = st * m / (m + 4.0)
    gr = grq(nd, ew)
    ps = fv * 10.0 + ses / 10.0
    pv = e[-7:-3] if m >= 7 else e[:-3]
    mvn = math.log((m3 + 1.0) / max(nd / 30.0, 1.0))
    ld = math.log(max(dsr, 1))
    x = [0.0] * 54
    x[0] = prj(vis, ew, st, 20.0)
    x[1] = prj(vis, m3, st, 20.0)
    x[2] = mvn
    x[3] = st
    x[4] = sw
    x[5] = sr
    x[6] = math.log((l3 + 1.0) / (f3 + 1.0))
    x[7] = fv
    x[8] = ses
    x[9] = spk
    x[10] = mx / max(ss, 1.0)
    x[11] = post
    x[12] = ld
    x[13] = il
    x[14] = iw
    x[15] = dr
    x[16] = st * fv * 10.0
    x[17] = st * ses / 10.0
    x[18] = up
    x[19] = math.log(vis + 1.0)
    x[20] = math.log((l1 + 1.0) / (m3 + 1.0))
    x[21] = float(m - 1 - im)
    x[22] = rsd
    x[23] = r2
    x[29] = iw * math.log(l3 + 1.0)
    x[30] = iw * fv * 10.0
    x[31] = iw * ses / 10.0
    x[32] = il * math.log(l1 + 1.0)
    x[33] = math.log(l1 + 1.0)
    x[34] = sum(e[-3:]) / max(ss, 1.0)
    x[35] = sh
    x[36] = iw * st
    x[37] = gr
    x[38] = sh - gr
    x[39] = st - gr
    x[40] = x[19] * mvn / 10.0
    x[41] = ps * st
    x[42] = prj(vis, ew, st, 12.0)
    x[43] = prj(vis, ew, st, 30.0)
    x[44] = qd
    x[45] = se
    x[46] = sb
    x[47] = math.log((l3 + 1.0) / ((mn(pv) if pv else l3) + 1.0))
    x[48] = 1.0 if im >= m - 3 else 0.0
    x[49] = st * min(ld, 3.5)
    x[50] = se * m / (m + 4.0)
    x[51] = math.log(m3 + 1.0)
    x[52] = math.log(ew + 1.0)
    x[53] = ps
    return x


def drf(gs):
    est = [g for g in gs if float(g.get("visits") or 0) >= 25000 and g.get("daily_visits")]
    if not est:
        return 0.0
    L = max(len(g["daily_visits"]) for g in est)
    ag = [0.0] * L
    for g in est:
        dv = g["daily_visits"]
        off = L - len(dv)
        for i, v in enumerate(dv):
            ag[off + i] += float(v)
    return ols([math.log(v + 1.0) for v in ag])


def fill(rows):
    n = len(rows)
    if n == 0:
        return
    for src, dst in ((3, 24), (7, 25), (8, 26)):
        od = sorted(range(n), key=lambda i: (rows[i][src], i))
        for rk, i in enumerate(od):
            rows[i][dst] = rk / max(n - 1, 1)
    sl = sorted((r[3] for r in rows), reverse=True)
    tm = mn(sl[:10]) if sl else 0.0
    fg = mn([1.0 if r[3] > 0.05 else 0.0 for r in rows])
    for r in rows:
        r[27] = tm
        r[28] = fg


def sig(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-min(z, 30.0)))
    e = math.exp(max(z, -30.0))
    return e / (1.0 + e)


def phi(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def tv(nd, x):
    while len(nd) > 1:
        nd = nd[2] if x[nd[0]] <= nd[1] else nd[3]
    return nd[0]


def prob(x, dr):
    pl = sig(LC[0] + sum(LC[i + 1] * x[i] for i in range(51)))
    pg = sig(GBASE + GLR * sum(tv(t, x) for t in TREES))
    pr = phi((RC[0] + sum(RC[k + 1] * x[RIDX[k]] for k in range(len(RIDX))) - L100) / SIGR)
    pm = phi((GC[0] + sum(GC[k + 1] * x[GIDX[k]] for k in range(len(GIDX))) - x[37]) / max(SIGG, 0.05))
    p = (2.0 * pg + 2.0 * pl + pr + 2.0 * pm) / 7.0
    p = min(max(p, 1e-6), 1.0 - 1e-6)
    return sig(math.log(p / (1.0 - p)) + DRIFT_A * (dr - DRIFT_REF))


def pbd(ps, cap=11):
    ds = [0.0] * (cap + 1)
    ds[0] = 1.0
    for p in ps:
        nd = [0.0] * (cap + 1)
        for t in range(cap):
            nd[t] += ds[t] * (1.0 - p)
        for t in range(cap - 1):
            nd[t + 1] += ds[t] * p
        nd[cap] += ds[cap] + ds[cap - 1] * p
        ds = nd
    return ds


def epts(sp, k):
    if k == 0:
        return 5.0 * pbd(sp)[0]
    ch = sp[:k]
    dr = pbd(sp[k:])
    tot = 0.0
    for mk in range(1 << k):
        pm = 1.0
        gn = 0.0
        c = 0
        for i in range(k):
            if mk >> i & 1:
                pm *= ch[i]
                gn += W[i]
                c += 1
            else:
                pm *= 1.0 - ch[i]
        if pm < 1e-12:
            continue
        for tr in range(12):
            pr = dr[tr]
            if pr < 1e-12:
                continue
            T = c + tr
            if T == 0:
                continue
            sc = gn / DEN[max(k, min(T, 10))]
            tot += pm * pr * 6.0 * sum(1 for b in (0.2, 0.4, 0.6) if sc >= b - 1e-9) / 3.0
    return tot


def rank(snap):
    gs = snap.get("games") or []
    dr = drf(gs)
    rows = []
    ids = []
    for g in gs:
        try:
            vis = float(g.get("visits") or 0)
        except (TypeError, ValueError):
            continue
        if vis >= 25000:
            continue
        gid = g.get("id")
        if not isinstance(gid, str):
            continue
        try:
            x = feats(g, dr)
        except Exception:
            continue
        rows.append(x)
        ids.append(gid)
    if not rows:
        return []
    fill(rows)
    sc = sorted(((prob(x, dr), ids[i]) for i, x in enumerate(rows)), key=lambda t: (-t[0], t[1]))
    ps = [p for p, _ in sc]
    km = min(10, len(ps), max(2, round(sum(ps))))
    bk, bv = 0, epts(ps, 0)
    for k in range(1, km + 1):
        v = epts(ps, k)
        if v > bv:
            bv, bk = v, k
    out = []
    seen = set()
    for _, gid in sc[:bk]:
        if gid not in seen:
            seen.add(gid)
            out.append(gid)
    return out[:10]


def proc(ip, op):
    try:
        with open(ip, "r", encoding="utf-8-sig") as fh:
            snap = json.load(fh)
        pk = rank(snap)
    except Exception:
        pk = []
    with open(op, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": pk}, separators=(",", ":")) + "\n")


def main():
    idir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    odir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    if len(sys.argv) > 1 and sys.argv[1].endswith(".in"):
        st = os.path.splitext(os.path.basename(sys.argv[1]))[0]
        out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(odir, st + ".out")
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        proc(sys.argv[1], out)
        return
    try:
        names = sorted(os.listdir(idir))
    except OSError:
        names = []
    try:
        os.makedirs(odir, exist_ok=True)
    except OSError:
        pass
    for nm in names:
        if nm.endswith(".in"):
            proc(os.path.join(idir, nm), os.path.join(odir, nm[:-3] + ".out"))


if __name__ == "__main__":
    main()
