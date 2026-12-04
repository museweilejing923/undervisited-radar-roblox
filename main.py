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
             "proj30", "quad", "slope_end", "slope_start", "recent_jump", "max_in_last3",
             "slope_x_age", "end_slope_shrunk"]
LOG_MU = [-2.297464, -2.323939, -3.346521, 0.0081, 0.020855, 0.015292, 0.191909,
          0.052467, 13.89871, 1.751534, 0.205903, 0.719861, 3.572775, 0.056344,
          0.143656, 0.008036, 0.005381, 0.01552, 0.455682, 8.060291, 0.028252,
          5.462796, 0.241208, 0.384771, 0.5, 0.5, 0.5, 0.212414, 0.216774, 0.840115,
          0.075303, 0.192133, 0.324591, 4.727516, 0.351745, 0.006082, 0.000541,
          0.275445, -0.269363, -0.267345, -2.597703, 0.020901, -2.358097, -2.247297,
          0.0001, 0.023311, 0.00866, 0.043816, 0.391398, 0.028536, 0.018445]
LOG_SD = [1.453672, 1.451143, 1.560957, 0.093, 0.108917, 0.151009, 0.820806, 0.029847,
          7.748136, 3.721848, 0.183199, 0.207242, 1.581743, 0.230585, 0.35074, 0.018643,
          0.055084, 0.153554, 0.193915, 1.31499, 0.438973, 4.712191, 0.214997, 0.33523,
          0.290169, 0.290169, 0.290169, 0.056543, 0.104747, 2.087804, 0.21821, 0.551369,
          1.350841, 1.571009, 0.266428, 0.055796, 0.066535, 0.124353, 0.141383, 0.160778,
          1.108438, 0.204375, 1.35996, 1.536898, 0.024355, 0.183875, 0.16948,
          0.623073, 0.488063, 0.205692, 0.129362]
LOG_W = [-5.845138, 0.182552, 0.170414, 0.180636, 0.067057, -0.287223, -0.492791,
         0.310696, -0.241157, -0.396479, -0.565606, 0.795279, -0.192563, -0.140901,
         0.001545, 0.156818, -0.220649, -0.286687, 0.20558, -0.135062, 0.283161,
         0.348599, 0.050633, -1.357006, -0.404926, 0.104623, 0.851684, 0.623104,
         0.055112, 0.952778, -0.251598, 0.187965, 0.186624, 0.20094, 0.3544,
         -0.520353, 0.514011, -0.06063, -0.052543, 0.249065, 0.079427, 0.037614,
         0.07719, 0.14866, 0.205937, -0.074942, -0.181986, -0.275123, 0.471462,
         -0.110978, 0.822593, 0.023713]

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

# Gradient-boosted depth-2 trees on the standardized LOG_FEATS (leaf = [value],
# split = [feature_index, threshold, left, right]); score = GBM_BASE + LR * sum.
GBM_BASE = -3.502284
GBM_LR = 0.06
GBM_TREES = [
[[43, 1.21053, [30, 2.03017, [-0.80652], [0.78876]], [23, 0.61233, [0.30363], [7.81253]]], [43, 1.21053, [30, 2.03017, [-0.79509], [0.73966]], [16, 0.50208, [-0.55162], [5.30728]]], [43, 1.21053, [18, -2.34991, [0.69958], [-0.78367]], [23, 1.037, [0.33871], [4.6521]]], [1, 1.58508, [1, 0.95614, [-0.71865], [0.81384]], [23, 1.25721, [0.47657], [4.78066]]]],
[[39, 1.32956, [37, -1.08397, [0.47705], [-0.79396]], [17, 0.85445, [0.0032], [3.36974]]], [39, 1.32956, [2, 1.11646, [-0.78262], [0.44991]], [16, 0.68699, [-0.2054], [2.72956]]], [1, 0.94, [30, 2.04273, [-0.81476], [0.66374]], [11, -0.0454, [-0.68209], [2.12064]]], [38, 1.61244, [38, 0.94205, [-0.71655], [0.43871]], [41, 0.54722, [-0.49345], [2.86791]]]],
[[0, 1.19372, [29, 1.90036, [-0.70967], [0.44734]], [23, 0.7315, [-0.16158], [2.03728]]], [1, 0.94, [30, 2.04273, [-0.78687], [0.64748]], [28, 0.24822, [-0.04391], [1.77009]]], [38, 0.91457, [28, 0.82182, [-0.88215], [-0.07462]], [11, -0.15391, [-0.73386], [1.37881]]], [38, 1.61244, [25, 0.33842, [-0.76999], [0.13528]], [41, 0.67804, [-0.37605], [2.07963]]]],
[[1, 0.94, [30, 2.04273, [-0.76078], [0.63728]], [11, -0.0454, [-0.69532], [1.2103]]], [38, 0.91457, [15, 0.49081, [-0.86555], [-0.02282]], [7, -0.26069, [-0.19925], [1.34275]]], [38, 0.91457, [25, 1.0215, [-0.82909], [0.02814]], [22, 1.2037, [0.98956], [-0.71616]]], [38, 1.61244, [28, 0.24822, [-0.81262], [0.18896]], [41, 0.67804, [-0.39848], [1.60165]]]],
[[38, 0.91457, [15, 0.49081, [-0.84514], [0.00046]], [7, -0.26069, [-0.23152], [1.09268]]], [35, 1.38148, [18, -2.34991, [0.88624], [-0.57218]], [33, 1.23655, [0.05112], [1.76035]]], [40, 0.6231, [33, -0.13095, [-0.82502], [-0.41916]], [47, -0.08364, [-0.60967], [0.75594]]], [28, 0.24822, [40, 1.0751, [-0.92223], [-0.02711]], [2, 0.44814, [-0.41102], [1.0328]]]],
[[40, 0.6231, [7, 0.6781, [-0.82063], [-0.0566]], [7, -0.28919, [-0.30467], [0.85541]]], [11, 0.00605, [7, 1.92785, [-0.81252], [-0.00676]], [38, 1.72547, [-0.03293], [1.37884]]], [28, 0.24822, [2, 0.87996, [-0.89993], [-0.16236]], [26, 0.51858, [-0.08095], [1.21391]]], [15, 0.49081, [2, 0.89046, [-0.79029], [0.02278]], [26, 0.51869, [-0.03145], [1.44909]]]],
[[28, 0.24822, [40, 1.0751, [-0.90109], [-0.05068]], [7, -0.17634, [-0.27666], [0.8936]]], [2, 0.4596, [28, 0.33053, [-0.86008], [-0.30598]], [27, 0.53238, [-0.32982], [0.79073]]], [15, 0.49081, [49, 1.52554, [-0.60905], [0.37478]], [26, 0.51869, [-0.05838], [1.21248]]], [40, 0.6231, [15, 0.49081, [-0.7965], [-0.25049]], [15, -1.02771, [-0.78942], [0.58131]]]],
[[11, 0.00605, [18, 0.0302, [-0.87339], [-0.22071]], [38, 1.72547, [-0.04908], [1.14693]]], [2, 0.4596, [23, -0.55616, [-0.17826], [-0.87563]], [25, -0.12204, [-0.3533], [0.65793]]], [11, 0.00605, [10, -0.58861, [-0.04257], [-0.77411]], [28, -0.8925, [-0.62056], [0.48152]]], [40, 0.6231, [25, 1.00458, [-0.76353], [0.01491]], [49, 2.51625, [0.02841], [1.11164]]]],
[[11, 0.00605, [18, 0.0302, [-0.85632], [-0.18215]], [26, 1.03027, [-0.03019], [1.00401]]], [11, 0.00605, [18, 0.0302, [-0.84835], [-0.17612]], [2, 0.98762, [-0.21668], [0.65701]]], [28, 0.24822, [33, 0.87097, [-0.84878], [-0.16504]], [12, 0.40887, [0.53987], [-0.72828]]], [28, 0.24822, [40, 1.0751, [-0.86198], [-0.06381]], [12, 0.40887, [0.50087], [-0.71865]]]],
[[7, 0.11071, [42, 1.44016, [-0.70206], [0.27599]], [28, 0.33053, [-0.25021], [0.8676]]], [11, 0.00605, [23, -0.59831, [-0.09918], [-0.84517]], [38, 1.72547, [-0.08299], [0.89412]]], [11, 0.00605, [7, 1.92785, [-0.72068], [0.07851]], [7, -0.28622, [-0.36913], [0.49548]]], [2, 0.4596, [24, -0.6612, [0.03464], [-0.73764]], [25, -0.12204, [-0.35368], [0.50577]]]],
[[15, 0.49081, [33, 0.89101, [-0.75164], [-0.00082]], [7, 0.10386, [-0.20044], [0.83889]]], [11, 0.00605, [23, -0.59831, [-0.0487], [-0.82913]], [26, 1.03027, [-0.07302], [0.80485]]], [28, -0.17131, [6, 0.70762, [-0.70885], [0.10919]], [12, 0.39951, [0.38888], [-0.72539]]], [12, 0.43258, [22, -0.46959, [-0.45778], [0.40663]], [-0.7962]]],
[[15, -1.02771, [-0.81743], [37, -1.07519, [0.5811], [-0.20024]]], [27, 0.53238, [6, 0.91478, [-0.69788], [0.36167]], [23, -0.54632, [0.98164], [-0.04713]]], [12, 0.43258, [22, -0.46959, [-0.43168], [0.37324]], [-0.78639]], [11, 0.00605, [10, -0.58861, [0.08702], [-0.68188]], [26, 1.03027, [-0.08226], [0.7251]]]],
[[15, -1.02771, [-0.79647], [25, -0.17516, [-0.39431], [0.37151]]], [12, 0.43258, [22, -0.46959, [-0.41887], [0.346]], [-0.77401]], [28, 0.24822, [40, 1.0751, [-0.81482], [-0.04884]], [26, 0.69285, [-0.11024], [0.65632]]], [12, 0.43258, [15, -1.02771, [-0.75192], [0.24273]], [-0.76361]]],
[[15, -1.02771, [-0.77008], [37, -1.07519, [0.49338], [-0.20225]]], [7, 0.11071, [38, 1.58529, [-0.62748], [0.17616]], [11, -0.71623, [-0.60879], [0.37274]]], [11, 0.00605, [23, -0.59831, [-0.05566], [-0.79938]], [38, 1.72547, [-0.10751], [0.6782]]], [12, 0.43258, [7, -0.17476, [-0.33919], [0.33208]], [-0.74634]]],
[[15, 0.49081, [49, 1.52554, [-0.49801], [0.24212]], [22, -0.4127, [-0.28188], [0.59468]]], [15, -1.02771, [-0.75323], [37, -1.07519, [0.44248], [-0.18612]]], [12, 0.43258, [33, 1.22678, [-0.15914], [0.41713]], [-0.73458]], [25, -0.17516, [37, -1.07616, [0.02558], [-0.7051]], [15, -1.02771, [-0.67756], [0.30092]]]],
[[26, 0.69277, [49, 1.96668, [-0.49849], [0.27373]], [28, 0.82182, [-0.19079], [0.76195]]], [7, -0.1857, [0, 1.49629, [-0.61761], [0.03299]], [28, -0.8925, [-0.58166], [0.31596]]], [12, 0.43258, [22, -0.46959, [-0.39793], [0.28196]], [-0.72191]], [11, 0.00605, [1, -0.36455, [-0.00028], [-0.68294]], [15, -1.02771, [-0.64369], [0.20457]]]],
[[12, 0.43258, [22, -0.46959, [-0.38498], [0.26145]], [-0.71002]], [26, 0.69277, [40, 0.89739, [-0.59506], [0.01894]], [28, 0.82182, [-0.17926], [0.69201]]], [6, -0.34941, [-0.71016], [3, -0.08709, [0.80902], [-0.06394]]], [7, -0.87663, [32, -0.24029, [-0.6614], [-0.00617]], [6, -0.34625, [-0.66803], [0.20073]]]],
[[2, -0.34311, [-0.69658], [28, 0.24822, [-0.32913], [0.25112]]], [12, 0.43258, [24, 0.10136, [0.56559], [-0.09635]], [-0.69432]], [26, 0.69277, [9, 0.19224, [-0.5034], [0.29818]], [15, 0.49081, [-0.16643], [0.62949]]], [11, 0.00605, [23, -0.59831, [0.16185], [-0.76856]], [25, -0.88675, [-0.47316], [0.2296]]]],
[[6, -0.34941, [-0.68699], [16, -0.09768, [0.73879], [-0.06713]]], [6, -0.34941, [-0.6776], [4, -0.17372, [0.80522], [-0.07608]]], [12, 0.43258, [22, -0.46959, [-0.363], [0.23592]], [-0.68179]], [28, -0.8925, [20, -0.4289, [0.27611], [-0.77566]], [46, -0.18529, [-0.48998], [0.2139]]]],
[[15, -1.02771, [-0.68444], [37, -1.07519, [0.34345], [-0.17075]]], [25, -0.17516, [22, -0.40634, [-0.7449], [-0.11666]], [12, 0.3871, [0.23699], [-0.60487]]], [26, 0.69277, [49, 1.96668, [-0.45189], [0.22502]], [26, 1.57743, [0.45129], [-0.43351]]], [2, -0.34311, [-0.66776], [4, 0.12278, [0.46502], [-0.09714]]]],
[[11, -0.77277, [-0.67927], [19, -1.21602, [-0.56319], [0.14826]]], [15, -1.02771, [-0.67507], [2, -0.34471, [-0.63387], [0.14322]]], [7, -0.87663, [12, -0.80303, [-0.07311], [-0.68394]], [6, -0.34625, [-0.62616], [0.16578]]], [7, -0.87663, [12, -0.80303, [-0.07112], [-0.66897]], [15, -1.02771, [-0.63991], [0.15867]]]],
[[47, -0.34365, [-0.65477], [24, 0.08472, [0.51143], [-0.10204]]], [22, -0.43841, [33, 1.22915, [-0.70368], [0.28186]], [22, -0.20141, [0.48825], [-0.28416]]], [12, 0.43258, [26, 0.69393, [-0.16287], [0.33849]], [-0.65111]], [19, -1.09342, [12, -2.25876, [0.02325], [-0.70029]], [12, 0.31912, [0.16559], [-0.67833]]]],
[[6, -0.34941, [-0.64572], [24, 0.19356, [0.69624], [-0.14624]]], [46, -0.19284, [19, -0.01609, [0.16063], [-0.7635]], [3, 0.27579, [0.61243], [-0.08961]]], [7, -0.87663, [45, 0.88156, [-0.63487], [-0.0383]], [15, -1.02771, [-0.62618], [0.15062]]], [19, -1.09342, [24, -0.75191, [0.01274], [-0.69382]], [12, 0.31912, [0.16057], [-0.67098]]]],
[[11, -0.77277, [-0.64819], [7, -0.86638, [-0.50419], [0.14443]]], [2, -0.34311, [-0.6353], [43, -0.0737, [0.80146], [-0.05766]]], [22, -0.43841, [33, 1.22915, [-0.70368], [0.28186]], [22, -0.20141, [0.48825], [-0.28416]]], [15, -1.02771, [-0.64178], [38, 1.68897, [-0.11212], [0.39683]]]],
[[19, -1.09342, [19, -2.10881, [-0.01009], [-0.67512]], [47, -0.32488, [-0.63245], [0.13953]]], [7, -0.87663, [12, -0.80303, [-0.04689], [-0.63551]], [23, 1.65874, [-0.07227], [0.4937]]], [22, -0.40758, [45, 0.82382, [-0.57912], [0.40894]], [22, -0.17961, [0.49944], [-0.26831]]], [7, 0.11071, [37, -1.0457, [0.11288], [-0.54984]], [24, 0.24866, [0.70722], [-0.1138]]]],
[[26, 0.69277, [9, 0.19224, [-0.45821], [0.26695]], [26, 1.57743, [0.40903], [-0.43671]]], [6, -0.34941, [-0.62303], [24, 0.19356, [0.64178], [-0.14103]]], [46, -0.19284, [22, -0.78525, [0.35701], [-0.59772]], [24, 0.20178, [0.80562], [-0.1082]]], [2, -0.34311, [-0.62191], [43, -0.0737, [0.78028], [-0.04976]]]],
[[2, -0.34311, [-0.61291], [43, -0.0737, [0.72984], [-0.04698]]], [19, -1.09342, [19, -2.10881, [-0.03182], [-0.65809]], [47, -0.32488, [-0.61337], [0.14205]]], [22, -0.43841, [33, 1.22915, [-0.70368], [0.28186]], [22, -0.20141, [0.42153], [-0.24749]]], [15, -1.02771, [-0.62225], [7, -0.87457, [-0.47086], [0.14127]]]],
[[19, -1.09342, [7, 1.51159, [-0.64237], [0.01043]], [22, -0.46737, [-0.29679], [0.19068]]], [22, 1.2037, [22, -0.43231, [-0.3031], [0.22007]], [-0.61985]], [46, -0.45229, [7, 1.15498, [-0.70726], [0.19812]], [24, 0.12233, [0.63025], [-0.10749]]], [2, -0.34311, [-0.60471], [33, 1.64419, [0.13635], [-0.58529]]]],
[[15, -1.02771, [-0.61048], [38, 1.68897, [-0.10333], [0.37167]]], [26, 0.69277, [37, -1.08172, [0.13861], [-0.49595]], [26, 1.57743, [0.38711], [-0.42421]]], [6, -0.34941, [-0.60451], [17, -0.10107, [0.5396], [-0.07239]]], [19, -1.09342, [24, -0.75191, [0.00244], [-0.6418]], [11, -0.17679, [-0.46544], [0.14648]]]],
[[12, 0.43258, [24, 0.10136, [0.44058], [-0.10664]], [-0.59999]], [7, -0.87663, [45, 0.88156, [-0.5924], [-0.00705]], [12, 0.42129, [0.13055], [-0.57057]]], [46, -0.45229, [25, 1.31118, [-0.69613], [0.17665]], [24, 0.12233, [0.57718], [-0.10354]]], [4, -0.32256, [16, -1.54356, [0.25646], [-0.70343]], [24, 0.12308, [0.75822], [-0.12904]]]],
]
GBM_TREES = [t for group in GBM_TREES for t in group]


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
    if m >= 4:
        # quadratic fit y ~ c0 + c1 t + c2 t^2 via normal equations
        s = [0.0] * 5
        sy = [0.0] * 3
        for i in range(m):
            p = 1.0
            for k in range(5):
                s[k] += p
                if k < 3:
                    sy[k] += p * y[i]
                p *= i
        A = [[s[0], s[1], s[2]], [s[1], s[2], s[3]], [s[2], s[3], s[4]]]
        coef = solve3(A, sy)
        if coef is None:
            f["quad"], f["slope_end"], f["slope_start"] = 0.0, slope_ts, slope_ts
        else:
            f["quad"] = coef[2]
            f["slope_end"] = coef[1] + 2.0 * coef[2] * (m - 1)
            f["slope_start"] = coef[1]
    else:
        f["quad"], f["slope_end"], f["slope_start"] = 0.0, slope_ts, slope_ts
    prev = eff[-7:-3] if m >= 7 else eff[:-3]
    f["recent_jump"] = math.log((last3 + 1.0) / ((mean(prev) if prev else last3) + 1.0))
    f["max_in_last3"] = 1.0 if imax >= m - 3 else 0.0
    f["slope_x_age"] = slope_ts * min(math.log(max(dsr, 1)), 3.5)
    f["end_slope_shrunk"] = f["slope_end"] * m / (m + 4.0)
    return f


def solve3(A, b):
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(3):
        piv = max(range(col, 3), key=lambda r: abs(M[r][col]))
        if abs(M[piv][col]) < 1e-12:
            return None
        M[col], M[piv] = M[piv], M[col]
        for r in range(3):
            if r != col:
                factor = M[r][col] / M[col][col]
                for c in range(col, 4):
                    M[r][c] -= factor * M[col][c]
    return [M[i][3] / M[i][i] for i in range(3)]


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


def tree_value(node, xs):
    while len(node) > 1:
        node = node[2] if xs[node[0]] <= node[1] else node[3]
    return node[0]


def prob_of(f):
    xs = [(f[name] - LOG_MU[i]) / LOG_SD[i] for i, name in enumerate(LOG_FEATS)]
    z = LOG_W[0] + sum(LOG_W[i + 1] * xs[i] for i in range(len(xs)))
    p_log = sigmoid(z)
    gbm_z = GBM_BASE + GBM_LR * sum(tree_value(t, xs) for t in GBM_TREES)
    p_gbm = sigmoid(gbm_z)
    mu = RIDGE_W[0]
    for i, name in enumerate(RIDGE_FEATS):
        mu += RIDGE_W[i + 1] * (f[name] - RIDGE_MU[i]) / RIDGE_SD[i]
    p_ridge = 0.5 * (1.0 + math.erf((mu - math.log(100000.0)) / RIDGE_SIGMA / math.sqrt(2.0)))
    p = (2.0 * p_gbm + 2.0 * p_log + p_ridge) / 5.0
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
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    if len(sys.argv) > 1 and sys.argv[1].endswith(".in"):
        stem = os.path.splitext(os.path.basename(sys.argv[1]))[0]
        out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(out_dir, stem + ".out")
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        process_file(sys.argv[1], out)
        return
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
