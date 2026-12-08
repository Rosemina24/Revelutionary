"""
train_handlebar.py — train + validate the HANDLEBAR stage of the Revel fit model
================================================================================
Run:  python train_handlebar.py        (after train_saddle.py)

What it does
  A. For every rider, derives torso / humerus / radius lengths and runs the
     2992-posture grid (β 50–65°, α_W 65–75°, θ_E 11–27°, 1° steps) from their
     SADDLE position. Postures with 60° ≤ α_E ≤ 70° are accepted; each accepted
     wrist point becomes a candidate handlebar height and fore-aft setting.
  B. Summarises each rider's accepted set into fixed features (lowest, mean and
     highest candidate setting) so one set of coefficients can combine them.
  C. Compares four ways of combining the accepted set (leave-one-out) and
     reports each, next to a "predict the training average" baseline.
  D. Leave-one-out for the chosen method, run as the FULL pipeline: the held-out
     rider's saddle is predicted by a saddle model that never saw them, and that
     predicted saddle is the starting point for their handlebars.
  E. Learning curve: error and coefficients vs number of training riders
     →  handlebar_learning_curve.png
  F. Fits final coefficients on all riders → handlebar_coefficients.json

Training riders start from their TRUE saddle settings (their true handlebar
settings were set relative to that saddle). New riders start from the
PREDICTED saddle, exactly as predict_bike_fit.py does.
"""

import json
import numpy as np
import matplotlib.pyplot as plt

from bike_fit_model import (
    select_riders, derived_lengths, saddle_features, fit_coefficients,
    round_height, round_foreaft, handlebar_features, hb_design,
    round_bar_height, round_bar_foreaft, HB_FEATURES, HB_INTERCEPT,
)

SADDLE_ROUNDING = "floor"      # same rule as train_saddle.py
N_REPEATS = 2000
SHOW_ERROR_BANDS = False       # shaded 25th–75th band on the error panels (coefficient panels always keep theirs)
RNG = np.random.default_rng(0)

# ─────────────────────────────────────────────────────────────────────────────
# RIDER SELECTION — optional:  --exclude "Rider_014" [more names ...]
# Output files get a suffix (e.g. _without_Dr_Kyle) so the full-data results
# are not overwritten.
# ─────────────────────────────────────────────────────────────────────────────
import argparse, re
_p = argparse.ArgumentParser()
_p.add_argument("--exclude", nargs="*", default=[], help="rider names to leave out of training")
_p.add_argument("--max-train", type=int, default=None,
                help="largest training size on the learning curve; expected error is reported there")
_args = _p.parse_args()
EXCLUDE, MAX_TRAIN = _args.exclude, _args.max_train
NAMES, INPUTS, TRUE = select_riders(EXCLUDE)
TAG = ("_without_" + "_".join(re.sub(r"\W+", "_", n).strip("_") for n in EXCLUDE)) if EXCLUDE else ""
if MAX_TRAIN:
    if not 5 <= MAX_TRAIN <= len(NAMES) - 1:
        raise SystemExit(f"--max-train must be between 5 and {len(NAMES) - 1}")
    TAG += f"_n{MAX_TRAIN}"
print(f"Training on {len(NAMES)} riders" + (f" (excluded: {', '.join(EXCLUDE)})" if EXCLUDE else "") + "\n")
N = len(NAMES)
true_bh, true_bfa = TRUE[:, 2], TRUE[:, 3]
FEATURE_NAMES = ["min", "mean", "max"]


def mae(a, b):
    return float(np.mean(np.abs(np.asarray(a) - np.asarray(b))))


# ─────────────────────────────────────────────────────────────────────────────
# A. SEGMENT LENGTHS  (hip height is NOT used from here on, only via the saddle)
# ─────────────────────────────────────────────────────────────────────────────
SEG = [derived_lengths(*INPUTS[i]) for i in range(N)]

_cache = {}
def hb_feats(i, saddle_h, saddle_fa):
    """Accepted-set features for rider i starting from a given saddle (cached)."""
    key = (i, float(saddle_h), float(saddle_fa))
    if key not in _cache:
        s = SEG[i]
        _cache[key] = handlebar_features(saddle_h, saddle_fa, s["torso"], s["humerus"], s["radius"])
    return _cache[key]


# ─────────────────────────────────────────────────────────────────────────────
# B. FEATURES FROM THE TRUE SADDLE  (used for every training rider)
# ─────────────────────────────────────────────────────────────────────────────
FH_true = np.array([hb_feats(i, *TRUE[i, :2])[0] for i in range(N)])   # height  min/mean/max
FF_true = np.array([hb_feats(i, *TRUE[i, :2])[1] for i in range(N)])   # fore-aft min/mean/max

# saddle model inputs (for predicting a held-out rider's saddle)
SXh, SXf = saddle_features(INPUTS[:, 0])


def predicted_saddle(train_idx, test_idx):
    """Saddle settings for test riders from a saddle model trained on train_idx only."""
    ch = fit_coefficients(SXh[train_idx], TRUE[train_idx, 0])
    cf = fit_coefficients(SXf[train_idx], TRUE[train_idx, 1])
    return (round_height(SXh[test_idx] @ ch, SADDLE_ROUNDING),
            round_foreaft(SXf[test_idx] @ cf))


def run_split(train_idx, test_idx, cols, intercept, full_pipeline=True):
    """Fit handlebar coefficients on train riders, predict test riders."""
    ch = fit_coefficients(hb_design(FH_true[train_idx], cols, intercept), true_bh[train_idx])
    cf = fit_coefficients(hb_design(FF_true[train_idx], cols, intercept), true_bfa[train_idx])
    if full_pipeline:
        sh, sf = predicted_saddle(train_idx, test_idx)
        feats = [hb_feats(i, a, b) for i, a, b in zip(test_idx, sh, sf)]
        FH = np.array([f[0] for f in feats]); FF = np.array([f[1] for f in feats])
    else:
        FH, FF = FH_true[test_idx], FF_true[test_idx]
    return (hb_design(FH, cols, intercept) @ ch, hb_design(FF, cols, intercept) @ cf, ch, cf)


def loo(cols, intercept, full_pipeline=True):
    ph, pf = np.zeros(N), np.zeros(N)
    for i in range(N):
        tr = np.flatnonzero(np.arange(N) != i)
        h, f, _, _ = run_split(tr, np.array([i]), cols, intercept, full_pipeline)
        ph[i], pf[i] = h[0], f[0]
    return ph, pf


# ─────────────────────────────────────────────────────────────────────────────
# C. COMPARE WAYS OF COMBINING THE ACCEPTED SET  (leave-one-out)
# ─────────────────────────────────────────────────────────────────────────────
METHODS = [("No intercept: min, max  (saddle-style)", [0, 2], False),
           ("No intercept: min, mean, max",            [0, 1, 2], False),
           ("Intercept + mean (calibrated centre)",    [1], True),
           ("Intercept + min, max",                    [0, 2], True)]

base_h = np.array([true_bh[np.arange(N) != i].mean() for i in range(N)])
base_f = np.array([true_bfa[np.arange(N) != i].mean() for i in range(N)])

print("COMBINING METHODS — leave-one-out mean absolute error (settings)")
print(f"{'':42}{'saddle known':>22}{'full pipeline':>22}")
print(f"{'Method':42}{'height':>11}{'fore-aft':>11}{'height':>11}{'fore-aft':>11}")
for name, cols, ic in METHODS:
    kh, kf = loo(cols, ic, full_pipeline=False)
    ph, pf = loo(cols, ic, full_pipeline=True)
    star = "  ← used" if (cols == HB_FEATURES and ic == HB_INTERCEPT) else ""
    print(f"{name:42}{mae(round_bar_height(kh), true_bh):>11.2f}{mae(round_bar_foreaft(kf), true_bfa):>11.2f}"
          f"{mae(round_bar_height(ph), true_bh):>11.2f}{mae(round_bar_foreaft(pf), true_bfa):>11.2f}{star}")
print(f"{'Baseline: predict training average':42}{mae(round_bar_height(base_h), true_bh):>11.2f}"
      f"{mae(round_bar_foreaft(base_f), true_bfa):>11.2f}{mae(round_bar_height(base_h), true_bh):>11.2f}"
      f"{mae(round_bar_foreaft(base_f), true_bfa):>11.2f}")

# ─────────────────────────────────────────────────────────────────────────────
# D. LEAVE-ONE-OUT, FULL PIPELINE, CHOSEN METHOD — per-rider table
# ─────────────────────────────────────────────────────────────────────────────
loo_sh, loo_sf = np.zeros(N), np.zeros(N)
for i in range(N):
    tr = np.flatnonzero(np.arange(N) != i)
    a, b = predicted_saddle(tr, np.array([i]))
    loo_sh[i], loo_sf[i] = a[0], b[0]
raw_h, raw_f = loo(HB_FEATURES, HB_INTERCEPT, full_pipeline=True)
pred_h, pred_f = round_bar_height(raw_h), round_bar_foreaft(raw_f)

print("\nLEAVE-ONE-OUT, FULL PIPELINE (rider's saddle AND handlebars predicted without them)")
print(f"{'Rider':<10}{'saddle used':>12} | {'Bar ht true':>11}{'pred':>6}{'raw':>7}{'err':>6} | "
      f"{'Bar F-A true':>12}{'pred':>6}{'raw':>7}{'err':>6}")
print("-" * 92)
for i in range(N):
    print(f"{NAMES[i]:<10}{loo_sh[i]:>7.1f},{loo_sf[i]:>3.0f} | {true_bh[i]:>11.1f}{pred_h[i]:>6.1f}"
          f"{raw_h[i]:>7.2f}{pred_h[i]-true_bh[i]:>+6.1f} | {true_bfa[i]:>12.0f}{pred_f[i]:>6.0f}"
          f"{raw_f[i]:>7.2f}{pred_f[i]-true_bfa[i]:>+6.0f}")

print("\nAVERAGE EXPECTED ERROR (full pipeline, settings)")
print(f"  Handlebar height  : {mae(pred_h, true_bh):.2f}   (baseline {mae(round_bar_height(base_h), true_bh):.2f})"
      f"   within ±0.5: {np.mean(np.abs(pred_h-true_bh) <= 0.5):.0%}")
print(f"  Handlebar fore-aft: {mae(pred_f, true_bfa):.2f}   (baseline {mae(round_bar_foreaft(base_f), true_bfa):.2f})"
      f"   within ±2: {np.mean(np.abs(pred_f-true_bfa) <= 2):.0%}")

# ─────────────────────────────────────────────────────────────────────────────
# E. LEARNING CURVE  (full pipeline; saddle model retrained on each subset too)
# ─────────────────────────────────────────────────────────────────────────────
N_MAX = MAX_TRAIN if MAX_TRAIN else N - 1          # largest training size on the curve
sizes = np.arange(5, N_MAX + 1)
n_coef = len(HB_FEATURES) + int(HB_INTERCEPT)
err_h, err_f, err_bh, err_bf = (np.zeros((len(sizes), N_REPEATS)) for _ in range(4))
coef_h, coef_f = np.zeros((len(sizes), N_REPEATS, n_coef)), np.zeros((len(sizes), N_REPEATS, n_coef))
for s, n in enumerate(sizes):
    for r in range(N_REPEATS):
        idx = RNG.permutation(N)
        tr, te = idx[:n], idx[n:]
        h, f, ch, cf = run_split(tr, te, HB_FEATURES, HB_INTERCEPT, full_pipeline=True)
        coef_h[s, r], coef_f[s, r] = ch, cf
        err_h[s, r] = mae(round_bar_height(h), true_bh[te])
        err_f[s, r] = mae(round_bar_foreaft(f), true_bfa[te])
        err_bh[s, r] = mae(round_bar_height(true_bh[tr].mean()), true_bh[te])
        err_bf[s, r] = mae(round_bar_foreaft(true_bfa[tr].mean()), true_bfa[te])

# EXPECTED ERROR at the largest training size on the curve (n = N_MAX):
# average error on unseen riders over {N_REPEATS} random training groups of that size
# Line values = average error at each size. At n = N − 1 every split is a
# leave-one-out split, so use the exact leave-one-out average there.
line_h, line_f = err_h.mean(axis=1), err_f.mean(axis=1)
if N_MAX == N - 1:
    line_h[-1], line_f[-1] = mae(pred_h, true_bh), mae(pred_f, true_bfa)
curve_h, curve_f = float(line_h[-1]), float(line_f[-1])
print(f"\nEXPECTED ERROR WITH {N_MAX} TRAINING RIDERS (mean over {N_REPEATS} random groups, settings)")
print(f"  Handlebar height  : {curve_h:.2f}   (baseline {err_bh[-1].mean():.2f})")
print(f"  Handlebar fore-aft: {curve_f:.2f}   (baseline {err_bf[-1].mean():.2f})")

# ─────────────────────────────────────────────────────────────────────────────
# F. FINAL MODEL — all riders, saved for predict_bike_fit.py
# ─────────────────────────────────────────────────────────────────────────────
final_h = fit_coefficients(hb_design(FH_true), true_bh)
final_f = fit_coefficients(hb_design(FF_true), true_bfa)
labels = (["const"] if HB_INTERCEPT else []) + [FEATURE_NAMES[c] for c in HB_FEATURES]
print("\nFINAL COEFFICIENTS (all riders)")
print("  Handlebar height   = " + " ".join(f"{c:+.4f}·{l}" for c, l in zip(final_h, labels)))
print("  Handlebar fore-aft = " + " ".join(f"{c:+.4f}·{l}" for c, l in zip(final_f, labels)))
print("  (min / mean / max = lowest / average / highest setting among the rider's accepted postures)")
with open(f"handlebar_coefficients{TAG}.json", "w") as fh:
    json.dump({"features": [FEATURE_NAMES[c] for c in HB_FEATURES], "intercept": HB_INTERCEPT,
               "coef_height": final_h.tolist(), "coef_foreaft": final_f.tolist(),
               "n_riders": N, "loo_mae_height": mae(pred_h, true_bh),
               "loo_mae_foreaft": mae(pred_f, true_bfa),
               "curve_n": int(N_MAX), "curve_mae_height": curve_h, "curve_mae_foreaft": curve_f},
              fh, indent=2)
print(f"Saved handlebar_coefficients{TAG}.json")

# ─────────────────────────────────────────────────────────────────────────────
# PLOT  (same layout as the saddle figure)
# ─────────────────────────────────────────────────────────────────────────────
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
GRAY, INK, MUTED = "#8a8a85", "#1f1f1e", "#5f5e5a"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#c9c8c2", "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False})
fig, ax = plt.subplots(3, 2, figsize=(12, 11.5))


def band(a, x, data, color, label, ls="-", stat=np.mean, fill=True, line=None):
    if fill:
        a.fill_between(x, np.percentile(data, 25, axis=1), np.percentile(data, 75, axis=1),
                       color=color, alpha=0.15, lw=0)
    a.plot(x, stat(data, axis=1) if line is None else line, color=color, lw=2, ls=ls, label=label)


# row 1: error on unseen riders
for a, e, ln, b, title in [(ax[0, 0], err_h, line_h, err_bh, "Handlebar height"),
                       (ax[0, 1], err_f, line_f, err_bf, "Handlebar fore-aft")]:
    band(a, sizes, e, BLUE, fill=SHOW_ERROR_BANDS, line=ln, label="Biomechanical model (full pipeline)")
    band(a, sizes, b, GRAY, "Baseline: predict training average", ls="--", fill=SHOW_ERROR_BANDS)
    v = ln[-1]                            # expected error at the largest training size
    a.scatter([sizes[-1]], [v], s=36, color=BLUE, zorder=5, edgecolors="white", linewidths=1.5)
    a.annotate(f"{v:.2f} at n = {sizes[-1]}", (sizes[-1], v), xytext=(-8, 12), textcoords="offset points",
               ha="right", color=INK, fontsize=9.5, fontweight="bold")
    a.set_title(f"{title}: error on unseen riders", loc="left", color=INK, fontweight="bold")
    a.set_ylabel("Mean absolute error (settings)")
    a.set_ylim(bottom=0)
    a.legend(frameon=False, loc="lower left")

# row 2: weights on the accepted-set summaries;  row 3: the constant (own scale)
feat_labels = [FEATURE_NAMES[c] for c in HB_FEATURES]
off = int(HB_INTERCEPT)
for col, (C, title) in enumerate([(coef_h, "Handlebar height"), (coef_f, "Handlebar fore-aft")]):
    a = ax[1, col]
    for j, (lab, c) in enumerate(zip(feat_labels, [BLUE, ORANGE, AQUA])):
        band(a, sizes, C[:, :, off + j], c, f"{lab} of accepted set", stat=np.median)
    a.axhline(0, color="#c9c8c2", lw=0.8)
    a.set_title(f"{title}: feature coefficients", loc="left", color=INK, fontweight="bold")
    a.set_ylabel("Coefficient value")
    a.legend(frameon=False, loc="best")
    a = ax[2, col]
    if HB_INTERCEPT:
        band(a, sizes, C[:, :, 0], GRAY, "constant", stat=np.median)
        a.set_title(f"{title}: constant term", loc="left", color=INK, fontweight="bold")
        a.set_ylabel("Constant (settings)")
    else:
        a.axis("off")

for a in ax.flat:
    a.set_xlabel("Riders used for training")
    a.grid(axis="y", color="#e6e5e0", lw=0.8)
    a.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
fig.text(0.01, 0.005, f"Each point: {N_REPEATS} random training subsets of that size, tested on the remaining "
         "riders (their saddle also predicted). Error: average. Coefficients: median; band = 25th–75th percentile.",
         color=MUTED, fontsize=8.5)
fig.tight_layout(rect=(0, 0.02, 1, 1))
fig.savefig(f"handlebar_learning_curve{TAG}.png", dpi=160)
print(f"Saved handlebar_learning_curve{TAG}.png")
