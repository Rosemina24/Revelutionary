"""
train_saddle.py — train + validate the SADDLE stage of the Revel fit model
==========================================================================
Run:  python train_saddle.py

What it does
  A. Builds the biomechanical features for every rider (Steps 1–4 in
     bike_fit_model.py): four (D_T, D_B) combinations → H_i, F_i.
  B. Leave-one-out (LOO): for each rider, fits the combination coefficients
     on the other N−1 riders and predicts the held-out rider. Prints a
     per-rider error table and the average expected error per setting,
     next to a "predict the training average" baseline.
  C. Learning curve: for each training-set size n, draws many random
     training subsets, tests on the riders left out, and records the error
     and the fitted coefficients. Plots how error falls and coefficients
     settle as n grows  →  saddle_learning_curve.png
  D. Fits the final coefficients on ALL riders and saves them
     →  saddle_coefficients.json  (read by predict_bike_fit.py)
"""

import json
import numpy as np
import matplotlib.pyplot as plt

from bike_fit_model import (
    select_riders, saddle_features, fit_coefficients,
    round_height, round_foreaft, HEIGHT_COMBOS, FOREAFT_COMBOS,
)

HEIGHT_ROUNDING = "floor"      # Mia's rule; "nearest" is also reported below
N_REPEATS = 2000
SHOW_ERROR_BANDS = False       # shaded 25th–75th band on the error panels (coefficient panels always keep theirs)               # random subsets per training size (learning curve)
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

hips = INPUTS[:, 0]
true_h, true_f = TRUE[:, 0], TRUE[:, 1]
N = len(hips)

# ─────────────────────────────────────────────────────────────────────────────
# A. FEATURES — combination predictions for every rider
# ─────────────────────────────────────────────────────────────────────────────
Xh, Xf = saddle_features(hips)      # Xh: H1,H2,H4   Xf: F1..F4 (N/A → 0)

rank_h = np.linalg.matrix_rank(Xh)
print(f"Height feature matrix: {Xh.shape[1]} columns, rank {rank_h}")
if rank_h < Xh.shape[1]:
    print("  NOTE: H1, H2, H4 are all of the form k_i·hip² + const, so only two of\n"
          "  them carry independent information. Predictions are still unique;\n"
          "  the individual coefficients are not (min-norm solution reported).\n")

# ─────────────────────────────────────────────────────────────────────────────
# B. LEAVE-ONE-OUT
# ─────────────────────────────────────────────────────────────────────────────
loo_h, loo_f, base_h, base_f = (np.zeros(N) for _ in range(4))
for i in range(N):
    train = np.arange(N) != i                         # everyone except rider i
    ch = fit_coefficients(Xh[train], true_h[train])   # refit height coefficients
    cf = fit_coefficients(Xf[train], true_f[train])   # refit fore-aft coefficients
    loo_h[i], loo_f[i] = Xh[i] @ ch, Xf[i] @ cf       # predict the held-out rider
    base_h[i], base_f[i] = true_h[train].mean(), true_f[train].mean()   # baseline

pred_h = round_height(loo_h, HEIGHT_ROUNDING)          # final, bike-valid settings
pred_h_near = round_height(loo_h, "nearest")
pred_f = round_foreaft(loo_f)

print("LEAVE-ONE-OUT RESULTS (each rider predicted by a model that never saw them)")
print(f"{'Rider':<10}{'Hip':>6} | {'Height true':>11}{'pred':>6}{'raw':>7}{'err':>6} | "
      f"{'F-A true':>8}{'pred':>6}{'raw':>7}{'err':>6}")
print("-" * 82)
for i in range(N):
    print(f"{NAMES[i]:<10}{hips[i]:>6.1f} | {true_h[i]:>11.1f}{pred_h[i]:>6.1f}{loo_h[i]:>7.2f}"
          f"{pred_h[i]-true_h[i]:>+6.1f} | {true_f[i]:>8.0f}{pred_f[i]:>6.0f}{loo_f[i]:>7.2f}"
          f"{pred_f[i]-true_f[i]:>+6.0f}")


def mae(a, b):
    return np.mean(np.abs(a - b))


print("\nAVERAGE EXPECTED ERROR (mean absolute LOO error, in settings)")
print(f"  Saddle height  : {mae(pred_h, true_h):.2f}  (rounded down, Mia's rule)")
print(f"                   {mae(pred_h_near, true_h):.2f}  (rounded to nearest 0.5)")
print(f"                   {mae(loo_h, true_h):.2f}  (unrounded)")
print(f"                   {mae(round_height(base_h, 'nearest'), true_h):.2f}  baseline: training average")
print(f"  Saddle fore-aft: {mae(pred_f, true_f):.2f}  (rounded)")
print(f"                   {mae(loo_f, true_f):.2f}  (unrounded)")
print(f"                   {mae(round_foreaft(base_f), true_f):.2f}  baseline: training average")
print(f"  Exact hits: height {np.mean(pred_h == true_h):.0%}, "
      f"within ±0.5 {np.mean(np.abs(pred_h-true_h) <= 0.5):.0%};  "
      f"fore-aft exact {np.mean(pred_f == true_f):.0%}, within ±1 {np.mean(np.abs(pred_f-true_f) <= 1):.0%}")

# ─────────────────────────────────────────────────────────────────────────────
# C. LEARNING CURVE — error and coefficients vs number of training riders
# ─────────────────────────────────────────────────────────────────────────────
N_MAX = MAX_TRAIN if MAX_TRAIN else N - 1          # largest training size on the curve
sizes = np.arange(4, N_MAX + 1)                          # n training riders, rest are test riders
err_h, err_f, err_bh, err_bf = (np.zeros((len(sizes), N_REPEATS)) for _ in range(4))
coef_h = np.zeros((len(sizes), N_REPEATS, Xh.shape[1]))
coef_f = np.zeros((len(sizes), N_REPEATS, Xf.shape[1]))

for s, n in enumerate(sizes):
    for r in range(N_REPEATS):
        idx = RNG.permutation(N)
        tr, te = idx[:n], idx[n:]
        ch = fit_coefficients(Xh[tr], true_h[tr])
        cf = fit_coefficients(Xf[tr], true_f[tr])
        coef_h[s, r], coef_f[s, r] = ch, cf
        err_h[s, r] = mae(round_height(Xh[te] @ ch, HEIGHT_ROUNDING), true_h[te])
        err_f[s, r] = mae(round_foreaft(Xf[te] @ cf), true_f[te])
        err_bh[s, r] = mae(round_height(true_h[tr].mean(), "nearest"), true_h[te])
        err_bf[s, r] = mae(round_foreaft(true_f[tr].mean()), true_f[te])

# EXPECTED ERROR at the largest training size on the curve (n = N_MAX):
# average error on unseen riders over {N_REPEATS} random training groups of that size
# Line values = average error at each size. At n = N − 1 every split is a
# leave-one-out split, so use the exact leave-one-out average there.
line_h, line_f = err_h.mean(axis=1), err_f.mean(axis=1)
if N_MAX == N - 1:
    line_h[-1], line_f[-1] = mae(pred_h, true_h), mae(pred_f, true_f)
curve_h, curve_f = float(line_h[-1]), float(line_f[-1])
print(f"\nEXPECTED ERROR WITH {N_MAX} TRAINING RIDERS (mean over {N_REPEATS} random groups, settings)")
print(f"  Saddle height  : {curve_h:.2f}   (baseline {err_bh[-1].mean():.2f})")
print(f"  Saddle fore-aft: {curve_f:.2f}   (baseline {err_bf[-1].mean():.2f})")

# ─────────────────────────────────────────────────────────────────────────────
# D. FINAL MODEL — fit on all riders and save
# ─────────────────────────────────────────────────────────────────────────────
final_h = fit_coefficients(Xh, true_h)
final_f = fit_coefficients(Xf, true_f)
print("\nFINAL COEFFICIENTS (all riders)")
print("  Saddle height   = " + " ".join(f"{c:+.4f}·H{k+1}" for c, k in zip(final_h, HEIGHT_COMBOS)))
print("  Saddle fore-aft = " + " ".join(f"{c:+.4f}·F{k+1}" for c, k in zip(final_f, FOREAFT_COMBOS)))

with open(f"saddle_coefficients{TAG}.json", "w") as fh:
    json.dump({
        "height_combos": [k + 1 for k in HEIGHT_COMBOS],
        "foreaft_combos": [k + 1 for k in FOREAFT_COMBOS],
        "coef_height": final_h.tolist(),
        "coef_foreaft": final_f.tolist(),
        "height_rounding": HEIGHT_ROUNDING,
        "n_riders": int(N),
        "loo_mae_height": float(mae(pred_h, true_h)),
        "loo_mae_foreaft": float(mae(pred_f, true_f)),
        "curve_n": int(N_MAX), "curve_mae_height": curve_h, "curve_mae_foreaft": curve_f,
    }, fh, indent=2)
print(f"Saved saddle_coefficients{TAG}.json")

# ─────────────────────────────────────────────────────────────────────────────
# PLOT
# ─────────────────────────────────────────────────────────────────────────────
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
GRAY, INK, MUTED = "#8a8a85", "#1f1f1e", "#5f5e5a"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#c9c8c2", "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False})

fig, ax = plt.subplots(2, 2, figsize=(12, 8.5))


def band(a, x, data, color, label, ls="-", fill=True, line=None):
    if fill:
        a.fill_between(x, np.percentile(data, 25, axis=1), np.percentile(data, 75, axis=1),
                       color=color, alpha=0.15, lw=0)
    a.plot(x, data.mean(axis=1) if line is None else line, color=color, lw=2, ls=ls, label=label)


for a, e, ln, b, title in [(ax[0, 0], err_h, line_h, err_bh, "Saddle height"),
                       (ax[0, 1], err_f, line_f, err_bf, "Saddle fore-aft")]:
    band(a, sizes, e, BLUE, fill=SHOW_ERROR_BANDS, line=ln, label="Biomechanical model")
    band(a, sizes, b, GRAY, "Baseline: predict training average", ls="--", fill=SHOW_ERROR_BANDS)
    v = ln[-1]                            # expected error at the largest training size
    a.scatter([sizes[-1]], [v], s=36, color=BLUE, zorder=5, edgecolors="white", linewidths=1.5)
    a.annotate(f"{v:.2f} at n = {sizes[-1]}", (sizes[-1], v), xytext=(-8, 12), textcoords="offset points",
               ha="right", color=INK, fontsize=9.5, fontweight="bold")
    a.set_title(f"{title}: error on unseen riders", loc="left", color=INK, fontweight="bold")
    a.set_xlabel("Riders used for training")
    a.set_ylabel("Mean absolute error (settings)")
    a.set_ylim(bottom=0)
    a.grid(axis="y", color="#e6e5e0", lw=0.8)
    a.legend(frameon=False, loc="lower left" if a is ax[0, 0] else "upper right")

for a, C, labels, title in [(ax[1, 0], coef_h, [f"H{k+1}" for k in HEIGHT_COMBOS], "Saddle height"),
                            (ax[1, 1], coef_f, [f"F{k+1}" for k in FOREAFT_COMBOS], "Saddle fore-aft")]:
    for j, (lab, col) in enumerate(zip(labels, [BLUE, ORANGE, AQUA, YELLOW])):
        med = np.median(C[:, :, j], axis=1)
        a.fill_between(sizes, np.percentile(C[:, :, j], 25, axis=1),
                       np.percentile(C[:, :, j], 75, axis=1), color=col, alpha=0.15, lw=0)
        a.plot(sizes, med, color=col, lw=2, label=lab)
        a.annotate(lab, (sizes[-1], med[-1]), xytext=(6, 0), textcoords="offset points",
                   va="center", color=INK, fontsize=9)
    a.axhline(0, color="#c9c8c2", lw=0.8)
    a.set_title(f"{title}: coefficients (median, IQR band)", loc="left", color=INK, fontweight="bold")
    a.set_xlabel("Riders used for training")
    a.set_ylabel("Coefficient value")
    a.grid(axis="y", color="#e6e5e0", lw=0.8)
    a.legend(frameon=False, ncol=4, loc="upper right")

for a in ax.flat:
    a.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
fig.text(0.01, 0.005, f"Each point: {N_REPEATS} random training subsets of that size, tested on the "
         "remaining riders. Top: average error. Bottom: median coefficient; band = 25th–75th percentile.",
         color=MUTED, fontsize=8.5)
fig.tight_layout(rect=(0, 0.02, 1, 1))
fig.savefig(f"saddle_learning_curve{TAG}.png", dpi=160)
print(f"Saved saddle_learning_curve{TAG}.png")
