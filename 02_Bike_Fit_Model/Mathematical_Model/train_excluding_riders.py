"""
train_excluding_riders.py — retrain BOTH stages with chosen riders left out
=====================================================================
Run:  python train_excluding_riders.py

Same method as before (saddle: combination regression; handlebars: posture
sweep + intercept/min/max regression), just without the riders listed in EXCLUDE (currently Rider_017 and Rider_004).

  1. Saddle stage    → train_saddle.py    --exclude <EXCLUDE>
  2. Handlebar stage → train_handlebar.py --exclude <EXCLUDE>
     (leave-one-out, learning curves and final coefficients, as before)
  3. Writes revel_bike_fit_without_<names>.py — a copy of the standalone
     predictor with the new coefficients and expected errors pasted in.

Files needed in the same folder: bike_fit_model.py, train_saddle.py,
train_handlebar.py, revel_bike_fit.py. Full-data results are not overwritten;
every new file ends in _without_<names>.

To leave out other riders, edit EXCLUDE (names exactly as in bike_fit_model.py).
"""

import json
import re
import subprocess
import sys

EXCLUDE = ["Rider_017", "Rider_004"]
TAG = "_without_" + "_".join(re.sub(r"\W+", "_", n).strip("_") for n in EXCLUDE)

# ── 1–2. train both stages (saddle must run first: handlebars start from it) ──
for script in ["train_saddle.py", "train_handlebar.py"]:
    print("=" * 90 + f"\n{script}\n" + "=" * 90)
    subprocess.run([sys.executable, script, "--exclude", *EXCLUDE], check=True)

# ── 3. standalone predictor with the new coefficients ────────────────────────
with open(f"saddle_coefficients{TAG}.json") as f:
    s = json.load(f)
with open(f"handlebar_coefficients{TAG}.json") as f:
    h = json.load(f)

src = open("revel_bike_fit.py").read()
replacements = {
    "SADDLE_HEIGHT_COEF": "{" + ", ".join(f"{k}: {v!r}" for k, v in zip(s["height_combos"], s["coef_height"])) + "}",
    "SADDLE_FOREAFT_COEF": "{" + ", ".join(f"{k}: {v!r}" for k, v in zip(s["foreaft_combos"], s["coef_foreaft"])) + "}",
    "BAR_HEIGHT_COEF": "dict(const={!r}, min={!r}, max={!r})".format(*h["coef_height"]),
    "BAR_FOREAFT_COEF": "dict(const={!r}, min={!r}, max={!r})".format(*h["coef_foreaft"]),
    "EXPECTED_ERROR": "dict(saddle_h={:.2f}, saddle_fa={:.2f}, bar_h={:.2f}, bar_fa={:.2f})".format(
        s["loo_mae_height"], s["loo_mae_foreaft"], h["loo_mae_height"], h["loo_mae_foreaft"]),
}
for name, value in replacements.items():
    # replace the whole assignment (it may span several lines, up to the closing bracket)
    src, n = re.subn(rf"^{name} = (?:\{{.*?\}}|dict\(.*?\))\n", f"{name} = {value}\n",
                     src, count=1, flags=re.S | re.M)
    assert n == 1, f"could not update {name} in revel_bike_fit.py"
src = re.sub(r"trained(\s+)on \d+ riders", lambda m: f"trained{m.group(1)}on {s['n_riders']} riders (excluded: {', '.join(EXCLUDE)})", src, count=1)
src = src.replace("# TRAINED COEFFICIENTS (24 riders)",
                  f"# TRAINED COEFFICIENTS ({s['n_riders']} riders, excluded: {', '.join(EXCLUDE)})")

out = f"revel_bike_fit{TAG}.py"
open(out, "w").write(src)
print("=" * 90 + f"\nSaved {out}  →  python {out}")
