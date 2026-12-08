"""
revel_bike_fit.py — Revel bike-fit predictor (standalone)
=========================================================
Enter a rider's hip, wrist, elbow and shoulder heights (cm) and get the
four recommended Revel settings: saddle height, saddle fore-aft,
handlebar height, handlebar fore-aft.

Run:  python revel_bike_fit.py                  (asks for the four heights)
  or: python revel_bike_fit.py 97 83 108 145    (hip wrist elbow shoulder)

After showing the settings, it asks whether the rider wants them saved. If
yes, it asks for their email address and saves the four settings with it in an
Excel file (RECORDS_FILE below), creating the file on first use. Each email has
one row: saving again with the same email replaces the earlier settings.

Needs numpy and openpyxl (pip install numpy openpyxl). The coefficients below
were trained on 22 riders (excluded: two designated riders) fitted at Revel (train_saddle.py /
train_handlebar.py). After retraining with more riders, paste the new values
into TRAINED COEFFICIENTS.

FOR THE WEBSITE: the command-line prompts live only in main(). The website
backend should call these functions directly with the values from its form:
    predict(hip, wrist, elbow, shoulder)  → dict of the four settings
    clean_email(text)                     → validated, lower-case email (ValueError if bad)
    save_rider_record(email, result)      → saves or updates that email's row in RECORDS_FILE
"""

import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

# ═════════════════════════════════════════════════════════════════════════════
# SAVED-RECORDS SETTINGS
# ═════════════════════════════════════════════════════════════════════════════
RECORDS_FILE = Path(__file__).resolve().parent / "revel_rider_settings.xlsx"
RECORD_COLUMNS = ["Email", "Saddle height", "Saddle fore-aft", "Handlebar height",
                  "Handlebar fore-aft", "Date saved"]

# ═════════════════════════════════════════════════════════════════════════════
# TRAINED COEFFICIENTS (22 riders, excluded: two designated riders)
# ═════════════════════════════════════════════════════════════════════════════
# Saddle height   = a1·H1 + a2·H2 + a4·H4          (H_i = height from combination i)
SADDLE_HEIGHT_COEF = {1: -1.4998757222795263, 2: 2.9356522798052733, 4: -1.1661452595750983}
# Saddle fore-aft = b1·F1 + b2·F2 + b3·F3 + b4·F4  (F_i = fore-aft from combination i, N/A → 0)
SADDLE_FOREAFT_COEF = {1: 0.009052093499870068, 2: -0.00911062217673174, 3: 0.04808433593297678, 4: -0.05544075020993025}
# Handlebar setting = const + c_min·(lowest accepted candidate) + c_max·(highest accepted candidate)
BAR_HEIGHT_COEF = dict(const=2.4323413082660537, min=-0.06107447478117521, max=0.43704566586995797)
BAR_FOREAFT_COEF = dict(const=-21.378469502968592, min=-1.0857550647361678, max=1.2964032266863343)
# Expected error from leave-one-out testing, in settings
EXPECTED_ERROR = dict(saddle_h=0.75, saddle_fa=1.23, bar_h=0.66, bar_fa=1.91)

# ═════════════════════════════════════════════════════════════════════════════
# FIXED CONSTANTS: anatomy, biomechanics, Revel bike geometry (cm, degrees)
# ═════════════════════════════════════════════════════════════════════════════
FEMUR_RATIO, TIBIA_RATIO = 0.462, 0.464         # fraction of hip height
CRANK_R = 19.0
KNEE_TOP = (115.0, 110.0)                       # knee flexion at top of stroke (max, min)
KNEE_BOTTOM = (35.0, 25.0)                      # knee flexion at bottom of stroke (max, min)

SADDLE_REF = (-16.0, 45.5)                      # saddle centre, all settings 0
SADDLE_H_STEP = (-0.86, 2.35)                   # (dx, dy) per +1 saddle height
SADDLE_FA_DX = -0.67                            # dx per +1 saddle fore-aft
BAR_REF = (44.0, 68.5)                          # handlebar junction, all settings 0
BAR_H_STEP = (-0.22, 2.49)                      # (dx, dy) per +1 handlebar height
BAR_FA_DX = 0.71                                # dx per +1 handlebar fore-aft

BACK_ANGLE = (50, 65)                           # β, degrees
SHOULDER_WRIST_ANGLE = (65, 75)                 # α_W
ELBOW_FLEXION = (11, 27)                        # θ_E
SHOULDER_ELBOW_LIMITS = (60.0, 70.0)            # accepted α_E

SETTING_LIMITS = dict(saddle_h=(0, 13), saddle_fa=(-5, 6), bar_h=(0, 5.5), bar_fa=(-12, 3))


# ═════════════════════════════════════════════════════════════════════════════
# STAGE 1 — SADDLE (from hip height only)
# ═════════════════════════════════════════════════════════════════════════════
def saddle_settings(hip):
    femur, tibia = FEMUR_RATIO * hip, TIBIA_RATIO * hip

    def hip_to_pedal(flexion):                  # law of cosines across the knee
        return np.sqrt(femur**2 + tibia**2 - 2 * femur * tibia * np.cos(np.radians(180 - flexion)))

    D_T = [hip_to_pedal(a) for a in KNEE_TOP]   # [min, max] top-of-stroke distance
    D_B = [hip_to_pedal(a) for a in KNEE_BOTTOM]
    combos = {1: (D_T[0], D_B[0]), 2: (D_T[0], D_B[1]), 3: (D_T[1], D_B[0]), 4: (D_T[1], D_B[1])}

    H, F = {}, {}
    for k, (dt, db) in combos.items():
        y = (db**2 - dt**2) / (4 * CRANK_R)                       # saddle height above crank
        x_sq = db**2 - (y + CRANK_R) ** 2
        H[k] = (y - SADDLE_REF[1]) / SADDLE_H_STEP[1]             # height setting
        if x_sq < 0:                                               # posture impossible → N/A
            F[k] = 0.0
        else:
            x = -np.sqrt(x_sq)
            F[k] = (x - (SADDLE_REF[0] + SADDLE_H_STEP[0] * H[k])) / SADDLE_FA_DX

    h_raw = sum(c * H[k] for k, c in SADDLE_HEIGHT_COEF.items())
    f_raw = sum(c * F[k] for k, c in SADDLE_FOREAFT_COEF.items())
    h = np.floor(h_raw * 2 + 1e-9) / 2                            # round DOWN to 0.5 (Mia's rule)
    f = round(f_raw)
    return clip(h, "saddle_h"), clip(f, "saddle_fa"), h_raw, f_raw


# ═════════════════════════════════════════════════════════════════════════════
# STAGE 2 — HANDLEBARS (from the saddle position + humerus, radius, torso)
# ═════════════════════════════════════════════════════════════════════════════
def handlebar_settings(saddle_h, saddle_fa, torso, humerus, radius):
    # starting point: hip = saddle centre for the recommended saddle settings
    x_H = SADDLE_REF[0] + SADDLE_H_STEP[0] * saddle_h + SADDLE_FA_DX * saddle_fa
    y_H = SADDLE_REF[1] + SADDLE_H_STEP[1] * saddle_h

    # every posture: β × α_W × θ_E in 1° steps (16 × 11 × 17 = 2992)
    B, AW, TE = (a.ravel() for a in np.meshgrid(
        np.arange(BACK_ANGLE[0], BACK_ANGLE[1] + 1),
        np.arange(SHOULDER_WRIST_ANGLE[0], SHOULDER_WRIST_ANGLE[1] + 1),
        np.arange(ELBOW_FLEXION[0], ELBOW_FLEXION[1] + 1), indexing="ij"))
    r = np.radians

    x_S, y_S = x_H + torso * np.cos(r(B)), y_H + torso * np.sin(r(B))            # shoulder
    d_SW = np.sqrt(humerus**2 + radius**2 + 2 * humerus * radius * np.cos(r(TE)))  # shoulder→wrist
    psi = 180 - B - AW
    x_W, y_W = x_S + d_SW * np.cos(r(psi)), y_S - d_SW * np.sin(r(psi))          # wrist = grip

    delta = np.degrees(np.arccos((humerus**2 + d_SW**2 - radius**2) / (2 * humerus * d_SW)))
    alpha_E = AW - delta
    ok = (alpha_E >= SHOULDER_ELBOW_LIMITS[0]) & (alpha_E <= SHOULDER_ELBOW_LIMITS[1]) & (x_W > x_S)
    if not ok.any():
        raise ValueError("No realistic riding posture found for these measurements.")

    bh = (y_W[ok] - BAR_REF[1]) / BAR_H_STEP[1]                                   # candidates
    bf = (x_W[ok] - (BAR_REF[0] + BAR_H_STEP[0] * bh)) / BAR_FA_DX

    h_raw = BAR_HEIGHT_COEF["const"] + BAR_HEIGHT_COEF["min"] * bh.min() + BAR_HEIGHT_COEF["max"] * bh.max()
    f_raw = BAR_FOREAFT_COEF["const"] + BAR_FOREAFT_COEF["min"] * bf.min() + BAR_FOREAFT_COEF["max"] * bf.max()
    h = np.round(h_raw * 2) / 2                                                    # nearest 0.5
    f = round(f_raw)
    return clip(h, "bar_h"), clip(f, "bar_fa"), h_raw, f_raw, int(ok.sum())


def clip(v, key):
    lo, hi = SETTING_LIMITS[key]
    return float(min(max(v, lo), hi)) + 0.0


# ═════════════════════════════════════════════════════════════════════════════
# FULL PIPELINE
# ═════════════════════════════════════════════════════════════════════════════
def predict(hip, wrist, elbow, shoulder):
    humerus, radius, torso = shoulder - elbow, elbow - wrist, shoulder - hip
    if min(humerus, radius, torso) <= 0:
        raise ValueError("Heights must increase: wrist < elbow < shoulder, and hip < shoulder.")
    sh, sf, sh_raw, sf_raw = saddle_settings(hip)
    bh, bf, bh_raw, bf_raw, n_ok = handlebar_settings(sh, sf, torso, humerus, radius)
    return dict(saddle_h=sh, saddle_fa=sf, bar_h=bh, bar_fa=bf,
                raw=dict(saddle_h=sh_raw, saddle_fa=sf_raw, bar_h=bh_raw, bar_fa=bf_raw),
                humerus=humerus, radius=radius, torso=torso, postures=n_ok)


# ═════════════════════════════════════════════════════════════════════════════
# SAVING RIDER RECORDS (Excel)
# ═════════════════════════════════════════════════════════════════════════════
# one "@", no spaces, and a dot in the domain, e.g. rider@example.com
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+'-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}$")


def clean_email(text):
    """Trim, lower-case and check an email address. The pattern only allows
    characters that can appear in an address, so text such as '=SUM(...)'
    cannot be stored as a spreadsheet formula."""
    email = str(text).strip().lower()
    if not email:
        raise ValueError("Email cannot be empty.")
    if len(email) > 254:
        raise ValueError("Email is too long.")
    if not _EMAIL_RE.match(email) or ".." in email:
        raise ValueError("Please enter a valid email address, e.g. rider@example.com.")
    return email


class _FileLock:
    """Lets only one save write to the spreadsheet at a time (website visitors
    can submit at the same moment). Uses a lock file next to the spreadsheet."""

    def __init__(self, path, timeout=10.0, stale_after=60.0):
        self.lock = Path(str(path) + ".lock")
        self.timeout, self.stale_after = timeout, stale_after

    def __enter__(self):
        start = time.time()
        while True:
            try:
                fd = os.open(self.lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.close(fd)
                return self
            except FileExistsError:
                try:   # remove a lock left behind by a crashed save
                    if time.time() - self.lock.stat().st_mtime > self.stale_after:
                        self.lock.unlink(missing_ok=True)
                        continue
                except FileNotFoundError:
                    continue
                if time.time() - start > self.timeout:
                    raise TimeoutError("The records file is busy. Please try again.")
                time.sleep(0.05)

    def __exit__(self, *exc):
        self.lock.unlink(missing_ok=True)


def save_rider_record(email, result, path=RECORDS_FILE):
    """Save a rider's four settings under their email (file created with a header
    row if missing). If the email is already saved, its row is updated with the
    new settings instead of adding a second row.
    email: cleaned email; result: dict from predict()."""
    from openpyxl import Workbook, load_workbook
    from openpyxl.styles import Font

    path = Path(path)
    values = [email, result["saddle_h"], result["saddle_fa"],
              result["bar_h"], result["bar_fa"], datetime.now().replace(microsecond=0)]

    with _FileLock(path):
        if path.exists():
            wb = load_workbook(path)
            ws = wb.active
        else:
            wb = Workbook()
            ws = wb.active
            ws.title = "Riders"
            ws.append(RECORD_COLUMNS)
            for cell in ws[1]:
                cell.font = Font(bold=True)
            ws.freeze_panes = "A2"
            for col, width in zip("ABCDEF", [32, 14, 16, 17, 19, 20]):
                ws.column_dimensions[col].width = width

        r = next((i for i in range(2, ws.max_row + 1)
                  if str(ws.cell(i, 1).value or "").strip().lower() == email), None)
        if r is None:
            ws.append(values)
            r = ws.max_row
        else:
            for c, v in enumerate(values, start=1):
                ws.cell(r, c).value = v
        ws.cell(r, 1).number_format = "@"
        ws.cell(r, 2).number_format = ws.cell(r, 4).number_format = "0.0"
        ws.cell(r, 3).number_format = ws.cell(r, 5).number_format = "0"
        ws.cell(r, 6).number_format = "MM/DD/YYYY HH:MM"
        tmp = path.with_name(path.stem + ".tmp.xlsx")   # write a copy, then swap it in,
        wb.save(tmp)                                     # so a crash can't corrupt the file
        os.replace(tmp, path)
    return path


# ═════════════════════════════════════════════════════════════════════════════
# COMMAND-LINE INTERFACE (the website replaces this part with its own pages)
# ═════════════════════════════════════════════════════════════════════════════
def ask(label):
    while True:
        try:
            v = float(input(f"  {label} height (cm): "))
            if v > 0:
                return v
        except ValueError:
            pass
        print("    Please enter a positive number.")


def ask_valid(prompt, check):
    while True:
        try:
            return check(input(prompt))
        except ValueError as e:
            print(f"    {e}")


def ask_yes_no(prompt):
    while True:
        a = input(prompt).strip().lower()
        if a in ("y", "yes"):
            return True
        if a in ("n", "no"):
            return False
        print("    Please answer y or n.")


def main():
    # ── 1. measurements ─────────────────────────────────────────────────────
    if len(sys.argv) == 5:
        hip, wrist, elbow, shoulder = map(float, sys.argv[1:])
    else:
        print("Enter the rider's measurements (standing, in cm):")
        hip, wrist, elbow, shoulder = ask("Hip"), ask("Wrist"), ask("Elbow"), ask("Shoulder")

    # ── 2. predict and show the four settings ───────────────────────────────
    try:
        p = predict(hip, wrist, elbow, shoulder)
    except ValueError as e:
        print(f"\nCould not compute settings: {e}")
        sys.exit(1)

    print(f"\nHumerus {p['humerus']:.1f} cm, radius {p['radius']:.1f} cm, torso {p['torso']:.1f} cm"
          f"  ({p['postures']} realistic postures)")
    print("\nRECOMMENDED REVEL SETTINGS")
    rows = [("Saddle height", "saddle_h", ".1f"), ("Saddle fore-aft", "saddle_fa", ".0f"),
            ("Handlebar height", "bar_h", ".1f"), ("Handlebar fore-aft", "bar_fa", ".0f")]
    for label, k, fmt in rows:
        print(f"  {label:<19}{p[k]:>6{fmt}}     (typical error ±{EXPECTED_ERROR[k]:.2f})")

    # ── 3. offer to save ────────────────────────────────────────────────────
    print("\nWould you like us to save these settings for your next visit?")
    print("To save them, we just need your email address.")
    if not ask_yes_no("Save my settings? (y/n): "):
        print("\nNo problem. Please keep your notecard with these settings in a secure place.")
        return

    email = ask_valid("  Email: ", clean_email)

    # ── 4. append to the spreadsheet ────────────────────────────────────────
    try:
        path = save_rider_record(email, p)
    except PermissionError:
        print("\nCould not save: the spreadsheet is open in another program. Close it and try again.")
        sys.exit(1)
    except TimeoutError as e:
        print(f"\nCould not save: {e}")
        sys.exit(1)
    print(f"\nThanks! Your settings have been saved under {email}.")
    print(f"(Records file: {path})")


if __name__ == "__main__":
    main()
