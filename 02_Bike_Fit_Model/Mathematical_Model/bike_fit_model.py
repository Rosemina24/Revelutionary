"""
bike_fit_model.py  —  Revel bike-fit model, SADDLE stage
=========================================================

Pipeline (Section 3.2.1.4 of the report):

  inputs (cm): hip, wrist, elbow, shoulder height
      │
      ├─ STEP 0  derived segment lengths
      │          humerus = shoulder − elbow
      │          radius  = elbow − wrist
      │          torso   = shoulder − hip
      │
      ├─ STEP 1  leg segments from hip height (Section 2.4.2.5 ratios)
      │          femur F = 0.462·hip,  tibia T = 0.464·hip
      │
      ├─ STEP 2  hip-to-pedal distances from recommended knee-flexion bounds
      │          D = sqrt(F² + T² − 2·F·T·cos(180° − flexion))
      │          top dead centre    : flexion 110°–115°  →  D_T (max, min)
      │          bottom dead centre : flexion  25°– 35°  →  D_B (max, min)
      │
      ├─ STEP 3  four (D_T, D_B) combinations → saddle (x, y) in crank frame
      │          y = (D_B² − D_T²) / 4r
      │          x = −sqrt(D_B² − (y + r)²)      (undefined if D_T + 2r ≤ D_B)
      │
      ├─ STEP 4  (x, y) → Revel settings for each combination, H_i and F_i
      │          y = 45.5 + 2.35·H
      │          x = −16 − 0.86·H − 0.67·F
      │
      └─ STEP 5  linear combination (least squares, no intercept) of the
                 combination predictions → final saddle height / fore-aft
                 height   : H1, H2, H4        (combo 3 excluded)
                 fore-aft : F1, F2, F3, F4    (undefined → 0)

Handlebar stage will be added later; the derived arm/torso lengths are
already computed here so that stage can plug straight in.
"""

import numpy as np

# ─────────────────────────────────────────────────────────────────────────────
# TRAINING DATA  (measured at Revel; heights in cm, settings as set by Mia)
# columns: hip, wrist, elbow, shoulder | saddle_h, saddle_fa, bar_h, bar_fa
# ─────────────────────────────────────────────────────────────────────────────
DATA = [
    ("Rider_001",    101,   96,   122,   157,  9.5,  2, 4.5,  -3),
    ("Rider_002",    92,   82,   105,   138,  6.5,  0, 3.0,  -6),
    ("Rider_003",     96,   81,   106,   142,  7.0,  0, 2.5,   0),
    ("Rider_004",    101,   89,   114,   149,  9.5,  2, 5.0, -12),
    ("Rider_005",     96,   83,   106,   139,  7.0,  2, 2.5,  -6),
    ("Rider_006",       99,   85,   110,   142,  8.0,  0, 4.0,  -6),
    ("Rider_007",    89,   75,    98,   130,  6.0,  0, 1.5,  -7),
    ("Rider_008",   87,   76,   102,   132,  5.0, -2, 1.0,  -4),
    ("Rider_009",  94,   89,   110,   141,  7.5,  0, 3.5,  -5),
    ("Rider_010",      94,   78,   103,   136,  7.5,  1, 3.0,  -2),
    ("Rider_011",    97,   83,   108,   145,  9.0,  1, 4.0,   0),
    ("Rider_012",      85,   74,   101,   134,  5.5,  1, 1.5,  -7),
    ("Rider_013",     92.5, 80.5, 100.5, 132,  6.0,  2, 3.0, -10),
    ("Rider_014", 110,   90,   120,   163, 13.0,  4, 5.5,   3),
    ("Rider_015",    87,   82,   104,   133,  5.5,  1, 3.0,  -8),
    ("Rider_016",      91,   73,    97,   130,  5.0,  0, 2.0,  -5),
    ("Rider_017",       86,   77,   100,   134,  4.0, -1, 0.5, -12),
    ("Rider_018",       83,   78,    99,   131,  5.0,  0, 2.0, -11),
    ("Rider_019",     99,   89,   116,   153,  7.5,  0, 3.0,   0),
    ("Rider_020",      83,   74,    96,   128,  4.5,  0, 1.5,  -8),
    ("Rider_021",     101,   92,   116,   155,  8.0,  2, 3.5,  -3),
    ("Rider_022",      97,   82,   106,   141,  8.0,  0, 3.5,  -2),
    ("Rider_023",     85,   79,   103,   136,  5.5,  2, 3.0, -10),
    ("Rider_024",      94,   88,   113,   148,  8.0,  0, 4.0,  -4),
]
NAMES = [row[0] for row in DATA]
INPUTS = np.array([row[1:5] for row in DATA], dtype=float)     # hip, wrist, elbow, shoulder
TRUE = np.array([row[5:9] for row in DATA], dtype=float)       # saddle_h, saddle_fa, bar_h, bar_fa


def select_riders(exclude=()):
    """Training data with the named riders left out (e.g. exclude=["Rider_014"])."""
    unknown = set(exclude) - set(NAMES)
    if unknown:
        raise ValueError(f"Unknown rider name(s): {sorted(unknown)}. Valid names: {NAMES}")
    rows = [r for r in DATA if r[0] not in exclude]
    return ([r[0] for r in rows],
            np.array([r[1:5] for r in rows], dtype=float),
            np.array([r[5:9] for r in rows], dtype=float))

# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS: anatomy, biomechanics, Revel geometry (Figure 45)
# ─────────────────────────────────────────────────────────────────────────────
FEMUR_RATIO, TIBIA_RATIO = 0.462, 0.464
CRANK_R = 19.0                                  # cm
TDC_FLEX = (115.0, 110.0)                       # (max, min) flexion at top    → (D_T min, D_T max)
BDC_FLEX = (35.0, 25.0)                         # (max, min) flexion at bottom → (D_B min, D_B max)

SADDLE_REF = (-16.0, 45.5)                      # saddle centre with all settings = 0
SH_DY, SH_DX = 2.35, -0.86                      # per +1 saddle-height setting
SFA_DX = -0.67                                  # per +1 saddle fore-aft setting
SH_RANGE, SH_STEP = (0.0, 13.0), 0.5
SFA_RANGE, SFA_STEP = (-5.0, 6.0), 1.0

# Combination order matches Tables 22–24:
#   1 = (D_T min, D_B min)   2 = (D_T min, D_B max)
#   3 = (D_T max, D_B min)   4 = (D_T max, D_B max)
COMBOS = [(0, 0), (0, 1), (1, 0), (1, 1)]
HEIGHT_COMBOS = [0, 1, 3]                       # H1, H2, H4  (combo 3 excluded)
FOREAFT_COMBOS = [0, 1, 2, 3]                   # F1..F4      (N/A → 0)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 0 — derived segment lengths (used by the handlebar stage later)
# ─────────────────────────────────────────────────────────────────────────────
def derived_lengths(hip, wrist, elbow, shoulder):
    return {
        "hip": hip,
        "humerus": shoulder - elbow,
        "radius": elbow - wrist,
        "torso": shoulder - hip,
    }


# ─────────────────────────────────────────────────────────────────────────────
# STEPS 1–2 — femur/tibia, then hip-to-pedal distance via law of cosines
# ─────────────────────────────────────────────────────────────────────────────
def hip_to_pedal(hip, flexion_deg):
    F, T = FEMUR_RATIO * hip, TIBIA_RATIO * hip
    interior = np.radians(180.0 - flexion_deg)  # knee interior angle
    return np.sqrt(F**2 + T**2 - 2 * F * T * np.cos(interior))


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 — saddle (x, y) for one (D_T, D_B) pair
# ─────────────────────────────────────────────────────────────────────────────
def saddle_xy(D_T, D_B, r=CRANK_R):
    y = (D_B**2 - D_T**2) / (4 * r)
    x_sq = D_B**2 - (y + r) ** 2
    x = -np.sqrt(x_sq) if x_sq >= 0 else np.nan   # NaN = triangle (D_T, 2r, D_B) impossible
    return x, y


# ─────────────────────────────────────────────────────────────────────────────
# STEP 4 — (x, y) → continuous Revel saddle settings
# Continuous (unrounded) values are used as regression features: rounding here
# would only add noise. Rounding happens once, on the final prediction.
# ─────────────────────────────────────────────────────────────────────────────
def xy_to_saddle_settings(x, y):
    H = (y - SADDLE_REF[1]) / SH_DY
    x_after_height = SADDLE_REF[0] + SH_DX * H
    Fa = (x - x_after_height) / SFA_DX if not np.isnan(x) else np.nan
    return H, Fa


def combination_predictions(hip):
    """Steps 1–4 for one rider → (H[4], F[4], x[4], y[4])."""
    D_T = [hip_to_pedal(hip, a) for a in TDC_FLEX]
    D_B = [hip_to_pedal(hip, a) for a in BDC_FLEX]
    H, Fa, X, Y = [], [], [], []
    for it, ib in COMBOS:
        x, y = saddle_xy(D_T[it], D_B[ib])
        h, f = xy_to_saddle_settings(x, y)
        H.append(h); Fa.append(f); X.append(x); Y.append(y)
    return np.array(H), np.array(Fa), np.array(X), np.array(Y)


def saddle_features(hips):
    """Design matrices for the two regressions (rows = riders)."""
    Xh, Xf = [], []
    for hip in np.atleast_1d(hips):
        H, Fa, _, _ = combination_predictions(hip)
        Xh.append(H[HEIGHT_COMBOS])
        Xf.append(np.nan_to_num(Fa[FOREAFT_COMBOS], nan=0.0))   # undefined → 0
    return np.array(Xh), np.array(Xf)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 5 — least-squares combination coefficients (no intercept)
# ─────────────────────────────────────────────────────────────────────────────
def fit_coefficients(X, y):
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)   # minimum-norm solution if rank-deficient
    return coef


def round_height(v, mode="floor"):
    """Mia's rule = round DOWN to the nearest 0.5; 'nearest' offered for comparison."""
    v = np.asarray(v, dtype=float) / SH_STEP
    v = np.floor(v + 1e-9) if mode == "floor" else np.round(v)
    return np.clip(v * SH_STEP, *SH_RANGE)


def round_foreaft(v):
    return np.clip(np.round(np.asarray(v, dtype=float)), *SFA_RANGE) + 0.0   # +0.0 avoids "-0"


def predict_saddle(hip, coef_h, coef_f, height_rounding="floor"):
    Xh, Xf = saddle_features([hip])
    h_cont, f_cont = float(Xh[0] @ coef_h), float(Xf[0] @ coef_f)
    return {
        "saddle_height": float(round_height(h_cont, height_rounding)),
        "saddle_fore_aft": float(round_foreaft(f_cont)),
        "saddle_height_raw": h_cont,
        "saddle_fore_aft_raw": f_cont,
    }


# =============================================================================
# HANDLEBAR STAGE  (scanned workflow + handlebar_envelope.py, in cm)
# =============================================================================
#   hip  H  = saddle centre given by the SADDLE settings (x_H, y_H)
#   i)   shoulder S = H + L_T·(cos β, sin β)                  L_T = torso
#   ii)  reach d_SW = sqrt(U² + R² + 2·U·R·cos θ_E)           U = humerus, R = radius
#        ψ = 180 − β − α_W ;  W = S + d_SW·(cos ψ, −sin ψ)    wrist = grip point
#   iii) δ = acos((U² + d_SW² − R²) / (2·U·d_SW)) ;  α_E = α_W − δ
#        accept only 60° ≤ α_E ≤ 70° and W in front of S
#   iv)  every accepted W → handlebar settings
#        height   = (y_W − 68.5) / 2.49
#        fore-aft = (x_W − [44 − 0.22·height]) / 0.71
#   v)   combine the accepted set into one setting with coefficients
#        learned from the true settings (see train_handlebar.py)
# -----------------------------------------------------------------------------
HB_RANGES = dict(beta=(50.0, 65.0), alpha_W=(65.0, 75.0), theta_E=(11.0, 27.0))
ALPHA_E_LIMITS = (60.0, 70.0)
ANGLE_STEP = 1.0

BAR_REF = (44.0, 68.5)                          # handlebar junction, all settings = 0
BH_DY, BH_DX = 2.49, -0.22                      # per +1 handlebar-height setting
BFA_DX = 0.71                                   # per +1 handlebar fore-aft setting (forward)
BH_RANGE, BH_STEP = (0.0, 5.5), 0.5             # 5.5 used for a rider, so allowed
BFA_RANGE = (-12.0, 3.0)


def _grid(lo, hi, step=ANGLE_STEP):
    return np.arange(lo, hi + step / 2, step)


# all 16 × 11 × 17 = 2992 (β, α_W, θ_E) postures, built once
_B, _AW, _TE = (a.ravel() for a in np.meshgrid(
    _grid(*HB_RANGES["beta"]), _grid(*HB_RANGES["alpha_W"]), _grid(*HB_RANGES["theta_E"]),
    indexing="ij"))


def hip_from_saddle(saddle_h, saddle_fa):
    """Saddle settings → saddle centre (x_H, y_H) in the crank frame, cm."""
    x = SADDLE_REF[0] + SH_DX * saddle_h + SFA_DX * saddle_fa
    y = SADDLE_REF[1] + SH_DY * saddle_h
    return x, y


def handlebar_candidates(x_H, y_H, torso, humerus, radius):
    """Steps i–iv for every posture in the grid (vectorised).
    Returns a dict of arrays incl. the 'passed' mask and the setting for each W."""
    d2r = np.radians
    # i) shoulder
    x_S = x_H + torso * np.cos(d2r(_B))
    y_S = y_H + torso * np.sin(d2r(_B))
    # ii) shoulder → wrist reach and direction
    d_SW = np.sqrt(humerus**2 + radius**2 + 2 * humerus * radius * np.cos(d2r(_TE)))
    psi = 180.0 - _B - _AW
    x_W = x_S + d_SW * np.cos(d2r(psi))
    y_W = y_S - d_SW * np.sin(d2r(psi))
    # iii) implied elbow angle check
    delta = np.degrees(np.arccos((humerus**2 + d_SW**2 - radius**2) / (2 * humerus * d_SW)))
    alpha_E = _AW - delta
    passed = (alpha_E >= ALPHA_E_LIMITS[0]) & (alpha_E <= ALPHA_E_LIMITS[1]) & (x_W > x_S)
    # iv) wrist point → continuous handlebar settings
    bh = (y_W - BAR_REF[1]) / BH_DY
    bfa = (x_W - (BAR_REF[0] + BH_DX * bh)) / BFA_DX
    return dict(beta=_B, alpha_W=_AW, theta_E=_TE, x_W=x_W, y_W=y_W,
                alpha_E=alpha_E, passed=passed, bar_h=bh, bar_fa=bfa)


def handlebar_features(saddle_h, saddle_fa, torso, humerus, radius):
    """Summarise the ACCEPTED set into fixed-length features for the regression:
    (min, mean, max) of the candidate height and fore-aft settings."""
    c = handlebar_candidates(*hip_from_saddle(saddle_h, saddle_fa), torso, humerus, radius)
    h, f = c["bar_h"][c["passed"]], c["bar_fa"][c["passed"]]
    if h.size == 0:
        raise ValueError("No posture passed the alpha_E check for this rider.")
    return np.array([h.min(), h.mean(), h.max()]), np.array([f.min(), f.mean(), f.max()])


# Which summaries enter the regression, and whether a constant term is used.
# Chosen by leave-one-out comparison in train_handlebar.py.
HB_FEATURES = [0, 2]          # 0 = min, 1 = mean, 2 = max of the accepted set
HB_INTERCEPT = True


def hb_design(feat_rows, cols=None, intercept=None):
    cols = HB_FEATURES if cols is None else cols
    intercept = HB_INTERCEPT if intercept is None else intercept
    A = np.atleast_2d(feat_rows)[:, cols]
    return np.c_[np.ones(len(A)), A] if intercept else A


def round_bar_height(v):
    return np.clip(np.round(np.asarray(v, dtype=float) / BH_STEP) * BH_STEP, *BH_RANGE) + 0.0


def round_bar_foreaft(v):
    return np.clip(np.round(np.asarray(v, dtype=float)), *BFA_RANGE) + 0.0
