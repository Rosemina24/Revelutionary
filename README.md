# Revelutionary | Revel Bike Fitting System

**The Revolutionaries · Duke University BME 490 · Revel Cycle Studio**

This project combines an approximately 6-foot anthropometric measuring instrument and a bike fitting prediction calculator. Users record standing hip, wrist, elbow, and shoulder heights in **cm**. The model estimates four cycling adjustments: saddle height, saddle fore-aft, handlebar height, and handlebar fore-aft/reach. An instructor must verify rider comfort and adjust the fit as needed.

## Directory guide

| Location | What it contains |
| --- | --- |
| `01_Measuring_Device/STL_Files/` | Final exported geometry for 3D-printing the base and slider. |
| `01_Measuring_Device/SVG_Files/` | Full ruler, two segmented engraved rulers, and Revel logo. |
| `02_Bike_Fit_Model/Mathematical_Model/` | Python biomechanical model, 24-rider predictor, 22-rider comparison predictor, and training/validation scripts. Scripts share one folder to preserve local imports. |
| `03_Website/` | Self-contained browser calculator. Contains HTML, CSS, and JavaScript in one file. |
| `04_Documentation/IFU/` | Illustrated 5.5.4 Instructions for Use, **review draft**. |
| `04_Documentation/Manufacturing/` | Illustrated 5.5.3 manufacturing and assembly documentation. |

The repository intentionally does **not** contain the DFMEA, editable CAD source models, standalone reference photo folder, or fit-card design source files. The IFU embeds relevant assembly photographs.

## Quick-start: website

1. Open `03_Website/revel-bike-fit-calculator.html` in a modern web browser.
2. Enter the four heights in centimeters, then select **Calculate settings**.
3. Review the four settings with a trained cycling instructor. The browser file is self-contained except for optional internet-hosted fonts.

**Model-version note:** The uploaded HTML embeds the **22-rider comparison coefficients**, excluding Rider_017 and Rider_004 from the training set. The standalone `revel_bike_fit.py` uses coefficients from all **24** riders. Choose and verify the released model before operational handoff; do not assume that the two are interchangeable. The HTML **does not save rider settings**; the Python CLI provides optional local spreadsheet record saving. Do not commit rider record spreadsheets.

## Quick-start: Python

Use Python 3 with dependencies from `requirements.txt`:

```bash
python -m pip install -r requirements.txt
cd 02_Bike_Fit_Model/Mathematical_Model
python revel_bike_fit.py 97 83 108 145
```

Command-line inputs are **hip wrist elbow shoulder**, all in cm. `bike_fit_model.py`, `train_saddle.py`, `train_handlebar.py`, and `train_excluding_riders.py` support model development. Training scripts create output files, so run them on an authorized working copy and review generated artifacts before committing. Some training simulations take substantial computation time.

## Documentation and release status

- `04_Documentation/IFU/Revel_Bike_Fitting_IFU_Review_Draft.docx` is explicitly a **review draft**, not an approved final operational manual. It identifies unresolved confirmations, notably suction-surface verification, slider color assignments, and fit-record handling. Do not release for routine studio use until addressed.
- `04_Documentation/Manufacturing/BME490_5_5_3_Manufacturing_and_Assembly_Documentation.docx` records original ruler fabrication and acrylic-to-extrusion bonding, distinguishing original evidence from recommended future checks.
- The IFU is the source for operational assembly and disassembly. No separate loose photos are required for this repository.

## Privacy and handoff

Training data in the supplied Python biomechanical model was changed from named riders to pseudonymous `Rider_001`...`Rider_024` without changing measurement values. This is **not guaranteed anonymization**. Keep this repository private and obtain appropriate permissions before any broader release. See `PRIVACY_AND_HANDOFF.md` for details.

Repository: https://github.com/Rosemina24/Revelutionary
