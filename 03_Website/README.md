# Revel bike fit HTML website

`revel-bike-fit-calculator.html` is a self-contained HTML/CSS/JavaScript calculator. Open it in a browser to enter hip, wrist, elbow and shoulder heights in **centimeters**, then press **Calculate settings**. It displays the four bike settings and a rider/bike illustration. Google-hosted fonts are optional network assets.

**Model-version difference:** This HTML contains the **22-rider coefficients (two excluded)**, matching `02_Bike_Fit_Model/Mathematical_Model/revel_bike_fit_without_two_riders.py`, and **not** the default 24-rider `revel_bike_fit.py`. The team must select and verify the intended handoff version.

**Marker-color review:** The updated HTML uses purple (hip), white (wrist), gray (elbow), and white (shoulder). The wrist and shoulder have the same white indicator; verify the final device's color-to-landmark mapping and update the website and IFU together if needed.

**Record storage:** The HTML in this folder does **not** contain the Python command-line predictor's email-based save-to-Excel workflow or a backend. The browser page alone does not save fit records. Do not claim this implements record capture/retrieval without further integration.
