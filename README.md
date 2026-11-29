# my-digitizer
Plot-Digitizer

## Setup

Create a virtual environment and install the dependencies:

```powershell
py -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
```

Install the local [Tesseract OCR engine](https://github.com/tesseract-ocr/tessdoc/blob/main/Installation.md)
as well. The app uses `tesseract` from `PATH` or checks the standard Windows
installer path. For a nonstandard install, set `TESSERACT_CMD` to its full path
before running the app, for example:

```powershell
$env:TESSERACT_CMD = "C:\Program Files\Tesseract-OCR\tesseract.exe"
```

Run the app from the same PowerShell window:

```powershell
.\.venv\Scripts\python -m streamlit run app.py
```

Draw a rectangle around the plot area, then choose **Automatic OCR** to detect
numeric tick labels or **Manual input** to enter the axis minimum and maximum
values. Manual Y minimum/maximum correspond to the bottom/top plot edges. OCR
runs locally. Check the detected tick table and correct any misread values;
override the automatically inferred axis scale if needed. Manual calibration
keeps full calculated precision because it has no OCR tick labels for rounding.
For line plots, choose 2–1000 output points sampled evenly across the calibrated
X range; Y values are interpolated between detected line pixels.
Canvases display the full chart scaled to fit, while extraction uses the original
image resolution. Use **Pick data color from chart** to choose the series
color. Extracted coordinates are rounded to one fewer decimal place than the
most precise OCR tick labels on each axis (at least whole-number precision);
choose **Manual decimal places** to set X/Y rounding precision yourself.
Duplicate coordinate pairs after rounding are removed.
Review the extracted table and color in the confirmation dialog before adding
it. Saved datasets appear in tabs, where you can view or download each one as a
CSV. Select **Clear saved datasets** to remove the session's results.
