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

After uploading an image, open **Graph settings** in the left sidebar to set
axis labels, plot type, sampling, and rounding. Use the top
**Axis calibration + graph bounds + color picker** tab to mark the plot area,
select the data color, calibrate the axes, and review and confirm the dataset;
the axis calibration controls and OCR action appear below color sampling and
above dataset review. Use **Dataset + augmented graph** to inspect and edit
extracted points. Its interactive graph appears above the dataset tables. Draw
a rectangle around the plot area, then choose **Automatic OCR** to detect
numeric tick labels or **Manual input** to enter the axis minimum and maximum
values. Manual Y minimum/maximum correspond to
the bottom/top plot edges. OCR runs locally. Check the detected tick table and
correct any misread values; override the automatically inferred axis scale if
needed. Precision settings apply equally to automatic OCR and manual axis
calibration.
For line plots, choose 2–1000 output points sampled evenly across the calibrated
X range; Y values are interpolated between detected line pixels. The line
point editor lets you add or delete individual rows to adjust the point count.
Added or edited points must be within 1% of the plot height from the detected
line and inside its X range.
Canvases display the full chart scaled to fit, while extraction uses the original
image resolution. Use **Pick data color from chart** to choose the series
color. **Automatic** precision truncates X and Y to three significant figures;
choose **Manual significant figures** to set each axis independently.
Truncation does not round up, and values with fewer than the selected number of
significant figures remain unchanged (for example, `0.000000001` has one
significant figure). Added or edited line points are truncated before display
and saving. Duplicate coordinate pairs after truncation are removed. An
interactive graph displays the extracted data points; hover over any point to
see its X and Y values.
Review the extracted table and color on the graph-bounds tab before adding it.
Saved datasets appear in tabs, where you can view or download each one as a
CSV. Select **Clear saved datasets** to remove the session's results.
