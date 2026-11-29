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
the plot type, axis labels, sampling, and rounding. Plot type starts unselected;
choose one before reviewing a dataset. Use the top
**Axis calibration + graph bounds + color picker** tab to mark the plot area,
select the data color, calibrate the axes, and review and confirm the dataset;
the axis calibration controls and OCR action appear below color sampling and
above dataset review. The review section contains an editable dataset name and
an expandable dataset table. If extraction is not ready, it lists the missing
setup steps or data-selection issues to resolve. Use **Dataset + augmented
graph** to inspect and edit extracted points; its augmented graph overlays the
current and saved datasets, each using its selected chart color. Draw a
rectangle around the plot area, then choose **Automatic OCR** to detect numeric
tick labels, or **Manual input** to enter the axis minimum and maximum values.
Manual Y minimum/maximum correspond to the bottom/top plot edges. OCR runs
locally. Check the detected tick table and
correct any misread values; override the automatically inferred axis scale if
needed. Precision settings apply equally to automatic OCR and manual axis
calibration.
For Line plots, choose the line color with the color picker, then click the line
in the selection canvas. The app follows matching pixels across gaps up to 10
pixels and samples 2–100 output points evenly across the calibrated X range.
Canvases display the full chart scaled to fit, while extraction uses the original
image resolution. The app automatically corrects detected image tilts up to 10°
and preserves the full image without cropping its corners. After uploading an
image, the point-selection canvas appears in the **Axis calibration +
graph bounds + color picker** tab by default. For Scatter plots, click the
center of every point to include it, then choose Scatter in Graph settings to
use those selections. Keep the graph-bounds rectangle for calibration; clicks
outside it are ignored.
Scroll over the selection canvas to zoom in or out around the pointer; selected
points remain visible as you zoom. **Clear selected points** or **Clear
selected line** resets the selection. The selected dataset color styles
Scatter points without affecting which points are selected. For Line and Bar
plots, **Pick data color from chart** selects the series color for extraction
and display. **Automatic** precision truncates X and Y to three significant
figures;
choose **Manual significant figures** to set each axis independently.
Truncation does not round up, and values with fewer than the selected number of
significant figures remain unchanged (for example, `0.000000001` has one
significant figure). Duplicate coordinate pairs after truncation are removed.
Hover over a graph point to see its dataset name and X/Y values.
Review the extracted table and color on the graph-bounds tab before adding it.
With an image loaded, confirmed datasets appear in the third, **Saved datasets**
tab. It lists only confirmed datasets; there you can rename a dataset, add or
delete its points, delete the dataset, or download it individually. **Download
everything as CSV** exports all saved datasets in side-by-side X/Y column
pairs, with dataset names and axis labels in two header rows; shorter datasets
have blank trailing cells. The augmented graph overlays saved datasets with
the current extraction. Datasets are kept in ascending X-axis order, including
after points are added or edited. When no image is loaded, saved datasets
remain available on the page. Select
**Clear saved datasets** to remove all session results.
