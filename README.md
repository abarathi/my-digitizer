# my-digitizer
Plot-Digitizer

## Setup

Create a virtual environment and install the dependencies:

```powershell
py -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
```

Run the app from the same PowerShell window:

```powershell
.\.venv\Scripts\python -m streamlit run app.py
```

After uploading an image, open **Graph settings** in the left sidebar to set
the plot type, axis labels, and data-point precision. Plot type starts unselected;
choose one before reviewing a dataset. Use the top **Axis points + graph bounds
+ selection** tab to mark the plot area and axis points, select a display color,
make line or scatter selections, and review and confirm the dataset. The review
section contains an editable dataset name and an expandable dataset table. If
extraction is not ready, it lists the missing setup steps or data-selection
issues to resolve. Use **Augmented graph** to inspect and edit extracted
points; it overlays the current and saved datasets, each using its selected
chart color.

Draw a rectangle around the plot area, then click the origin, the X-axis end,
and the Y-axis end in that order. Enter the X and Y values at the origin, the X
value at the X-axis end, and the Y value at the Y-axis end. Choose linear or
logarithmic scale separately for each axis. Axis calibration points within 5%
of both graph-bounds dimensions near a corner snap to that corner; points more
than 5% outside remain invalid. The color picker only changes how the dataset
appears on the augmented graph; it does not affect extraction. Data previews
and the augmented graph use the calibrated axis-value ranges.

For Line plots, click each node in the selection canvas. Every selected node
becomes exactly one output row; there is no automatic tracing or interpolation.
Selected Line and Scatter points within 2.5% of a graph-bounds edge snap to the
nearest edge.
To remove one node without clearing the rest, choose it under **Line node to
delete** and click **Delete selected line node**.
The inline line preview shows the calibrated dataset, and hovering over its
nodes reveals their X and Y values. Line nodes must be between the origin and
X-axis-end calibration marks; the app warns about nodes outside that span
because their X values would be extrapolated. Canvases display the full chart
scaled to fit, while extraction uses the original image resolution. The app
automatically corrects detected image tilts up to 10° and preserves the full
image without cropping its corners. For Scatter plots, click the center of
every point to include it, then choose Scatter in Graph settings to use those
selections. Keep the graph-bounds rectangle around the plot; clicks outside it
are ignored.

Scroll over the selection canvas to zoom around the pointer, and use the
vertical slider beside it to pan up or down. Selected points remain visible as
you zoom and pan. **Clear selected points** or **Clear selected line nodes**
resets the selection. **Automatic** precision truncates X and Y to four
significant figures; choose **Manual significant figures** to set each axis
independently. Truncation does not round up, and values with fewer than the
selected number of significant figures remain unchanged (for example,
`0.000000001` has one significant figure). Duplicate coordinate pairs after
truncation are removed for Scatter datasets; Line datasets retain every
selected node even if truncation gives multiple nodes the same coordinates.
Hover over a graph point to see its dataset name and X/Y values. Review the
extracted table and display color in the axis setup tab before adding it.

With an image loaded, confirmed datasets appear in the third, **Saved datasets**
tab. It lists only confirmed datasets; there you can rename a dataset, add or
delete its points, delete the dataset, or download it individually. **Download
everything as CSV** exports all saved datasets in side-by-side X/Y column
pairs, with dataset names and axis labels in two header rows and a blank column
between dataset pairs; shorter datasets have blank trailing cells. The
augmented graph overlays saved datasets with the current extraction. Datasets
are kept in ascending X-axis order, including after points are added or edited.
When no image is loaded, saved datasets remain available on the page. Select
**Clear saved datasets** to remove all session results.
