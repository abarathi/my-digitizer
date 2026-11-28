# my-digitizer
Plot-Digitizer

## Setup

Create a virtual environment and install the dependencies:

```powershell
py -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
```

Install the local [Tesseract OCR engine](https://github.com/tesseract-ocr/tessdoc/blob/main/Installation.md)
as well. Make sure `tesseract.exe` is on `PATH`, or set `TESSERACT_CMD` to its
full path before running the app. For the standard Windows installer path, use
this in the same PowerShell window:

```powershell
$env:TESSERACT_CMD = "C:\Program Files\Tesseract-OCR\tesseract.exe"
```

Run the app with that same environment:

```powershell
.\.venv\Scripts\python -m streamlit run app.py
```

Draw a rectangle around the plot area, then select **Read chart axes with OCR**
to detect numeric tick labels. OCR runs locally. Check the detected tick table
and correct any misread values; override the automatically inferred axis scale
if needed. Canvases display the full chart scaled to fit, while extraction uses
the original image resolution. Use **Pick data color from chart** to choose the series
color.
Review the extracted table and color in the confirmation dialog before adding
it. Saved datasets appear in tabs, where you can view or download each one as a
CSV. Select **Clear saved datasets** to remove the session's results.
