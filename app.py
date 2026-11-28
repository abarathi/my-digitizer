import html
import os
import re

import cv2
import numpy as np
import pandas as pd
import pytesseract
import streamlit as st
from PIL import Image
from streamlit_drawable_canvas import st_canvas


def upload_file():
    return st.file_uploader(
        "Upload an image",
        type=["gif", "tif", "tiff", "jpg", "jpeg", "png", "webp"],
    )


def parse_axis_unit(label):
    units = [value.strip() for value in re.findall(r"\(([^()]*)\)", label)]
    return ", ".join(value for value in units if value)


if os.environ.get("TESSERACT_CMD"):
    pytesseract.pytesseract.tesseract_cmd = os.environ["TESSERACT_CMD"]


def parse_numeric_tick(text):
    normalized = text.strip().replace("\u2212", "-").replace(",", "")
    if not re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", normalized):
        return None
    try:
        return float(normalized)
    except ValueError:
        return None


def deduplicate_ticks(ticks):
    unique_ticks = []
    for tick in sorted(ticks, key=lambda item: item[0]):
        if unique_ticks and tick[0] - unique_ticks[-1][0] <= 4:
            if tick[2] > unique_ticks[-1][2]:
                unique_ticks[-1] = tick
        else:
            unique_ticks.append(tick)
    return [(position, value) for position, value, _ in unique_ticks]


def read_chart_axis_ticks(image, bounds):
    x0, y0, x1, y1 = bounds
    recognized = pytesseract.image_to_data(
        image,
        output_type=pytesseract.Output.DICT,
        config=(
            "--psm 11 "
            "-c tessedit_char_whitelist=0123456789.,+-eE"
        ),
    )

    x_below, x_above = [], []
    y_left, y_right = [], []
    for index, text in enumerate(recognized["text"]):
        value = parse_numeric_tick(text)
        if value is None:
            continue
        try:
            confidence = float(recognized["conf"][index])
        except ValueError:
            continue
        if confidence < 20:
            continue

        left = int(recognized["left"][index])
        top = int(recognized["top"][index])
        width = int(recognized["width"][index])
        height = int(recognized["height"][index])
        center_x = left + width / 2
        center_y = top + height / 2
        tick = (center_x, value, confidence)

        if x0 <= center_x <= x1:
            if center_y > y1:
                x_below.append(tick)
            elif center_y < y0:
                x_above.append(tick)
        if y0 <= center_y <= y1:
            if center_x < x0:
                y_left.append((center_y, value, confidence))
            elif center_x > x1:
                y_right.append((center_y, value, confidence))

    x_ticks = deduplicate_ticks(
        x_below if len(x_below) >= len(x_above) else x_above
    )
    y_ticks = deduplicate_ticks(
        y_left if len(y_left) >= len(y_right) else y_right
    )
    return x_ticks, y_ticks


def infer_axis_scale(ticks):
    if len(ticks) < 3 or any(value <= 0 for _, value in ticks):
        return "Linear"

    pixels = np.array([position for position, _ in ticks], dtype=float)
    values = np.array([value for _, value in ticks], dtype=float)
    log_values = np.log(values)

    linear_fit = np.polyfit(pixels, values, 1)
    log_fit = np.polyfit(pixels, log_values, 1)
    linear_error = np.sqrt(np.mean((np.polyval(linear_fit, pixels) - values) ** 2))
    log_error = np.sqrt(
        np.mean((np.polyval(log_fit, pixels) - log_values) ** 2)
    )
    linear_range = max(float(np.ptp(values)), 1e-12)
    log_range = max(float(np.ptp(log_values)), 1e-12)
    if log_error / log_range < 0.04 and linear_error / linear_range > 0.08:
        return "Logarithmic"
    return "Linear"


def fit_axis_calibration(ticks, scale):
    if len(ticks) < 2:
        return None

    pixels = np.array([position for position, _ in ticks], dtype=float)
    values = np.array([value for _, value in ticks], dtype=float)
    differences = np.diff(values)
    if np.ptp(pixels) == 0:
        return None
    if not (np.all(differences > 0) or np.all(differences < 0)):
        return None
    if scale == "Logarithmic":
        if np.any(values <= 0):
            return None
        values = np.log(values)

    slope, intercept = np.polyfit(pixels, values, 1)
    if not np.isfinite(slope) or not np.isfinite(intercept) or slope == 0:
        return None
    return float(slope), float(intercept), scale


def axis_value(pixel, calibration):
    slope, intercept, scale = calibration
    value = slope * pixel + intercept
    return float(np.exp(value)) if scale == "Logarithmic" else float(value)


def get_plot_bounds(canvas_result, image_width, image_height):
    canvas_data = getattr(canvas_result, "json_data", None)
    if not canvas_data:
        return None

    rectangles = [
        item for item in canvas_data.get("objects", [])
        if str(item.get("type", "")).casefold() == "rect"
    ]
    if not rectangles:
        return None

    rect = rectangles[-1]
    left = float(rect.get("left", 0))
    top = float(rect.get("top", 0))
    right = left + float(rect.get("width", 0)) * float(rect.get("scaleX", 1))
    bottom = top + float(rect.get("height", 0)) * float(rect.get("scaleY", 1))

    x0 = max(0, min(image_width - 1, int(np.floor(min(left, right)))))
    y0 = max(0, min(image_height - 1, int(np.floor(min(top, bottom)))))
    x1 = max(0, min(image_width - 1, int(np.ceil(max(left, right)))))
    y1 = max(0, min(image_height - 1, int(np.ceil(max(top, bottom)))))

    if x1 <= x0 or y1 <= y0:
        return None
    return x0, y0, x1, y1


def get_canvas_points(canvas_result, image_width, image_height):
    canvas_data = getattr(canvas_result, "json_data", None)
    if not canvas_data:
        return []

    point_objects = [
        item for item in canvas_data.get("objects", [])
        if item.get("type") in {"circle", "Circle", "point"}
    ]

    origins = {"left": 0.0, "center": 0.5, "right": 1.0}
    points = []
    for point in point_objects:
        width = float(point.get("width", 0)) * float(point.get("scaleX", 1))
        height = float(point.get("height", 0)) * float(point.get("scaleY", 1))
        x = float(point.get("left", 0)) + (
            0.5 - origins.get(point.get("originX", "left"), 0.0)
        ) * width
        y = float(point.get("top", 0)) + (
            0.5 - origins.get(point.get("originY", "top"), 0.0)
        ) * height
        pixel_x = max(0, min(image_width - 1, int(round(x))))
        pixel_y = max(0, min(image_height - 1, int(round(y))))
        points.append((pixel_x, pixel_y))
    return points


def get_color_pick_point(canvas_result, image_width, image_height):
    points = get_canvas_points(canvas_result, image_width, image_height)
    return points[-1] if points else None


def display_point_to_image(
    point,
    display_width,
    display_height,
    image_width,
    image_height,
):
    scale_x = image_width / display_width
    scale_y = image_height / display_height
    image_x = (point[0] + 0.5) * scale_x - 0.5
    image_y = (point[1] + 0.5) * scale_y - 0.5
    return (
        max(0.0, min(image_width - 1.0, image_x)),
        max(0.0, min(image_height - 1.0, image_y)),
    )


def display_bounds_to_image(
    bounds,
    display_width,
    display_height,
    image_width,
    image_height,
):
    x0, y0, x1, y1 = bounds
    scale_x = image_width / display_width
    scale_y = image_height / display_height
    return (
        max(0, int(np.floor(x0 * scale_x))),
        max(0, int(np.floor(y0 * scale_y))),
        min(image_width - 1, int(np.ceil((x1 + 1) * scale_x)) - 1),
        min(image_height - 1, int(np.ceil((y1 + 1) * scale_y)) - 1),
    )


def extract_dataset(
    image,
    bounds,
    plot_type,
    selected_color,
    tolerance,
    x_axis_label,
    y_axis_label,
    min_component_area,
    x_calibration,
    y_calibration,
    pixel_area_scale,
    component_merge_radius,
    bar_baseline=None,
):
    x0, y0, x1, y1 = bounds
    region = np.asarray(
        image.crop((x0, y0, x1 + 1, y1 + 1)).convert("RGB")
    )

    color = np.array(
        [int(selected_color[i:i + 2], 16) for i in (1, 3, 5)],
        dtype=np.int16,
    )
    difference = region.astype(np.int16) - color
    mask = np.sqrt(np.sum(difference * difference, axis=2)) <= tolerance

    _, region_width = mask.shape

    def x_value(pixel_x):
        return axis_value(x0 + pixel_x, x_calibration)

    def y_value(pixel_y):
        return axis_value(y0 + pixel_y, y_calibration)

    points = []

    if plot_type == "Line":
        for local_x in range(region_width):
            matching_y = np.flatnonzero(mask[:, local_x])
            if matching_y.size:
                center_y = float(np.median(matching_y))
                points.append((x_value(local_x), y_value(center_y)))
    elif plot_type == "Scatter":
        kernel_size = component_merge_radius * 2 + 1
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (kernel_size, kernel_size),
        )
        merged_mask = cv2.morphologyEx(
            mask.astype(np.uint8),
            cv2.MORPH_CLOSE,
            kernel,
        )
        count, labels, _, _ = cv2.connectedComponentsWithStats(
            merged_mask,
            connectivity=8,
        )

        pixel_y, pixel_x = np.nonzero(mask)
        component_labels = labels[pixel_y, pixel_x]
        areas = np.bincount(component_labels, minlength=count)
        x_totals = np.bincount(
            component_labels,
            weights=pixel_x,
            minlength=count,
        )
        y_totals = np.bincount(
            component_labels,
            weights=pixel_y,
            minlength=count,
        )
        minimum_area = int(np.ceil(min_component_area * pixel_area_scale))

        for component in range(1, count):
            area = int(areas[component])
            if area < minimum_area:
                continue

            local_x = x_totals[component] / area
            local_y = y_totals[component] / area
            points.append((x_value(local_x), y_value(local_y)))
    else:
        count, _, stats, _ = cv2.connectedComponentsWithStats(
            mask.astype(np.uint8),
            connectivity=8,
        )

        minimum_area = int(np.ceil(min_component_area * pixel_area_scale))
        for component in range(1, count):
            area = int(stats[component, cv2.CC_STAT_AREA])
            if area < minimum_area:
                continue

            left = int(stats[component, cv2.CC_STAT_LEFT])
            top = int(stats[component, cv2.CC_STAT_TOP])
            width = int(stats[component, cv2.CC_STAT_WIDTH])
            bar_x = left + (width - 1) / 2
            bar_top = y_value(top)
            points.append((x_value(bar_x), bar_top - bar_baseline))

    x_column = x_axis_label.strip() or "X"
    y_column = y_axis_label.strip() or "Y"
    if x_column == y_column:
        y_column = f"Y: {y_column}"

    dataset = pd.DataFrame(points, columns=[x_column, y_column])
    if not dataset.empty:
        dataset.sort_values(x_column, inplace=True, ignore_index=True)
    return dataset


def display_plot_canvas(image, x_axis_label, y_axis_label):
    y_column, graph_column = st.columns([1, 15], vertical_alignment="center")

    with y_column:
        st.markdown(
            f"<div style='white-space: nowrap; transform: rotate(-90deg); "
            f"text-align: center;'>{html.escape(y_axis_label)}</div>",
            unsafe_allow_html=True,
        )

    with graph_column:
        canvas = st_canvas(
            fill_color="rgba(0, 200, 80, 0.15)",
            stroke_color="#00c853",
            stroke_width=2,
            background_image=image,
            update_streamlit=True,
            height=image.height,
            width=image.width,
            drawing_mode="rect",
            key="plot_bounds",
        )
        st.markdown(
            f"<div style='text-align: center;'>{html.escape(x_axis_label)}</div>",
            unsafe_allow_html=True,
        )

    return canvas


def display_point_canvas(image, key):
    return st_canvas(
        fill_color="rgba(0, 200, 80, 0.25)",
        stroke_color="#00c853",
        stroke_width=2,
        background_image=image,
        update_streamlit=True,
        height=image.height,
        width=image.width,
        drawing_mode="point",
        point_display_radius=6,
        key=key,
    )


def display_datasets(datasets):
    tabs = st.tabs([item["name"] for item in datasets])
    for index, (tab, item) in enumerate(zip(tabs, datasets)):
        with tab:
            st.dataframe(item["data"], use_container_width=True)

            safe_name = re.sub(r"[^A-Za-z0-9_-]+", "_", item["name"]).strip("_")
            safe_name = safe_name or "dataset"
            st.download_button(
                "Download dataset as CSV",
                data=item["data"].to_csv(index=False).encode("utf-8"),
                file_name=f"{safe_name}.csv",
                mime="text/csv",
                key=f"download_dataset_{index}",
            )


def add_saved_dataset(name, dataset):
    saved_names = {item["name"] for item in st.session_state.saved_datasets}
    saved_name = name
    suffix = 2
    while saved_name in saved_names:
        saved_name = f"{name} ({suffix})"
        suffix += 1

    st.session_state.saved_datasets.append(
        {"name": saved_name, "data": dataset.copy()}
    )


@st.dialog("Confirm dataset")
def confirm_dataset_dialog():
    pending = st.session_state.get("pending_dataset")
    if pending is None:
        st.info("No dataset is awaiting confirmation.")
        return

    st.write(f"**Dataset:** {pending['name']}")
    st.write(f"**Color used:** {pending['color']}")
    st.dataframe(pending["data"], use_container_width=True)

    confirm_column, cancel_column = st.columns(2)
    with confirm_column:
        if st.button("Confirm and add"):
            add_saved_dataset(pending["name"], pending["data"])
            st.session_state.pending_dataset = None
            st.rerun()
    with cancel_column:
        if st.button("Cancel"):
            st.session_state.pending_dataset = None
            st.rerun()


st.session_state.setdefault("saved_datasets", [])
st.session_state.setdefault("selected_data_color", "#ff0000")
st.session_state.setdefault("pending_dataset", None)
st.session_state.setdefault("axis_ocr_result", None)
st.session_state.setdefault("axis_ocr_signature", None)

uploaded_file = upload_file()

if uploaded_file is not None:
    source_image = Image.open(uploaded_file).convert("RGB")
    image = source_image.copy()
    image.thumbnail((800, 600))
    pixel_scale_x = source_image.width / image.width
    pixel_scale_y = source_image.height / image.height
    pixel_area_scale = pixel_scale_x * pixel_scale_y
    component_merge_radius = max(
        1,
        int(np.ceil(max(pixel_scale_x, pixel_scale_y) / 2)),
    )

    st.success(f"Uploaded: {uploaded_file.name}")
    st.subheader("Axis labels")

    x_axis_label = st.text_input("X-axis label", value="X-axis")
    y_axis_label = st.text_input("Y-axis label", value="Y-axis")
    x_unit = parse_axis_unit(x_axis_label)
    y_unit = parse_axis_unit(y_axis_label)
    st.caption(
        f"Units from parentheses — X: {x_unit or 'not specified'}; "
        f"Y: {y_unit or 'not specified'}"
    )

    dataset_name = st.text_input(
        "Dataset name",
        value=uploaded_file.name.rsplit(".", 1)[0],
    )
    image_id = (uploaded_file.name, uploaded_file.size)
    if st.session_state.get("plot_bounds_image_id") != image_id:
        st.session_state.plot_bounds_image_id = image_id
        st.session_state.selected_plot_bounds = None
        st.session_state.axis_ocr_result = None
        st.session_state.axis_ocr_signature = None

    plot_type = st.selectbox("Plot type", ["Line", "Scatter", "Bar"])
    tolerance = st.slider("Color matching tolerance", 0, 100, 20)
    min_component_area = st.slider(
        "Minimum point/bar area (display pixels)",
        min_value=1,
        max_value=100,
        value=3,
    )

    st.subheader("Axis calibration")
    st.caption("After marking the plot area, read its numeric tick labels with local OCR.")
    x_range, y_range = st.columns(2)
    with x_range:
        x_scale_choice = st.selectbox(
            "X scale",
            ["Auto-detect", "Linear", "Logarithmic"],
            key="x_scale_choice",
        )
    with y_range:
        y_scale_choice = st.selectbox(
            "Y scale",
            ["Auto-detect", "Linear", "Logarithmic"],
            key="y_scale_choice",
        )

    bar_baseline = None
    if plot_type == "Bar":
        bar_baseline = st.number_input("Custom bar baseline (Y value)", value=0.0)
        st.caption("Bar values are calculated as the top value minus this baseline.")

    st.subheader("Mark the graph bounds")
    st.caption("Draw a rectangle around the plot area, excluding the surrounding labels and margins.")
    canvas = display_plot_canvas(image, x_axis_label, y_axis_label)
    display_bounds = get_plot_bounds(canvas, image.width, image.height)
    detected_bounds = (
        display_bounds_to_image(
            display_bounds,
            image.width,
            image.height,
            source_image.width,
            source_image.height,
        )
        if display_bounds is not None
        else None
    )
    canvas_data = getattr(canvas, "json_data", None)
    if detected_bounds is not None:
        st.session_state.selected_plot_bounds = detected_bounds
    elif canvas_data is not None:
        st.session_state.selected_plot_bounds = None
    bounds = st.session_state.get("selected_plot_bounds")

    axis_signature = (image_id, bounds)
    if st.session_state.axis_ocr_signature != axis_signature:
        st.session_state.axis_ocr_signature = axis_signature
        st.session_state.axis_ocr_result = None

    ocr_error = None
    if bounds is not None and st.button("Read chart axes with OCR"):
        try:
            x_ticks, y_ticks = read_chart_axis_ticks(source_image, bounds)
        except pytesseract.TesseractNotFoundError:
            ocr_error = (
                "Tesseract OCR is not installed or not on PATH. Install it "
                "locally, or set the TESSERACT_CMD environment variable."
            )
        except pytesseract.TesseractError as error:
            ocr_error = f"Tesseract could not read this chart: {error}"
        else:
            if len(x_ticks) < 2 or len(y_ticks) < 2:
                ocr_error = (
                    "OCR must detect at least two numeric tick labels on "
                    "each axis. Check that the rectangle excludes the axis "
                    "labels and try again."
                )
                st.session_state.axis_ocr_result = None
            else:
                st.session_state.axis_ocr_result = {
                    "x_ticks": x_ticks,
                    "y_ticks": y_ticks,
                }

    if ocr_error:
        st.error(ocr_error)

    axis_ocr_result = st.session_state.axis_ocr_result
    x_calibration = None
    y_calibration = None
    x_scale = None
    y_scale = None
    if axis_ocr_result is not None:
        recognized_ticks = [
            {"Axis": axis, "Pixel": round(pixel, 1), "Value": value}
            for axis, ticks in (
                ("X", axis_ocr_result["x_ticks"]),
                ("Y", axis_ocr_result["y_ticks"]),
            )
            for pixel, value in ticks
        ]
        tick_table = st.data_editor(
            pd.DataFrame(recognized_ticks),
            disabled=["Axis", "Pixel"],
            num_rows="dynamic",
            use_container_width=True,
            hide_index=True,
            key=f"axis_tick_editor_{abs(hash(axis_signature))}",
        )
        x_ticks = [
            (float(row["Pixel"]), float(row["Value"]))
            for _, row in tick_table.iterrows()
            if row["Axis"] == "X"
            and pd.notna(row["Pixel"])
            and pd.notna(row["Value"])
        ]
        y_ticks = [
            (float(row["Pixel"]), float(row["Value"]))
            for _, row in tick_table.iterrows()
            if row["Axis"] == "Y"
            and pd.notna(row["Pixel"])
            and pd.notna(row["Value"])
        ]
        detected_x_scale = infer_axis_scale(x_ticks)
        detected_y_scale = infer_axis_scale(y_ticks)
        x_scale = (
            detected_x_scale
            if x_scale_choice == "Auto-detect"
            else x_scale_choice
        )
        y_scale = (
            detected_y_scale
            if y_scale_choice == "Auto-detect"
            else y_scale_choice
        )
        x_calibration = fit_axis_calibration(x_ticks, x_scale)
        y_calibration = fit_axis_calibration(y_ticks, y_scale)

        st.caption(
            f"Detected scales — X: {detected_x_scale}; Y: {detected_y_scale}. "
            "Edit any misread tick values before extraction."
        )

    with st.expander("Pick data color from chart"):
        st.caption("Click the chart's data color, then choose Use sampled color.")
        color_canvas = display_point_canvas(image, "chart_color_picker")
        color_point = get_color_pick_point(
            color_canvas,
            image.width,
            image.height,
        )
        if color_point is not None:
            source_color_point = display_point_to_image(
                color_point,
                image.width,
                image.height,
                source_image.width,
                source_image.height,
            )
            source_color_pixel = (
                int(round(source_color_point[0])),
                int(round(source_color_point[1])),
            )
            red, green, blue = source_image.getpixel(source_color_pixel)
            sampled_color = f"#{red:02x}{green:02x}{blue:02x}"
            st.caption(f"Sampled color: {sampled_color}")
            if st.button("Use sampled color"):
                st.session_state.selected_data_color = sampled_color
    selected_color = st.color_picker(
        "Data color used for extraction",
        key="selected_data_color",
    )

    if bounds is None:
        st.info("Draw a rectangle around the graph’s plot area to extract data.")
    elif axis_ocr_result is None:
        if not ocr_error:
            st.info("Select Read chart axes with OCR to calibrate the axes.")
    elif x_calibration is None or y_calibration is None:
        st.error(
            "The recognized tick values are inconsistent or cannot be used "
            "for calibration. Check the detected values and scale."
        )
    elif (
        plot_type == "Bar"
        and y_scale == "Logarithmic"
        and bar_baseline <= 0
    ):
        st.error("The bar baseline must be positive for a logarithmic Y axis.")
    elif not dataset_name.strip():
        st.error("Enter a name for the dataset.")
    else:
        dataset = extract_dataset(
            image=source_image,
            bounds=bounds,
            plot_type=plot_type,
            selected_color=selected_color,
            tolerance=tolerance,
            x_axis_label=x_axis_label,
            y_axis_label=y_axis_label,
            min_component_area=min_component_area,
            x_calibration=x_calibration,
            y_calibration=y_calibration,
            pixel_area_scale=pixel_area_scale,
            component_merge_radius=component_merge_radius,
            bar_baseline=bar_baseline,
        )

        if dataset.empty:
            st.warning("No matching data pixels found inside the selected bounds.")
        else:
            if st.button("Review dataset before adding"):
                st.session_state.pending_dataset = {
                    "name": dataset_name.strip(),
                    "data": dataset.copy(),
                    "color": selected_color,
                }

if st.session_state.pending_dataset is not None:
    confirm_dataset_dialog()

if st.session_state.saved_datasets:
    st.subheader("Saved datasets")
    if st.button("Clear saved datasets"):
        st.session_state.saved_datasets.clear()
    else:
        display_datasets(st.session_state.saved_datasets)