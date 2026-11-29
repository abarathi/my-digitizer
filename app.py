import html
import os
import re
from decimal import Decimal, ROUND_DOWN

import altair as alt
import cv2
import numpy as np
import pandas as pd
import pytesseract
import streamlit as st
from PIL import Image
from streamlit_drawable_canvas import st_canvas

AUTO_SIGNIFICANT_FIGURES = 3


def upload_file():
    return st.file_uploader(
        "Upload an image",
        type=["gif", "tif", "tiff", "jpg", "jpeg", "png", "webp"],
    )


def select_workspace_tab(tab_label):
    st.session_state["workspace_tabs"] = tab_label


def parse_axis_unit(label):
    units = [value.strip() for value in re.findall(r"\(([^()]*)\)", label)]
    return ", ".join(value for value in units if value)


tesseract_cmd = os.environ.get("TESSERACT_CMD", "tesseract")
if tesseract_cmd == "tesseract" and os.name == "nt":
    default_tesseract_cmd = os.path.join(
        os.environ.get("ProgramFiles", r"C:\Program Files"),
        "Tesseract-OCR",
        "tesseract.exe",
    )
    if os.path.isfile(default_tesseract_cmd):
        tesseract_cmd = default_tesseract_cmd
pytesseract.pytesseract.tesseract_cmd = tesseract_cmd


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
    return (
        [(position, value) for position, value, _, _ in unique_ticks],
        max((decimal_places for _, _, _, decimal_places in unique_ticks), default=0),
    )


def read_chart_axis_ticks(image, bounds):
    x0, y0, x1, y1 = bounds
    ocr_scale = 2 if max(image.size) <= 3000 else 1
    ocr_image = np.asarray(image.convert("L"))
    if ocr_scale > 1:
        ocr_image = cv2.resize(
            ocr_image,
            None,
            fx=ocr_scale,
            fy=ocr_scale,
            interpolation=cv2.INTER_CUBIC,
        )

    recognized = pytesseract.image_to_data(
        ocr_image,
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
        normalized_text = text.strip().replace("\u2212", "-").replace(",", "")
        decimal_places = max(0, -Decimal(normalized_text).as_tuple().exponent)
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
        center_x = (left + width / 2) / ocr_scale
        center_y = (top + height / 2) / ocr_scale
        tick = (center_x, value, confidence, decimal_places)

        if x0 <= center_x <= x1:
            if center_y > y1:
                x_below.append(tick)
            elif center_y < y0:
                x_above.append(tick)
        if y0 <= center_y <= y1:
            if center_x < x0:
                y_left.append((center_y, value, confidence, decimal_places))
            elif center_x > x1:
                y_right.append((center_y, value, confidence, decimal_places))

    x_tick_candidates = x_below if len(x_below) >= len(x_above) else x_above
    y_tick_candidates = y_left if len(y_left) >= len(y_right) else y_right
    x_ticks, x_tick_decimals = deduplicate_ticks(x_tick_candidates)
    y_ticks, y_tick_decimals = deduplicate_ticks(y_tick_candidates)
    return x_ticks, y_ticks, x_tick_decimals, y_tick_decimals


def truncate_to_significant_figures(value, significant_figures):
    value = float(value)
    if value == 0 or not np.isfinite(value):
        return value

    decimal_value = Decimal(str(value))
    precision = Decimal(1).scaleb(
        decimal_value.copy_abs().adjusted() - significant_figures + 1
    )
    return float(decimal_value.quantize(precision, rounding=ROUND_DOWN))


def truncate_data_points_to_significant_figures(
    dataset,
    x_significant_figures,
    y_significant_figures,
):
    if dataset.empty:
        return dataset

    dataset.iloc[:, 0] = dataset.iloc[:, 0].map(
        lambda value: truncate_to_significant_figures(
            value,
            x_significant_figures,
        )
    )
    dataset.iloc[:, 1] = dataset.iloc[:, 1].map(
        lambda value: truncate_to_significant_figures(
            value,
            y_significant_figures,
        )
    )
    return dataset.drop_duplicates(ignore_index=True)


def display_interactive_data_graph(
    dataset,
    plot_type,
    x_scale,
    y_scale,
    point_color,
):
    x_column, y_column = dataset.columns
    chart = alt.Chart(dataset).encode(
        x=alt.X(
            field=x_column,
            type="quantitative",
            title=x_column,
            scale=alt.Scale(
                type="log" if x_scale == "Logarithmic" else "linear"
            ),
        ),
        y=alt.Y(
            field=y_column,
            type="quantitative",
            title=y_column,
            scale=alt.Scale(
                type="log" if y_scale == "Logarithmic" else "linear"
            ),
        ),
    )
    points = chart.mark_point(
        filled=True,
        size=75,
        color=point_color,
    ).encode(
        tooltip=[
            alt.Tooltip(field=x_column, type="quantitative", title=x_column),
            alt.Tooltip(field=y_column, type="quantitative", title=y_column),
        ]
    )
    if plot_type == "Line":
        line = chart.mark_line(color=point_color)
        chart = line + points
    else:
        chart = points

    st.altair_chart(
        chart.properties(height=400),
        use_container_width=True,
    )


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


def axis_pixel(value, calibration):
    slope, intercept, scale = calibration
    transformed_value = np.log(value) if scale == "Logarithmic" else value
    return float((transformed_value - intercept) / slope)


def create_color_mask(image, bounds, selected_color, tolerance):
    x0, y0, x1, y1 = bounds
    region = np.asarray(
        image.crop((x0, y0, x1 + 1, y1 + 1)).convert("RGB")
    )
    color = np.array(
        [int(selected_color[i:i + 2], 16) for i in (1, 3, 5)],
        dtype=np.int32,
    )
    difference = region.astype(np.int32) - color
    squared_distance = np.sum(difference * difference, axis=2)
    return squared_distance <= tolerance * tolerance


def find_points_off_detected_line(
    dataset,
    color_mask,
    bounds,
    x_calibration,
    y_calibration,
    existing_points=None,
):
    if dataset.empty:
        return []

    existing_points = existing_points or set()
    x0, _, _, _ = bounds
    data_columns = np.flatnonzero(np.any(color_mask, axis=0))
    if data_columns.size == 0:
        return list(range(1, len(dataset) + 1))

    center_y_values = np.array(
        [
            np.median(np.flatnonzero(color_mask[:, column]))
            for column in data_columns
        ],
        dtype=float,
    )
    tolerance_pixels = color_mask.shape[0] * 0.01
    invalid_rows = []

    for row_number, (x_value, y_value) in enumerate(
        dataset.itertuples(index=False, name=None),
        start=1,
    ):
        try:
            x_value = float(x_value)
            y_value = float(y_value)
            if (
                not np.isfinite(x_value)
                or not np.isfinite(y_value)
                or (
                    x_calibration[2] == "Logarithmic"
                    and x_value <= 0
                )
                or (
                    y_calibration[2] == "Logarithmic"
                    and y_value <= 0
                )
            ):
                invalid_rows.append(row_number)
                continue

            if (x_value, y_value) in existing_points:
                continue

            local_x = axis_pixel(x_value, x_calibration) - x0
            local_y = axis_pixel(y_value, y_calibration) - bounds[1]
        except (OverflowError, TypeError, ValueError):
            invalid_rows.append(row_number)
            continue

        if (
            not np.isfinite(local_x)
            or not np.isfinite(local_y)
            or local_x < data_columns[0]
            or local_x > data_columns[-1]
        ):
            invalid_rows.append(row_number)
            continue

        detected_y = np.interp(
            local_x,
            data_columns,
            center_y_values,
        )
        if abs(local_y - detected_y) > tolerance_pixels:
            invalid_rows.append(row_number)

    return invalid_rows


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
    bar_baseline=None,
    line_point_count=None,
    color_mask=None,
):
    x0, y0, _, _ = bounds
    mask = color_mask
    if mask is None:
        mask = create_color_mask(
            image,
            bounds,
            selected_color,
            tolerance,
        )

    def x_value(pixel_x):
        return axis_value(x0 + pixel_x, x_calibration)

    def y_value(pixel_y):
        return axis_value(y0 + pixel_y, y_calibration)

    points = []

    if plot_type == "Line":
        data_columns = np.flatnonzero(np.any(mask, axis=0))
        if line_point_count is None:
            for local_x in data_columns:
                matching_y = np.flatnonzero(mask[:, local_x])
                center_y = float(np.median(matching_y))
                points.append((x_value(local_x), y_value(center_y)))
        elif data_columns.size:
            center_y_values = np.array(
                [
                    np.median(np.flatnonzero(mask[:, local_x]))
                    for local_x in data_columns
                ],
                dtype=float,
            )
            first_x = x_value(float(data_columns[0]))
            last_x = x_value(float(data_columns[-1]))
            target_x_values = np.linspace(
                first_x,
                last_x,
                line_point_count,
            )
            target_local_x = np.array(
                [
                    axis_pixel(value, x_calibration) - x0
                    for value in target_x_values
                ],
                dtype=float,
            )
            target_y = np.interp(
                target_local_x,
                data_columns,
                center_y_values,
            )
            points.extend(
                (float(x), y_value(float(y)))
                for x, y in zip(target_x_values, target_y)
            )
    elif plot_type == "Scatter":
        count, labels, _, _ = cv2.connectedComponentsWithStats(
            mask.astype(np.uint8),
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


st.session_state.setdefault("saved_datasets", [])
st.session_state.setdefault("selected_data_color", "#ff0000")
st.session_state.setdefault("pending_dataset", None)
st.session_state.setdefault("current_dataset", None)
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

    st.success(f"Uploaded: {uploaded_file.name}")
    settings = st.sidebar
    settings.header("Graph settings")
    settings.subheader("Axis labels")

    x_axis_label = settings.text_input("X-axis label", value="X-axis")
    y_axis_label = settings.text_input("Y-axis label", value="Y-axis")
    x_unit = parse_axis_unit(x_axis_label)
    y_unit = parse_axis_unit(y_axis_label)
    settings.caption(
        f"Units from parentheses — X: {x_unit or 'not specified'}; "
        f"Y: {y_unit or 'not specified'}"
    )

    dataset_name = settings.text_input(
        "Dataset name",
        value=uploaded_file.name.rsplit(".", 1)[0],
    )
    image_id = (uploaded_file.name, uploaded_file.size)
    if st.session_state.get("plot_bounds_image_id") != image_id:
        st.session_state.plot_bounds_image_id = image_id
        st.session_state.selected_plot_bounds = None
        st.session_state.axis_ocr_result = None
        st.session_state.axis_ocr_signature = None
        st.session_state.current_dataset = None

    plot_type = settings.selectbox("Plot type", ["Line", "Scatter", "Bar"])
    line_point_count = None
    if plot_type == "Line":
        line_point_count = settings.number_input(
            "Number of line data points",
            min_value=2,
            max_value=1000,
            value=100,
            step=1,
            key="line_data_point_count",
        )
        settings.caption(
            "Samples are evenly spaced across the calibrated X range; "
            "Y values are interpolated along the detected line."
        )
    tolerance = settings.slider("Color matching tolerance", 0, 100, 20)
    min_component_area = settings.slider(
        "Minimum point/bar area (display pixels)",
        min_value=1,
        max_value=100,
        value=3,
    )

    settings.subheader("Data point precision")
    rounding_mode = settings.selectbox(
        "Precision mode",
        [
            f"Automatic ({AUTO_SIGNIFICANT_FIGURES} significant figures)",
            "Manual significant figures",
        ],
    )
    x_significant_figures = y_significant_figures = AUTO_SIGNIFICANT_FIGURES
    if rounding_mode == "Manual significant figures":
        x_rounding, y_rounding = settings.columns(2)
        with x_rounding:
            x_significant_figures = st.number_input(
                "X significant figures",
                min_value=1,
                max_value=15,
                value=4,
                step=1,
                key="x_manual_significant_figures",
            )
        with y_rounding:
            y_significant_figures = st.number_input(
                "Y significant figures",
                min_value=1,
                max_value=15,
                value=4,
                step=1,
                key="y_manual_significant_figures",
            )
        settings.caption(
            "Values beyond the selected significant figures are truncated, "
            "not rounded."
        )
    else:
        settings.caption(
            "Automatic precision truncates values to "
            f"{AUTO_SIGNIFICANT_FIGURES} significant figures."
        )

    bar_baseline = None
    if plot_type == "Bar":
        bar_baseline = settings.number_input(
            "Custom bar baseline (Y value)",
            value=0.0,
        )
        settings.caption(
            "Bar values are calculated as the top value minus this baseline."
        )

    st.markdown(
        """
        <style>
        .st-key-open_dataset_tab,
        .st-key-open_setup_tab {
            position: fixed;
            top: 50%;
            bottom: auto;
            transform: translateY(-50%);
            z-index: 1000;
        }
        .st-key-open_dataset_tab {
            right: 1.25rem;
        }
        .st-key-open_setup_tab {
            left: 22rem;
        }
        .st-key-open_dataset_tab button,
        .st-key-open_setup_tab button {
            min-width: 5rem;
            min-height: 6rem;
            border-radius: 0.5rem;
            font-size: 2.5rem;
            box-shadow: 0 2px 8px rgba(0, 0, 0, 0.25);
        }
        @media (max-width: 768px) {
            .st-key-open_setup_tab {
                left: 1.25rem;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    setup_tab_label = "Axis calibration + graph bounds + color picker"
    dataset_tab_label = "Dataset + augmented graph"
    setup_tab, dataset_tab = st.tabs(
        [setup_tab_label, dataset_tab_label],
        key="workspace_tabs",
        on_change="rerun",
    )
    with setup_tab:
        if setup_tab.open:
            _, next_tab_column = st.columns([12, 1])
            with next_tab_column:
                st.button(
                    "→",
                    key="open_dataset_tab",
                    help="Go to Dataset + augmented graph",
                    on_click=select_workspace_tab,
                    args=(dataset_tab_label,),
                )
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

        st.subheader("Pick data color from chart")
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

        st.subheader("Axis calibration")
        calibration_method = st.selectbox(
            "Calibration method",
            ["Automatic OCR", "Manual input"],
        )
        x_scale_options = (
            ["Auto-detect", "Linear", "Logarithmic"]
            if calibration_method == "Automatic OCR"
            else ["Linear", "Logarithmic"]
        )
        scale_key_suffix = (
            "ocr" if calibration_method == "Automatic OCR" else "manual"
        )
        x_range, y_range = st.columns(2)
        with x_range:
            x_scale_choice = st.selectbox(
                "X scale",
                x_scale_options,
                key=f"x_scale_choice_{scale_key_suffix}",
            )
        with y_range:
            y_scale_choice = st.selectbox(
                "Y scale",
                x_scale_options,
                key=f"y_scale_choice_{scale_key_suffix}",
            )

        x_min = x_max = y_min = y_max = None
        if calibration_method == "Manual input":
            st.caption(
                "Enter the axis values at the plot rectangle edges. "
                "Y minimum is at the bottom; Y maximum is at the top."
            )
            x_values, y_values = st.columns(2)
            with x_values:
                x_min = st.number_input(
                    "X-axis minimum (left)",
                    value=0.0,
                    format="%.10g",
                    key="manual_x_min",
                )
                x_max = st.number_input(
                    "X-axis maximum (right)",
                    value=1.0,
                    format="%.10g",
                    key="manual_x_max",
                )
            with y_values:
                y_min = st.number_input(
                    "Y-axis minimum (bottom)",
                    value=0.0,
                    format="%.10g",
                    key="manual_y_min",
                )
                y_max = st.number_input(
                    "Y-axis maximum (top)",
                    value=1.0,
                    format="%.10g",
                    key="manual_y_max",
                )

        axis_signature = (image_id, bounds)
        if st.session_state.axis_ocr_signature != axis_signature:
            st.session_state.axis_ocr_signature = axis_signature
            st.session_state.axis_ocr_result = None

        ocr_error = None
        if (
            bounds is not None
            and calibration_method == "Automatic OCR"
            and st.button("Read chart axes with OCR")
        ):
            try:
                (
                    x_ticks,
                    y_ticks,
                    x_tick_decimals,
                    y_tick_decimals,
                ) = read_chart_axis_ticks(source_image, bounds)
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
                        "x_tick_decimals": x_tick_decimals,
                        "y_tick_decimals": y_tick_decimals,
                    }

        if ocr_error:
            st.error(ocr_error)

        axis_ocr_result = st.session_state.axis_ocr_result
        x_calibration = None
        y_calibration = None
        x_scale = None
        y_scale = None
        calibration_error = None
        if (
            calibration_method == "Automatic OCR"
            and axis_ocr_result is not None
        ):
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
        elif calibration_method == "Manual input" and bounds is not None:
            x0, y0, x1, y1 = bounds
            x_scale = x_scale_choice
            y_scale = y_scale_choice
            if x_min >= x_max:
                calibration_error = "X-axis minimum must be less than its maximum."
            elif y_min >= y_max:
                calibration_error = "Y-axis minimum must be less than its maximum."
            elif x_scale == "Logarithmic" and x_min <= 0:
                calibration_error = (
                    "X-axis values must be positive for a logarithmic scale."
                )
            elif y_scale == "Logarithmic" and y_min <= 0:
                calibration_error = (
                    "Y-axis values must be positive for a logarithmic scale."
                )
            else:
                x_calibration = fit_axis_calibration(
                    [(x0, x_min), (x1, x_max)],
                    x_scale,
                )
                y_calibration = fit_axis_calibration(
                    [(y1, y_min), (y0, y_max)],
                    y_scale,
                )

        if calibration_error:
            st.error(calibration_error)

        st.subheader("Review dataset")
        if st.button(
            "Review dataset before adding",
            key="review_dataset",
        ):
            current_dataset = st.session_state.current_dataset
            if current_dataset is None:
                st.warning("No valid dataset is ready to review.")
            else:
                st.session_state.pending_dataset = {
                    "name": current_dataset["name"],
                    "data": current_dataset["data"].copy(),
                    "color": current_dataset["color"],
                }

        pending_dataset = st.session_state.pending_dataset
        if pending_dataset is not None:
            st.write(f"**Dataset:** {pending_dataset['name']}")
            st.write(f"**Color used:** {pending_dataset['color']}")
            st.dataframe(
                pending_dataset["data"],
                use_container_width=True,
            )

            confirm_column, cancel_column = st.columns(2)
            with confirm_column:
                if st.button("Confirm and add", key="confirm_dataset"):
                    add_saved_dataset(
                        pending_dataset["name"],
                        pending_dataset["data"],
                    )
                    st.session_state.pending_dataset = None
                    st.rerun()
            with cancel_column:
                if st.button("Cancel", key="cancel_dataset"):
                    st.session_state.pending_dataset = None
                    st.rerun()

    with dataset_tab:
        if dataset_tab.open:
            previous_tab_column, _ = st.columns([1, 12])
            with previous_tab_column:
                st.button(
                    "←",
                    key="open_setup_tab",
                    help="Go to Axis calibration + graph bounds + color picker",
                    on_click=select_workspace_tab,
                    args=(setup_tab_label,),
                )
        current_dataset_ready = False
        if bounds is None:
            st.info(
                "Use the Axis calibration + graph bounds + color picker tab "
                "to select the plot area."
            )
        elif (
            calibration_method == "Automatic OCR"
            and axis_ocr_result is None
        ):
            if not ocr_error:
                st.info(
                    "Select Read chart axes with OCR in the Axis calibration "
                    "tab to calibrate the axes."
                )
        elif calibration_error:
            st.error(calibration_error)
        elif x_calibration is None or y_calibration is None:
            st.error(
                "The axis values are inconsistent or cannot be used for "
                "calibration. Check the values and selected scale."
            )
        elif (
            plot_type == "Bar"
            and y_scale == "Logarithmic"
            and bar_baseline <= 0
        ):
            st.error(
                "The bar baseline must be positive for a logarithmic Y axis."
            )
        elif not dataset_name.strip():
            st.error("Enter a name for the dataset.")
        else:
            color_mask = create_color_mask(
                source_image,
                bounds,
                selected_color,
                tolerance,
            )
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
                bar_baseline=bar_baseline,
                line_point_count=line_point_count,
                color_mask=color_mask,
            )
            dataset = truncate_data_points_to_significant_figures(
                dataset,
                int(x_significant_figures),
                int(y_significant_figures),
            )

            point_edit_error = None
            if dataset.empty:
                st.warning("No matching data pixels found inside the selected bounds.")
            else:
                if plot_type == "Line":
                    st.subheader("Adjust line data points")
                    st.caption(
                        "Add a row with + or delete a row from its row menu. "
                        "New or edited points must be within 1% of the plot "
                        "height from the detected line."
                    )
                    point_editor_signature = (
                        image_id,
                        bounds,
                        selected_color,
                        tolerance,
                        line_point_count,
                        x_calibration,
                        y_calibration,
                        dataset.to_csv(index=False),
                    )
                    existing_points = {
                        (float(x_value), float(y_value))
                        for x_value, y_value in dataset.itertuples(
                            index=False,
                            name=None,
                        )
                    }
                    edited_dataset = st.data_editor(
                        dataset,
                        num_rows="dynamic",
                        use_container_width=True,
                        hide_index=True,
                        key=(
                            "line_data_points_"
                            f"{abs(hash(point_editor_signature))}"
                        ),
                    )
                    edited_dataset = edited_dataset.apply(
                        pd.to_numeric,
                        errors="coerce",
                    )
                    missing_values = edited_dataset.isna()
                    incomplete_rows = (
                        missing_values.any(axis=1)
                        & ~missing_values.all(axis=1)
                    )
                    if incomplete_rows.any():
                        row_numbers = (
                            np.flatnonzero(incomplete_rows.to_numpy()) + 1
                        ).tolist()
                        point_edit_error = (
                            "Complete or delete partially filled row(s): "
                            f"{row_numbers}."
                        )
                    else:
                        edited_points = edited_dataset.loc[
                            ~missing_values.all(axis=1)
                        ].reset_index(drop=True)
                        edited_points = truncate_data_points_to_significant_figures(
                            edited_points,
                            int(x_significant_figures),
                            int(y_significant_figures),
                        )
                        invalid_rows = find_points_off_detected_line(
                            edited_points,
                            color_mask,
                            bounds,
                            x_calibration,
                            y_calibration,
                            existing_points,
                        )
                        if invalid_rows:
                            point_edit_error = (
                                "Point row(s) "
                                f"{invalid_rows} must be within 1% of the plot "
                                "height from the detected line and within its "
                                "X range."
                            )
                        else:
                            dataset = edited_points.drop_duplicates(
                                ignore_index=True
                            )
                            dataset.sort_values(
                                dataset.columns[0],
                                inplace=True,
                                ignore_index=True,
                            )

                if point_edit_error:
                    st.error(point_edit_error)
                elif dataset.empty:
                    st.warning("No data points remain in the dataset.")
                else:
                    st.session_state.current_dataset = {
                        "name": dataset_name.strip(),
                        "data": dataset.copy(),
                        "color": selected_color,
                    }
                    current_dataset_ready = True
                    st.caption(f"Data points: {len(dataset)}")
                    st.subheader("Interactive graph of extracted data")
                    st.caption("Hover over a point to see its X and Y values.")
                    display_interactive_data_graph(
                        dataset,
                        plot_type,
                        x_scale,
                        y_scale,
                        selected_color,
                    )
                    st.subheader("Dataset")
                    st.dataframe(dataset, use_container_width=True)

        if not current_dataset_ready:
            st.session_state.current_dataset = None
        if st.session_state.saved_datasets:
            st.subheader("Saved datasets")
            if st.button("Clear saved datasets"):
                st.session_state.saved_datasets.clear()
            else:
                display_datasets(st.session_state.saved_datasets)
else:
    st.session_state.current_dataset = None

if uploaded_file is None and st.session_state.saved_datasets:
    st.subheader("Saved datasets")
    if st.button("Clear saved datasets"):
        st.session_state.saved_datasets.clear()
    else:
        display_datasets(st.session_state.saved_datasets)