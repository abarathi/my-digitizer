import csv
import html
import io
import os
import re
import uuid
from decimal import Decimal, ROUND_DOWN

import altair as alt
import cv2
import numpy as np
import pandas as pd
import pytesseract
import streamlit as st
from PIL import Image, ImageDraw
from streamlit_drawable_canvas import st_canvas

AUTO_SIGNIFICANT_FIGURES = 3
MAX_DESKEW_ANGLE = 10.0
LINE_GAP_TOLERANCE_PX = 10

POINT_SELECTION_WHEEL_ZOOM_JS = """
export default function(component) {
    const { data, setStateValue } = component;
    const container = document.querySelector(".st-key-point_selection_canvas");
    if (!container) return;

    let view = { ...data.view };
    let updateTimer = null;
    const clamp = (value, minimum, maximum) =>
        Math.max(minimum, Math.min(maximum, value));

    const handleWheel = (event) => {
        const path = event.composedPath();
        if (!path.includes(container)) return;

        const canvas = path.find((item) => item instanceof HTMLCanvasElement);
        if (!canvas) return;

        const zoom = Number(view.zoom) || 1;
        const nextZoom = clamp(
            zoom * Math.exp(-event.deltaY * 0.0015),
            1,
            8
        );
        if (Math.abs(nextZoom - zoom) < 0.001) return;
        event.preventDefault();

        const rect = canvas.getBoundingClientRect();
        if (!rect.width || !rect.height) return;

        const ratioX = clamp((event.clientX - rect.left) / rect.width, 0, 1);
        const ratioY = clamp((event.clientY - rect.top) / rect.height, 0, 1);
        const imageX = Number(view.left) + ratioX * Number(view.width);
        const imageY = Number(view.top) + ratioY * Number(view.height);
        const width = Number(data.imageWidth) / nextZoom;
        const height = Number(data.imageHeight) / nextZoom;

        view = {
            zoom: nextZoom,
            left: clamp(imageX - ratioX * width, 0, data.imageWidth - width),
            top: clamp(imageY - ratioY * height, 0, data.imageHeight - height),
            width,
            height
        };

        if (updateTimer) clearTimeout(updateTimer);
        updateTimer = setTimeout(() => {
            setStateValue("view", view);
            updateTimer = null;
        }, 75);
    };

    document.addEventListener("wheel", handleWheel, {
        capture: true,
        passive: false
    });
    return () => {
        document.removeEventListener("wheel", handleWheel, true);
        if (updateTimer) clearTimeout(updateTimer);
    };
};
"""


@st.cache_resource
def get_point_selection_wheel_zoom_component():
    return st.components.v2.component(
        "my_digitizer_point_selection_wheel_zoom",
        js=POINT_SELECTION_WHEEL_ZOOM_JS,
    )


def upload_file():
    return st.file_uploader(
        "Upload an image",
        type=["gif", "tif", "tiff", "jpg", "jpeg", "png", "webp"],
    )


def deskew_image(image):
    image_array = np.asarray(image.convert("RGB"))
    detection_scale = min(1.0, 2000 / max(image.size))
    detection_image = (
        image_array
        if detection_scale == 1
        else cv2.resize(
            image_array,
            None,
            fx=detection_scale,
            fy=detection_scale,
            interpolation=cv2.INTER_AREA,
        )
    )
    grayscale = cv2.cvtColor(detection_image, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(grayscale, 50, 150, apertureSize=3)

    min_dimension = min(detection_image.shape[:2])
    max_dimension = max(detection_image.shape[:2])
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 1800,
        threshold=max(30, int(min_dimension * 0.08)),
        minLineLength=max(40, int(min_dimension * 0.25)),
        maxLineGap=max(8, int(max_dimension * 0.02)),
    )
    if lines is None:
        return image, 0.0

    angles = []
    lengths = []
    for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
        length = float(np.hypot(x2 - x1, y2 - y1))
        angle = (
            np.degrees(np.arctan2(y2 - y1, x2 - x1)) + 90
        ) % 180 - 90
        if abs(angle) <= MAX_DESKEW_ANGLE:
            skew_angle = angle
        elif abs(abs(angle) - 90) <= MAX_DESKEW_ANGLE:
            skew_angle = angle - np.copysign(90, angle)
        else:
            continue
        angles.append(skew_angle)
        lengths.append(length)

    if not angles:
        return image, 0.0

    angles = np.asarray(angles)
    lengths = np.asarray(lengths)
    order = np.argsort(angles)
    cumulative_lengths = np.cumsum(lengths[order])
    median_index = np.searchsorted(
        cumulative_lengths,
        cumulative_lengths[-1] / 2,
    )
    skew_angle = angles[order[median_index]]

    inliers = np.abs(angles - skew_angle) <= 2.0
    if lengths[inliers].sum() < lengths.sum() * 0.6:
        return image, 0.0
    if abs(skew_angle) < 0.25:
        return image, 0.0

    width, height = image.size
    rotation = cv2.getRotationMatrix2D(
        (width / 2, height / 2),
        float(skew_angle),
        1.0,
    )
    cos_angle = abs(rotation[0, 0])
    sin_angle = abs(rotation[0, 1])
    output_width = int(np.ceil(height * sin_angle + width * cos_angle))
    output_height = int(np.ceil(height * cos_angle + width * sin_angle))
    rotation[0, 2] += output_width / 2 - width / 2
    rotation[1, 2] += output_height / 2 - height / 2

    straightened = cv2.warpAffine(
        image_array,
        rotation,
        (output_width, output_height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )
    return Image.fromarray(straightened), float(skew_angle)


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
    datasets,
    plot_type,
    x_scale,
    y_scale,
    x_column,
    y_column,
):
    graph_rows = []
    dataset_names = []
    dataset_colors = []
    for dataset in datasets:
        base_name = dataset["name"]
        graph_name = base_name
        suffix = 2
        while graph_name in dataset_names:
            graph_name = f"{base_name} ({suffix})"
            suffix += 1
        dataset_names.append(graph_name)
        dataset_colors.append(dataset["color"])

        dataset_x_column, dataset_y_column = dataset["data"].columns
        for x_value, y_value in dataset["data"][
            [dataset_x_column, dataset_y_column]
        ].itertuples(index=False, name=None):
            graph_rows.append(
                {
                    "dataset": graph_name,
                    "x": x_value,
                    "y": y_value,
                    "plot_type": dataset.get("plot_type", plot_type),
                }
            )

    chart = alt.Chart(pd.DataFrame(graph_rows)).encode(
        x=alt.X(
            field="x",
            type="quantitative",
            title=x_column,
            scale=alt.Scale(
                type="log" if x_scale == "Logarithmic" else "linear"
            ),
        ),
        y=alt.Y(
            field="y",
            type="quantitative",
            title=y_column,
            scale=alt.Scale(
                type="log" if y_scale == "Logarithmic" else "linear"
            ),
        ),
        color=alt.Color(
            field="dataset",
            type="nominal",
            title="Dataset",
            scale=alt.Scale(domain=dataset_names, range=dataset_colors),
        ),
        tooltip=[
            alt.Tooltip(field="dataset", type="nominal", title="Dataset"),
            alt.Tooltip(field="x", type="quantitative", title=x_column),
            alt.Tooltip(field="y", type="quantitative", title=y_column),
        ],
    )
    points = chart.mark_point(filled=True, size=75)
    lines = (
        chart.transform_filter(alt.datum.plot_type == "Line")
        .mark_line()
        .encode(order=alt.Order(field="x", type="quantitative"))
    )

    st.altair_chart(
        (lines + points).properties(height=400),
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


def create_connected_color_mask(
    image,
    bounds,
    selected_color,
    tolerance,
    seed_point,
):
    color_mask = create_color_mask(image, bounds, selected_color, tolerance)
    x0, y0, x1, y1 = bounds
    seed_x, seed_y = seed_point
    if not (x0 <= seed_x <= x1 and y0 <= seed_y <= y1):
        return np.zeros_like(color_mask)

    local_x = seed_x - x0
    local_y = seed_y - y0
    if not color_mask[local_y, local_x]:
        return np.zeros_like(color_mask)

    bridge_kernel_size = LINE_GAP_TOLERANCE_PX + 1
    bridge_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (bridge_kernel_size, bridge_kernel_size),
    )
    bridged_mask = cv2.dilate(
        color_mask.astype(np.uint8),
        bridge_kernel,
    )
    _, labels = cv2.connectedComponents(
        bridged_mask,
        connectivity=8,
    )
    component_label = labels[local_y, local_x]
    return color_mask & (labels == component_label)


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


def selection_canvas_point_to_image(point, canvas_size, view_bounds):
    canvas_width, canvas_height = canvas_size
    view_x0, view_y0, view_x1, view_y1 = view_bounds
    view_x, view_y = display_point_to_image(
        point,
        canvas_width,
        canvas_height,
        view_x1 - view_x0,
        view_y1 - view_y0,
    )
    return int(round(view_x0 + view_x)), int(round(view_y0 + view_y))


def draw_selected_points_on_view(image, selected_points, view_bounds):
    view_x0, view_y0, view_x1, view_y1 = view_bounds
    view_width = view_x1 - view_x0
    view_height = view_y1 - view_y0
    drawing = ImageDraw.Draw(image)

    for image_x, image_y in selected_points:
        if not (
            view_x0 <= image_x < view_x1
            and view_y0 <= image_y < view_y1
        ):
            continue
        canvas_x = int(
            round((image_x - view_x0 + 0.5) * image.width / view_width - 0.5)
        )
        canvas_y = int(
            round((image_y - view_y0 + 0.5) * image.height / view_height - 0.5)
        )
        drawing.ellipse(
            (canvas_x - 6, canvas_y - 6, canvas_x + 6, canvas_y + 6),
            fill="#00c853",
            outline="#006b2c",
            width=2,
        )
    return image


def extract_selected_scatter_points(
    selected_points,
    bounds,
    x_calibration,
    y_calibration,
    x_axis_label,
    y_axis_label,
):
    x0, y0, x1, y1 = bounds
    data_points = []
    outside_bounds = 0

    for image_x, image_y in selected_points:
        if not (x0 <= image_x <= x1 and y0 <= image_y <= y1):
            outside_bounds += 1
            continue
        data_points.append(
            (
                axis_value(image_x, x_calibration),
                axis_value(image_y, y_calibration),
            )
        )

    x_column = x_axis_label.strip() or "X"
    y_column = y_axis_label.strip() or "Y"
    if x_column == y_column:
        y_column = f"Y: {y_column}"

    dataset = pd.DataFrame(data_points, columns=[x_column, y_column])
    if not dataset.empty:
        dataset.sort_values(x_column, inplace=True, ignore_index=True)
    return dataset, outside_bounds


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


def create_combined_datasets_csv(datasets):
    output = io.StringIO(newline="")
    writer = csv.writer(output)

    dataset_headers = []
    column_headers = []
    for item in datasets:
        dataset_headers.extend([item["name"], ""])
        column_headers.extend(
            [str(column) for column in item["data"].columns]
        )

    writer.writerow(dataset_headers)
    writer.writerow(column_headers)

    row_count = max(len(item["data"]) for item in datasets)
    for row_index in range(row_count):
        combined_row = []
        for item in datasets:
            data = item["data"]
            if row_index < len(data):
                combined_row.extend(data.iloc[row_index].tolist())
            else:
                combined_row.extend(["", ""])
        writer.writerow(combined_row)

    return output.getvalue()


def display_datasets(datasets):
    st.download_button(
        "Download everything as CSV",
        data=create_combined_datasets_csv(datasets).encode("utf-8"),
        file_name="all_datasets.csv",
        mime="text/csv",
        key="download_all_datasets",
    )

    for item in datasets:
        name_key = f"saved_dataset_name_{item['id']}"
        item.setdefault("edit_revision", 0)
        if name_key not in st.session_state:
            st.session_state[name_key] = item["name"]

    rename_error = st.session_state.get("saved_dataset_name_error")
    if rename_error:
        st.error(rename_error)

    tabs = st.tabs([item["name"] for item in datasets])
    for tab, item in zip(tabs, datasets):
        dataset_id = item["id"]
        with tab:
            st.text_input(
                "Dataset name",
                key=f"saved_dataset_name_{dataset_id}",
                on_change=rename_saved_dataset,
                args=(dataset_id,),
            )
            st.caption("Add rows with + or delete points from a row menu.")
            edited_data = st.data_editor(
                item["data"],
                num_rows="dynamic",
                use_container_width=True,
                hide_index=True,
                key=(
                    f"saved_dataset_points_{dataset_id}_"
                    f"{item['edit_revision']}"
                ),
            )
            edited_data = edited_data.apply(pd.to_numeric, errors="coerce")
            missing_values = edited_data.isna()
            incomplete_rows = (
                missing_values.any(axis=1)
                & ~missing_values.all(axis=1)
            )
            if incomplete_rows.any():
                row_numbers = (
                    np.flatnonzero(incomplete_rows.to_numpy()) + 1
                ).tolist()
                st.error(
                    "Complete or delete partially filled row(s): "
                    f"{row_numbers}."
                )
            else:
                edited_data = edited_data.loc[
                    ~missing_values.all(axis=1)
                ].reset_index(drop=True)
                editor_changed = not edited_data.equals(item["data"])
                edited_data = truncate_data_points_to_significant_figures(
                    edited_data,
                    item["x_significant_figures"],
                    item["y_significant_figures"],
                )
                edited_data = edited_data.sort_values(
                    edited_data.columns[0],
                    ignore_index=True,
                )
                item["data"] = edited_data
                if editor_changed:
                    item["edit_revision"] += 1
                    st.rerun()

            st.button(
                "Delete dataset",
                key=f"delete_saved_dataset_{dataset_id}",
                on_click=delete_saved_dataset,
                args=(dataset_id,),
            )

            safe_name = re.sub(r"[^A-Za-z0-9_-]+", "_", item["name"]).strip("_")
            safe_name = safe_name or "dataset"
            st.download_button(
                "Download dataset as CSV",
                data=item["data"].to_csv(index=False).encode("utf-8"),
                file_name=f"{safe_name}.csv",
                mime="text/csv",
                key=f"download_dataset_{dataset_id}",
            )


def rename_saved_dataset(dataset_id):
    datasets = st.session_state.saved_datasets
    dataset = next(
        item for item in datasets if item["id"] == dataset_id
    )
    name_key = f"saved_dataset_name_{dataset_id}"
    requested_name = st.session_state[name_key].strip()
    if not requested_name:
        st.session_state[name_key] = dataset["name"]
        st.session_state.saved_dataset_name_error = (
            "Dataset names cannot be empty."
        )
        return

    existing_names = {
        item["name"]
        for item in datasets
        if item["id"] != dataset_id
    }
    new_name = requested_name
    suffix = 2
    while new_name in existing_names:
        new_name = f"{requested_name} ({suffix})"
        suffix += 1

    dataset["name"] = new_name
    st.session_state[name_key] = new_name
    st.session_state.saved_dataset_name_error = None


def delete_saved_dataset(dataset_id):
    st.session_state.saved_datasets = [
        item
        for item in st.session_state.saved_datasets
        if item["id"] != dataset_id
    ]
    for key in list(st.session_state.keys()):
        if key == f"saved_dataset_name_{dataset_id}" or key.startswith(
            f"saved_dataset_points_{dataset_id}_"
        ):
            del st.session_state[key]


def add_saved_dataset(
    name,
    dataset,
    color,
    plot_type,
    x_significant_figures,
    y_significant_figures,
):
    saved_names = {item["name"] for item in st.session_state.saved_datasets}
    saved_name = name
    suffix = 2
    while saved_name in saved_names:
        saved_name = f"{name} ({suffix})"
        suffix += 1

    dataset_id = uuid.uuid4().hex
    dataset = dataset.sort_values(
        dataset.columns[0],
        ascending=True,
        kind="stable",
        ignore_index=True,
    )
    st.session_state.saved_datasets.append(
        {
            "id": dataset_id,
            "name": saved_name,
            "data": dataset,
            "color": color,
            "plot_type": plot_type,
            "x_significant_figures": x_significant_figures,
            "y_significant_figures": y_significant_figures,
            "edit_revision": 0,
        }
    )
    st.session_state[f"saved_dataset_name_{dataset_id}"] = saved_name


def clear_saved_datasets():
    st.session_state.saved_datasets.clear()
    st.session_state.saved_dataset_name_error = None
    for key in list(st.session_state.keys()):
        if key.startswith(
            ("saved_dataset_name_", "saved_dataset_points_")
        ):
            del st.session_state[key]


st.session_state.setdefault("saved_datasets", [])
st.session_state.setdefault("selected_data_color", "#ff0000")
st.session_state.setdefault("pending_dataset", None)
st.session_state.setdefault("pending_dataset_name", "")
st.session_state.setdefault("current_dataset", None)
st.session_state.setdefault("axis_ocr_result", None)
st.session_state.setdefault("axis_ocr_signature", None)
for saved_dataset in st.session_state.saved_datasets:
    if "id" not in saved_dataset:
        saved_dataset["id"] = uuid.uuid4().hex
    if "color" not in saved_dataset:
        saved_dataset["color"] = st.session_state.selected_data_color
    saved_dataset.setdefault(
        "x_significant_figures",
        AUTO_SIGNIFICANT_FIGURES,
    )
    saved_dataset.setdefault(
        "y_significant_figures",
        AUTO_SIGNIFICANT_FIGURES,
    )
    saved_dataset.setdefault("edit_revision", 0)
    saved_data = saved_dataset["data"]
    saved_dataset["data"] = saved_data.sort_values(
        saved_data.columns[0],
        ascending=True,
        kind="stable",
        ignore_index=True,
    )

uploaded_file = upload_file()

if uploaded_file is not None:
    source_image = Image.open(uploaded_file).convert("RGB")
    source_image, deskew_angle = deskew_image(source_image)
    image = source_image.copy()
    image.thumbnail((800, 600))
    pixel_scale_x = source_image.width / image.width
    pixel_scale_y = source_image.height / image.height
    pixel_area_scale = pixel_scale_x * pixel_scale_y

    st.success(f"Uploaded: {uploaded_file.name}")
    if deskew_angle:
        st.info(
            "Automatically straightened the image by "
            f"{abs(deskew_angle):.1f}°."
        )
    settings = st.sidebar
    settings.header("Graph settings")
    plot_type = settings.selectbox(
        "Plot type",
        ["Line", "Scatter", "Bar"],
        index=None,
        placeholder="Select plot type",
        key="plot_type",
    )
    settings.subheader("Axis labels")

    x_axis_label = settings.text_input("X-axis label", value="X-axis")
    y_axis_label = settings.text_input("Y-axis label", value="Y-axis")
    x_unit = parse_axis_unit(x_axis_label)
    y_unit = parse_axis_unit(y_axis_label)
    settings.caption(
        f"Units from parentheses — X: {x_unit or 'not specified'}; "
        f"Y: {y_unit or 'not specified'}"
    )

    image_id = (uploaded_file.name, uploaded_file.size)
    if st.session_state.get("point_selection_image_id") != image_id:
        st.session_state.point_selection_image_id = image_id
        st.session_state.selected_scatter_points = []
        st.session_state.selected_line_seed_point = None
        st.session_state.point_selection_canvas_revision = 0
    if "dataset_name" not in st.session_state:
        st.session_state.dataset_name = uploaded_file.name.rsplit(".", 1)[0]
    if st.session_state.get("plot_bounds_image_id") != image_id:
        st.session_state.plot_bounds_image_id = image_id
        st.session_state.selected_plot_bounds = None
        st.session_state.axis_ocr_result = None
        st.session_state.axis_ocr_signature = None
        st.session_state.current_dataset = None
        st.session_state.dataset_name = uploaded_file.name.rsplit(".", 1)[0]
    if not st.session_state.dataset_name.strip():
        st.session_state.dataset_name = uploaded_file.name.rsplit(".", 1)[0]
    dataset_name = st.session_state.dataset_name

    line_point_count = None
    if plot_type == "Line":
        line_point_count = settings.number_input(
            "Number of line data points",
            min_value=2,
            max_value=100,
            value=100,
            step=1,
            key="line_data_point_count",
        )
        settings.caption(
            "Samples are evenly spaced across the calibrated X range; "
            "Y values are interpolated along the detected line."
        )
    tolerance = 20
    min_component_area = 3
    if plot_type != "Scatter":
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
        .st-key-open_saved_datasets_tab,
        .st-key-open_setup_tab,
        .st-key-open_augmented_tab {
            position: fixed;
            top: 50%;
            bottom: auto;
            transform: translateY(-50%);
            z-index: 1000;
        }
        .st-key-open_dataset_tab,
        .st-key-open_saved_datasets_tab {
            right: 1.25rem;
        }
        .st-key-open_setup_tab,
        .st-key-open_augmented_tab {
            left: 22rem;
        }
        .st-key-open_dataset_tab button,
        .st-key-open_saved_datasets_tab button,
        .st-key-open_setup_tab button,
        .st-key-open_augmented_tab button {
            min-width: 5rem;
            min-height: 6rem;
            border-radius: 0.5rem;
            font-size: 2.5rem;
            box-shadow: 0 2px 8px rgba(0, 0, 0, 0.25);
        }
        @media (max-width: 768px) {
            .st-key-open_setup_tab,
            .st-key-open_augmented_tab {
                left: 1.25rem;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    setup_tab_label = "Axis calibration + graph bounds + color picker"
    dataset_tab_label = "Dataset + augmented graph"
    saved_datasets_tab_label = "Saved datasets"
    setup_tab, dataset_tab, saved_datasets_tab = st.tabs(
        [setup_tab_label, dataset_tab_label, saved_datasets_tab_label],
        key="workspace_tabs",
        on_change="rerun",
    )
    point_selection_view_bounds = (
        0,
        0,
        source_image.width,
        source_image.height,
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

        st.subheader("Choose dataset color")
        if plot_type == "Scatter":
            st.caption(
                "For Scatter plots, this color styles the dataset; select "
                "points individually in this tab."
            )
        elif plot_type == "Line":
            st.caption(
                "Sample or choose the line color to trace, then click the "
                "line itself in the selection canvas below."
            )
        else:
            st.caption(
                "Click the chart's data color, then choose Use sampled color."
            )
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
            (
                "Dataset display color"
                if plot_type == "Scatter"
                else "Data color used for extraction"
            ),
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

        if plot_type in (None, "Scatter", "Line"):
            if plot_type == "Line":
                st.subheader("Select a line to trace")
                st.caption(
                    "Choose the line color with the picker above, then click "
                    "the line itself. Gaps up to 10 pixels are bridged."
                )
            elif plot_type == "Scatter":
                st.subheader("Scatter point selection")
                st.caption(
                    "Click the center of each point to include it. Clicks "
                    "outside the graph bounds are ignored."
                )
            else:
                st.subheader("Scatter point selection")
                st.caption(
                    "Click the center of each point. Choose Scatter in Graph "
                    "settings to use these selections."
                )
            if bounds is None:
                st.info(
                    "Draw the graph bounds above; selections outside those "
                    "bounds will be ignored."
                )

            wheel_key = "point_selection_wheel_zoom_" + str(
                abs(hash((image_id, source_image.size)))
            )
            default_view = {
                "zoom": 1.0,
                "left": 0.0,
                "top": 0.0,
                "width": float(source_image.width),
                "height": float(source_image.height),
            }
            wheel_widget_state = st.session_state.get(wheel_key, {})
            view_state = wheel_widget_state.get("view", default_view)
            scatter_zoom = max(
                1.0,
                min(8.0, float(view_state.get("zoom", 1.0))),
            )
            crop_width = max(
                1,
                int(round(source_image.width / scatter_zoom)),
            )
            crop_height = max(
                1,
                int(round(source_image.height / scatter_zoom)),
            )
            crop_left = max(
                0,
                min(
                    source_image.width - crop_width,
                    int(round(float(view_state.get("left", 0.0)))),
                ),
            )
            crop_top = max(
                0,
                min(
                    source_image.height - crop_height,
                    int(round(float(view_state.get("top", 0.0)))),
                ),
            )
            point_selection_view_bounds = (
                crop_left,
                crop_top,
                crop_left + crop_width,
                crop_top + crop_height,
            )
            current_view = {
                "zoom": scatter_zoom,
                "left": float(crop_left),
                "top": float(crop_top),
                "width": float(crop_width),
                "height": float(crop_height),
            }
            selection_image = source_image.crop(
                point_selection_view_bounds
            ).resize(image.size, Image.Resampling.LANCZOS)

            if plot_type == "Line":
                line_seed_point = st.session_state.selected_line_seed_point
                selected_markers = (
                    [line_seed_point] if line_seed_point is not None else []
                )
            else:
                selected_markers = st.session_state.selected_scatter_points
            draw_selected_points_on_view(
                selection_image,
                selected_markers,
                point_selection_view_bounds,
            )
            selection_canvas_mode = (
                "line" if plot_type == "Line" else "scatter"
            )
            selection_canvas_key = "data_points_" + str(
                abs(
                    hash(
                        (
                            image_id,
                            point_selection_view_bounds,
                            st.session_state.point_selection_canvas_revision,
                            selection_canvas_mode,
                        )
                    )
                )
            )
            with st.container(key="point_selection_canvas"):
                get_point_selection_wheel_zoom_component()(
                    key=wheel_key,
                    data={
                        "imageWidth": source_image.width,
                        "imageHeight": source_image.height,
                        "view": current_view,
                    },
                    default={"view": default_view},
                    on_view_change=lambda: None,
                    height=1,
                )
                st.caption(
                    f"Zoom: {scatter_zoom:.1f}x. Scroll over the chart to "
                    "zoom around the pointer. Zooming large images may take "
                    "a moment."
                )
                scatter_canvas = display_point_canvas(
                    selection_image,
                    selection_canvas_key,
                )
            visible_points = get_canvas_points(
                scatter_canvas,
                image.width,
                image.height,
            )
            for point in visible_points:
                image_point = selection_canvas_point_to_image(
                    point,
                    image.size,
                    point_selection_view_bounds,
                )
                if plot_type == "Line":
                    st.session_state.selected_line_seed_point = image_point
                elif image_point not in st.session_state.selected_scatter_points:
                    st.session_state.selected_scatter_points.append(image_point)

            if plot_type == "Line":
                line_seed_point = st.session_state.selected_line_seed_point
                if line_seed_point is None:
                    st.caption("No line selected yet.")
                else:
                    st.caption(
                        "Line seed selected at pixel "
                        f"({line_seed_point[0]}, {line_seed_point[1]})."
                    )
                clear_label = "Clear selected line"
                clear_key = "clear_selected_line"
            else:
                st.caption(
                    "Selected points across zoom views: "
                    f"{len(st.session_state.selected_scatter_points)}"
                )
                clear_label = "Clear selected points"
                clear_key = "clear_scatter_points"

            if st.button(clear_label, key=clear_key):
                if plot_type == "Line":
                    st.session_state.selected_line_seed_point = None
                else:
                    st.session_state.selected_scatter_points = []
                st.session_state.point_selection_canvas_revision += 1
                st.rerun()

        st.subheader("Review dataset")
        if st.button(
            "Review dataset before adding",
            key="review_dataset",
            disabled=plot_type is None,
        ):
            current_dataset = st.session_state.current_dataset
            if current_dataset is None:
                readiness_issues = []
                if bounds is None:
                    readiness_issues.append(
                        "Draw graph bounds around the plot area."
                    )
                if (
                    calibration_method == "Automatic OCR"
                    and axis_ocr_result is None
                ):
                    readiness_issues.append(
                        ocr_error
                        or "Run OCR to detect the axis values."
                    )
                if calibration_error:
                    readiness_issues.append(calibration_error)
                elif x_calibration is None or y_calibration is None:
                    readiness_issues.append(
                        "Complete valid X- and Y-axis calibration."
                    )
                if (
                    plot_type == "Bar"
                    and y_scale == "Logarithmic"
                    and bar_baseline <= 0
                ):
                    readiness_issues.append(
                        "Enter a positive baseline for a logarithmic Y axis."
                    )
                if not dataset_name.strip():
                    readiness_issues.append("Enter a dataset name.")

                calibration_ready = (
                    bounds is not None
                    and not calibration_error
                    and x_calibration is not None
                    and y_calibration is not None
                    and not (
                        calibration_method == "Automatic OCR"
                        and axis_ocr_result is None
                    )
                    and not (
                        plot_type == "Bar"
                        and y_scale == "Logarithmic"
                        and bar_baseline <= 0
                    )
                )
                if plot_type == "Scatter" and bounds is not None:
                    selected_points = (
                        st.session_state.selected_scatter_points
                    )
                    in_bounds_points = [
                        point
                        for point in selected_points
                        if (
                            bounds[0] <= point[0] <= bounds[2]
                            and bounds[1] <= point[1] <= bounds[3]
                        )
                    ]
                    if not in_bounds_points:
                        if selected_points:
                            readiness_issues.append(
                                "All selected Scatter points are outside the "
                                "graph bounds. Select at least one point "
                                "inside them."
                            )
                        else:
                            readiness_issues.append(
                                "Select at least one Scatter point in the "
                                "Axis calibration tab."
                            )
                elif plot_type == "Line":
                    seed_point = st.session_state.selected_line_seed_point
                    if seed_point is None:
                        readiness_issues.append(
                            "Choose the line color, then click a point on the "
                            "line in the Axis calibration tab."
                        )
                    elif bounds is not None and not (
                        bounds[0] <= seed_point[0] <= bounds[2]
                        and bounds[1] <= seed_point[1] <= bounds[3]
                    ):
                        readiness_issues.append(
                            "The selected line point is outside the graph "
                            "bounds. Click the line inside the bounds."
                        )
                    elif bounds is not None:
                        line_mask = create_connected_color_mask(
                            source_image,
                            bounds,
                            selected_color,
                            tolerance,
                            seed_point,
                        )
                        if not np.any(line_mask):
                            readiness_issues.append(
                                "No pixels near the selected point match the "
                                "chosen line color and tolerance. Sample the "
                                "line color again or increase the color "
                                "matching tolerance."
                            )
                elif plot_type == "Bar" and bounds is not None:
                    bar_mask = create_color_mask(
                        source_image,
                        bounds,
                        selected_color,
                        tolerance,
                    )
                    if not np.any(bar_mask):
                        readiness_issues.append(
                            "No pixels inside the graph bounds match the "
                            "selected data color and tolerance."
                        )
                    elif calibration_ready:
                        bar_dataset = extract_dataset(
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
                            color_mask=bar_mask,
                        )
                        if bar_dataset.empty:
                            readiness_issues.append(
                                "Matching pixels were found, but no bar met "
                                "the minimum point/bar area. Lower that "
                                "threshold or check the selected color."
                            )

                if readiness_issues:
                    st.error("Dataset isn't ready to review:")
                    st.markdown(
                        "\n".join(
                            f"- {issue}" for issue in readiness_issues
                        )
                    )
                else:
                    st.error(
                        "No extracted dataset is available. Check the "
                        "extraction status in the Dataset + augmented graph "
                        "tab."
                    )
            else:
                st.session_state.pending_dataset = {
                    "name": current_dataset["name"],
                    "data": current_dataset["data"].copy(),
                    "color": current_dataset["color"],
                    "plot_type": current_dataset["plot_type"],
                    "x_significant_figures": current_dataset[
                        "x_significant_figures"
                    ],
                    "y_significant_figures": current_dataset[
                        "y_significant_figures"
                    ],
                }
                st.session_state.pending_dataset_name = current_dataset["name"]

        if plot_type is None:
            st.info(
                "Choose a plot type in Graph settings before reviewing "
                "the dataset."
            )

        pending_dataset = st.session_state.pending_dataset
        if pending_dataset is not None:
            pending_name = st.text_input(
                "Dataset name",
                key="pending_dataset_name",
            )
            pending_dataset["name"] = pending_name.strip()
            st.write(f"**Color used:** {pending_dataset['color']}")
            with st.expander("Dataset"):
                st.dataframe(
                    pending_dataset["data"],
                    use_container_width=True,
                )

            confirm_column, cancel_column = st.columns(2)
            with confirm_column:
                if st.button(
                    "Confirm and add",
                    key="confirm_dataset",
                    disabled=not pending_name.strip(),
                ):
                    add_saved_dataset(
                        pending_name.strip(),
                        pending_dataset["data"],
                        pending_dataset["color"],
                        pending_dataset["plot_type"],
                        pending_dataset["x_significant_figures"],
                        pending_dataset["y_significant_figures"],
                    )
                    st.session_state.pending_dataset = None
                    st.rerun()
            with cancel_column:
                if st.button("Cancel", key="cancel_dataset"):
                    st.session_state.pending_dataset = None
                    st.rerun()

    with dataset_tab:
        if dataset_tab.open:
            previous_tab_column, _, next_tab_column = st.columns([1, 12, 1])
            with previous_tab_column:
                st.button(
                    "←",
                    key="open_setup_tab",
                    help="Go to Axis calibration + graph bounds + color picker",
                    on_click=select_workspace_tab,
                    args=(setup_tab_label,),
                )
            with next_tab_column:
                st.button(
                    "→",
                    key="open_saved_datasets_tab",
                    help="Go to Saved datasets",
                    on_click=select_workspace_tab,
                    args=(saved_datasets_tab_label,),
                )
        current_dataset_ready = False
        if plot_type is None:
            st.info("Select a plot type in Graph settings to extract data.")
        elif bounds is None:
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
        elif (
            plot_type == "Line"
            and st.session_state.selected_line_seed_point is None
        ):
            st.info(
                "Choose the line color with the picker, then click the line "
                "in the Axis calibration tab."
            )
        elif (
            plot_type == "Line"
            and not (
                bounds[0]
                <= st.session_state.selected_line_seed_point[0]
                <= bounds[2]
                and bounds[1]
                <= st.session_state.selected_line_seed_point[1]
                <= bounds[3]
            )
        ):
            st.warning(
                "Select a point on the line inside the graph bounds."
            )
        elif not dataset_name.strip():
            st.error("Enter a name for the dataset.")
        else:
            if plot_type == "Scatter":
                dataset, outside_bounds = extract_selected_scatter_points(
                    st.session_state.selected_scatter_points,
                    bounds,
                    x_calibration,
                    y_calibration,
                    x_axis_label,
                    y_axis_label,
                )
                if outside_bounds:
                    st.warning(
                        f"Ignored {outside_bounds} selected point(s) outside "
                        "the graph bounds."
                    )
            else:
                if plot_type == "Line":
                    color_mask = create_connected_color_mask(
                        source_image,
                        bounds,
                        selected_color,
                        tolerance,
                        st.session_state.selected_line_seed_point,
                    )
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

            if dataset.empty:
                if plot_type == "Scatter":
                    st.info(
                        "Select one or more points inside the graph bounds "
                        "to create the Scatter dataset."
                    )
                elif plot_type == "Line":
                    st.warning(
                        "No connected pixels matched the selected line and "
                        "data color. Check the color picker and tolerance, "
                        "then click the line again."
                    )
                else:
                    st.warning(
                        "No matching data pixels found inside the selected bounds."
                    )
            else:
                st.session_state.current_dataset = {
                    "name": dataset_name.strip(),
                    "data": dataset.copy(),
                    "color": selected_color,
                    "plot_type": plot_type,
                    "x_significant_figures": int(x_significant_figures),
                    "y_significant_figures": int(y_significant_figures),
                }
                current_dataset_ready = True
                st.caption(f"Data points: {len(dataset)}")
                st.subheader("Interactive graph of extracted data")
                st.caption("Hover over a point to see its X and Y values.")
                graph_datasets = list(st.session_state.saved_datasets)
                if not any(
                    saved_dataset["data"].equals(dataset)
                    and saved_dataset["color"] == selected_color
                    and saved_dataset.get("plot_type", plot_type) == plot_type
                    for saved_dataset in graph_datasets
                ):
                    graph_datasets.append(st.session_state.current_dataset)
                display_interactive_data_graph(
                    graph_datasets,
                    plot_type,
                    x_scale,
                    y_scale,
                    dataset.columns[0],
                    dataset.columns[1],
                )

        if not current_dataset_ready:
            st.session_state.current_dataset = None

    with saved_datasets_tab:
        if saved_datasets_tab.open:
            previous_tab_column, _ = st.columns([1, 12])
            with previous_tab_column:
                st.button(
                    "←",
                    key="open_augmented_tab",
                    help="Go to Dataset + augmented graph",
                    on_click=select_workspace_tab,
                    args=(dataset_tab_label,),
                )
        if st.session_state.saved_datasets:
            st.subheader("Saved datasets")
            st.button(
                "Clear saved datasets",
                key="clear_saved_datasets_tab",
                on_click=clear_saved_datasets,
            )
            display_datasets(st.session_state.saved_datasets)
        else:
            st.info(
                "No datasets have been added yet. Review and confirm a "
                "dataset to add it here."
            )
else:
    st.session_state.current_dataset = None

if uploaded_file is None and st.session_state.saved_datasets:
    st.subheader("Saved datasets")
    if st.button("Clear saved datasets"):
        clear_saved_datasets()
    else:
        display_datasets(st.session_state.saved_datasets)