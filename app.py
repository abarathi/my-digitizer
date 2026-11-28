import html
import re

import cv2
import numpy as np
import pandas as pd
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


def scale_value(fraction, minimum, maximum, scale):
    if scale == "Logarithmic":
        return float(np.exp(np.log(minimum) + fraction * (np.log(maximum) - np.log(minimum))))
    return float(minimum + fraction * (maximum - minimum))


def get_plot_bounds(canvas_result, image_width, image_height):
    canvas_data = getattr(canvas_result, "json_data", None)
    if not canvas_data:
        return None

    rectangles = [
        item for item in canvas_data.get("objects", [])
        if item.get("type") == "rect"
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


def extract_dataset(
    image,
    bounds,
    plot_type,
    selected_color,
    tolerance,
    x_min,
    x_max,
    y_min,
    y_max,
    x_scale,
    y_scale,
    min_component_area,
    bar_baseline=None,
):
    x0, y0, x1, y1 = bounds
    rgb = np.asarray(image.convert("RGB"))
    region = rgb[y0:y1 + 1, x0:x1 + 1]

    color = np.array(
        [int(selected_color[i:i + 2], 16) for i in (1, 3, 5)],
        dtype=np.int16,
    )
    difference = region.astype(np.int16) - color
    mask = np.sqrt(np.sum(difference * difference, axis=2)) <= tolerance

    region_height, region_width = mask.shape

    def x_value(pixel_x):
        fraction = pixel_x / max(region_width - 1, 1)
        return scale_value(fraction, x_min, x_max, x_scale)

    def y_value(pixel_y):
        fraction = 1 - pixel_y / max(region_height - 1, 1)
        return scale_value(fraction, y_min, y_max, y_scale)

    points = []

    if plot_type == "Line":
        for local_x in range(region_width):
            matching_y = np.flatnonzero(mask[:, local_x])
            if matching_y.size:
                center_y = float(np.median(matching_y))
                points.append((x_value(local_x), y_value(center_y)))
    else:
        count, _, stats, centers = cv2.connectedComponentsWithStats(
            mask.astype(np.uint8),
            connectivity=8,
        )

        for component in range(1, count):
            area = int(stats[component, cv2.CC_STAT_AREA])
            if area < min_component_area:
                continue

            if plot_type == "Scatter":
                local_x, local_y = centers[component]
                points.append((x_value(local_x), y_value(local_y)))
            else:
                left = int(stats[component, cv2.CC_STAT_LEFT])
                top = int(stats[component, cv2.CC_STAT_TOP])
                width = int(stats[component, cv2.CC_STAT_WIDTH])
                bar_x = left + (width - 1) / 2
                bar_top = y_value(top)
                points.append((x_value(bar_x), bar_top - bar_baseline))

    x_column = x_label.strip() or "X"
    y_column = y_label.strip() or "Y"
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
            display_toolbar=True,
            key="plot_bounds",
        )
        st.markdown(
            f"<div style='text-align: center;'>{html.escape(x_axis_label)}</div>",
            unsafe_allow_html=True,
        )

    return canvas


uploaded_file = upload_file()

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    image.thumbnail((1200, 900))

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
    plot_type = st.selectbox("Plot type", ["Line", "Scatter", "Bar"])
    selected_color = st.color_picker("Select the data color", "#ff0000")
    tolerance = st.slider("Color matching tolerance", 0, 100, 20)
    min_component_area = st.slider(
        "Minimum point/bar size in pixels",
        min_value=1,
        max_value=100,
        value=3,
    )

    st.subheader("Axis calibration")
    x_range, y_range = st.columns(2)
    with x_range:
        x_min = st.number_input("X minimum", value=0.0)
        x_max = st.number_input("X maximum", value=10.0)
        x_scale = st.selectbox("X scale", ["Linear", "Logarithmic"])
    with y_range:
        y_min = st.number_input("Y minimum", value=0.0)
        y_max = st.number_input("Y maximum", value=10.0)
        y_scale = st.selectbox("Y scale", ["Linear", "Logarithmic"])

    bar_baseline = None
    if plot_type == "Bar":
        bar_baseline = st.number_input("Custom bar baseline (Y value)", value=0.0)
        st.caption("Bar values are calculated as the top value minus this baseline.")

    st.subheader("Mark the graph bounds")
    st.caption("Draw a rectangle around the plot area, excluding the surrounding labels and margins.")
    canvas = display_plot_canvas(image, x_axis_label, y_axis_label)
    bounds = get_plot_bounds(canvas, image.width, image.height)

    valid_ranges = x_min < x_max and y_min < y_max
    if x_scale == "Logarithmic":
        valid_ranges = valid_ranges and x_min > 0
    if y_scale == "Logarithmic":
        valid_ranges = valid_ranges and y_min > 0
    if plot_type == "Bar" and y_scale == "Logarithmic":
        valid_ranges = valid_ranges and bar_baseline > 0

    if not valid_ranges:
        st.error("Axis minimums must be below maximums; logarithmic ranges must be positive.")
    elif bounds is None:
        st.info("Draw a rectangle around the graph’s plot area to extract data.")
    elif not dataset_name.strip():
        st.error("Enter a name for the dataset.")
    else:
        dataset = extract_dataset(
            image=image,
            bounds=bounds,
            plot_type=plot_type,
            selected_color=selected_color,
            tolerance=tolerance,
            x_min=x_min,
            x_max=x_max,
            y_min=y_min,
            y_max=y_max,
            x_scale=x_scale,
            y_scale=y_scale,
            min_component_area=min_component_area,
            bar_baseline=bar_baseline,
        )

        if dataset.empty:
            st.warning("No matching data pixels found inside the selected bounds.")
        else:
            st.subheader(dataset_name)
            st.dataframe(dataset, use_container_width=True)

            safe_name = re.sub(r"[^A-Za-z0-9_-]+", "_", dataset_name).strip("_")
            safe_name = safe_name or "dataset"
            st.download_button(
                "Download dataset as CSV",
                data=dataset.to_csv(index=False).encode("utf-8"),
                file_name=f"{safe_name}.csv",
                mime="text/csv",
            )