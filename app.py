import html
import streamlit as st


def upload_file():
    return st.file_uploader(
        "Upload an image",
        type=["gif", "tif", "tiff", "jpg", "jpeg", "png", "webp"],
    )


def display_image(uploaded_file, x_axis_label, y_axis_label):
    if uploaded_file is None:
        return

    y_column, image_column = st.columns([1, 15], vertical_alignment="center")

    with y_column:
        st.markdown(
            f"<div style='white-space: nowrap; transform: rotate(-90deg); "
            f"text-align: center;'>{html.escape(y_axis_label)}</div>",
            unsafe_allow_html=True,
        )

    with image_column:
        st.image(uploaded_file)
        st.markdown(
            f"<div style='text-align: center;'>{html.escape(x_axis_label)}</div>",
            unsafe_allow_html=True,
        )


uploaded_file = upload_file()
if uploaded_file is not None:
    st.success(f"Uploaded: {uploaded_file.name}")
    st.subheader("Axis labels")
    x_axis_label = st.text_input("X-axis label", value="X-axis")
    y_axis_label = st.text_input("Y-axis label", value="Y-axis")
    display_image(uploaded_file, x_axis_label, y_axis_label)