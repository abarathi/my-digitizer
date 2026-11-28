import streamlit as st


def upload_file():
    return st.file_uploader(
        "Upload an image",
        type=["gif", "tif", "tiff", "jpg", "jpeg", "png", "webp"],
    )

def display_image(uploaded_file):
    if uploaded_file is not None:
        st.image(uploaded_file, caption=uploaded_file.name)


uploaded_file = upload_file()
if uploaded_file is not None:
    st.success(f"Uploaded: {uploaded_file.name}")
    display_image(uploaded_file)
    st.subheader("Axis labels")
    x_axis_label = st.text_input("X-axis label", value="X-axis")
    y_axis_label = st.text_input("Y-axis label", value="Y-axis")