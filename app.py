import streamlit as st


def upload_file():
    return st.file_uploader(
        "Upload an image",
        type=["gif", "tif", "tiff", "jpg", "jpeg", "png", "webp", "avif", "svg"],
    )

uploaded_file = upload_file()
if uploaded_file is not None:
    st.success(f"Uploaded: {uploaded_file.name}")

