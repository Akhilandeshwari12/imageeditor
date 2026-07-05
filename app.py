import streamlit as st
import cv2
import numpy as np
from PIL import Image

st.set_page_config(page_title="Photo Editor", page_icon="🖼️", layout="wide")

st.title("🖼️ Photo Editor using OpenCV and Streamlit")
st.write("Upload an image, edit it using sliders and filters, then download it.")

# ---------- Functions ----------

def adjust_brightness_contrast(image, brightness, contrast):
    return cv2.convertScaleAbs(image, alpha=contrast, beta=brightness)


def apply_warm_filter(image):
    warm_image = image.copy()

    # Increase red and yellow tones
    warm_image[:, :, 2] = cv2.add(warm_image[:, :, 2], 25)  # Red
    warm_image[:, :, 1] = cv2.add(warm_image[:, :, 1], 10)  # Green

    return warm_image


def apply_sharpen(image):
    kernel = np.array([
        [0, -1, 0],
        [-1, 5, -1],
        [0, -1, 0]
    ])

    return cv2.filter2D(image, -1, kernel)


def portrait_background_blur(image):
    height, width = image.shape[:2]

    # Creates an elliptical foreground area in the center
    mask = np.zeros((height, width), dtype=np.uint8)

    center = (width // 2, height // 2)
    axes = (width // 4, height // 2)

    cv2.ellipse(mask, center, axes, 0, 0, 360, 255, -1)

    blurred = cv2.GaussianBlur(image, (31, 31), 0)

    result = image.copy()
    result[mask == 0] = blurred[mask == 0]

    return result


def cartoon_effect(image):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    gray = cv2.medianBlur(gray, 5)

    edges = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY,
        9,
        9
    )

    color = cv2.bilateralFilter(image, 9, 250, 250)
    cartoon = cv2.bitwise_and(color, color, mask=edges)

    return cartoon


def sketch_effect(image):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    inverted = 255 - gray
    blurred = cv2.GaussianBlur(inverted, (21, 21), 0)
    inverted_blur = 255 - blurred

    sketch = cv2.divide(gray, inverted_blur, scale=256.0)

    return sketch


# ---------- Upload Image ----------

uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")
    image = np.array(image)

    st.sidebar.header("Image Controls")

    # Resize controls
    st.sidebar.subheader("Resize Image")

    width = st.sidebar.slider(
        "Width",
        min_value=100,
        max_value=1500,
        value=image.shape[1]
    )

    height = st.sidebar.slider(
        "Height",
        min_value=100,
        max_value=1500,
        value=image.shape[0]
    )

    edited_image = cv2.resize(image, (width, height))

    # Brightness and contrast
    st.sidebar.subheader("Brightness and Contrast")

    brightness = st.sidebar.slider(
        "Brightness",
        min_value=-100,
        max_value=100,
        value=0
    )

    contrast = st.sidebar.slider(
        "Contrast",
        min_value=0.5,
        max_value=3.0,
        value=1.0,
        step=0.1
    )

    edited_image = adjust_brightness_contrast(
        edited_image,
        brightness,
        contrast
    )

    # Filters
    st.sidebar.subheader("Filters")

    grayscale = st.sidebar.checkbox("Convert to Grayscale")

    blur_value = st.sidebar.slider(
        "Blur Intensity",
        min_value=0,
        max_value=25,
        value=0,
        step=1
    )

    warm_filter = st.sidebar.checkbox("Apply Warm Filter")
    portrait_blur = st.sidebar.checkbox("Portrait Background Blur")
    sharpen = st.sidebar.checkbox("Sharpen Image")

    # Extra features
    st.sidebar.subheader("Extra Features")

    edge_detection = st.sidebar.checkbox("Edge Detection")
    cartoon = st.sidebar.checkbox("Cartoon Effect")
    sketch = st.sidebar.checkbox("Sketch Effect")

    rotation = st.sidebar.slider(
        "Rotate Image",
        min_value=0,
        max_value=360,
        value=0
    )

    # ---------- Apply Effects ----------

    if grayscale:
        edited_image = cv2.cvtColor(edited_image, cv2.COLOR_RGB2GRAY)

    if blur_value > 0:
        if blur_value % 2 == 0:
            blur_value += 1

        edited_image = cv2.GaussianBlur(
            edited_image,
            (blur_value, blur_value),
            0
        )

    # Convert grayscale back to RGB before color filters
    if len(edited_image.shape) == 2:
        edited_image = cv2.cvtColor(
            edited_image,
            cv2.COLOR_GRAY2RGB
        )

    if warm_filter:
        edited_image = apply_warm_filter(edited_image)

    if portrait_blur:
        edited_image = portrait_background_blur(edited_image)

    if sharpen:
        edited_image = apply_sharpen(edited_image)

    if edge_detection:
        gray = cv2.cvtColor(edited_image, cv2.COLOR_RGB2GRAY)
        edited_image = cv2.Canny(gray, 100, 200)

    if cartoon:
        edited_image = cartoon_effect(edited_image)

    if sketch:
        edited_image = sketch_effect(edited_image)

    # Rotation
    if rotation > 0:
        h, w = edited_image.shape[:2]
        center = (w // 2, h // 2)

        matrix = cv2.getRotationMatrix2D(center, rotation, 1.0)

        edited_image = cv2.warpAffine(
            edited_image,
            matrix,
            (w, h)
        )

    # ---------- Display Images ----------

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Original Image")
        st.image(image, use_container_width=True)

    with col2:
        st.subheader("Edited Image")
        st.image(edited_image, use_container_width=True)

    # ---------- Download Image ----------

    if len(edited_image.shape) == 2:
        edited_image_bgr = cv2.cvtColor(
            edited_image,
            cv2.COLOR_GRAY2BGR
        )
    else:
        edited_image_bgr = cv2.cvtColor(
            edited_image,
            cv2.COLOR_RGB2BGR
        )

    success, buffer = cv2.imencode(".png", edited_image_bgr)

    if success:
        st.download_button(
            label="⬇️ Download Edited Image",
            data=buffer.tobytes(),
            file_name="edited_image.png",
            mime="image/png"
        )

else:
    st.info("Please upload an image to start editing.")