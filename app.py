import streamlit as st
import numpy as np
import cv2
import tensorflow as tf
from PIL import Image


# Load trained model
model = tf.keras.models.load_model("brain_tumor_model.keras")


# Class names
class_names = {

    0: "Glioma",
    1: "Meningioma",
    2:"No tumor",
    3:"Pituitary"
}
# Page configuration
st.set_page_config(
    page_title="Brain Tumor Classification",
    page_icon="🧠",
    layout="centered"
)

st.title("🧠 Brain Tumor Classification")
st.write("Upload an MRI image to predict the brain tumor type.")

uploaded_file = st.file_uploader(
    "Upload MRI Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    # Open image
    image = Image.open(uploaded_file).convert("RGB")

    # Create two columns
    col1, col2 = st.columns(2)

    # ---------------- LEFT: IMAGE ----------------
    with col1:

        st.image(
            image,
            caption="Uploaded MRI Image",
            width=250
        )

    # ---------------- PREPROCESSING ----------------
    img = np.array(image)

    img = cv2.resize(img, (128, 128))

    img = img.astype("float32")

    img = img / 255.0

    img = np.expand_dims(img, axis=0)

    # ---------------- RIGHT: PREDICTION ----------------
    with col2:

        st.subheader("🔍 Prediction")

        if st.button("Predict", use_container_width=True):

            prediction = model.predict(img)

            predicted_class = np.argmax(prediction, axis=1)[0]

            confidence = np.max(prediction) * 100

            st.success(
                f"Prediction: {class_names[predicted_class]}"
            )

            st.info(
                f"Confidence: {confidence:.2f}%"
            )