import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
import os

# Paths
MODEL_PATH = "../models/plant_disease_model.h5"
DATA_DIR = "../data/train"

# Load the model
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model(MODEL_PATH)
    return model

model = load_model()

# Get class names
class_names = sorted(os.listdir(DATA_DIR))

# App title
st.title("🌿 Plant Disease Detection App")
st.write("Upload a leaf image to predict the type of disease (if any).")

# File uploader
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Display image
    st.image(uploaded_file, caption="Uploaded Image", use_container_width=True)
    st.write("")

    # Preprocess the image
    img = image.load_img(uploaded_file, target_size=(128, 128))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0

    # Prediction
    prediction = model.predict(img_array)
    predicted_class = class_names[np.argmax(prediction)]
    confidence = np.max(prediction)

    # Display result
    st.success(f"✅ Predicted: **{predicted_class}**")
    st.write(f"Confidence: {confidence * 100:.2f}%")
