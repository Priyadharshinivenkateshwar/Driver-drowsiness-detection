import streamlit as st
import numpy as np
import tensorflow as tf
import cv2
import pandas as pd
from tensorflow.keras.models import load_model
from PIL import Image
import matplotlib.pyplot as plt

# Page Configuration

st.set_page_config(page_title="Driver Drowsiness Detection", page_icon="🚗")

st.title("🚗 Driver Drowsiness Detection System")
st.write("Upload a driver image to detect fatigue level using Deep Learning.")

# Load Model

@st.cache_resource
def load_drowsiness_model():
    return load_model("Models/mobilenet_drowsiness.keras")

model = load_drowsiness_model()

IMG_SIZE = (224,224)

class_names = ['Closed','Open','no_yawn','yawn']

# Fatigue Stage Classification

def fatigue_stage(pred_probs):

    pred_class = np.argmax(pred_probs)

    if pred_class == 1 or pred_class == 2:
        return "Alert 🟢"

    elif pred_class == 3:
        return "Mild Fatigue 🟡"

    else:
        return "Severe Fatigue 🔴"

# Image Preprocessing

def preprocess_image(image):

    img = np.array(image)

    img = cv2.resize(img, IMG_SIZE)

    img = img / 255.0

    img = np.expand_dims(img, axis=0)

    return img

# Image Upload

uploaded_file = st.file_uploader(
    "Upload Driver Image",
    type=["jpg","jpeg","png"]
)

# Prediction Section

if uploaded_file is not None:

    image = Image.open(uploaded_file)

    st.image(image, caption="Uploaded Image", use_container_width=True)

    processed_img = preprocess_image(image)

    prediction = model.predict(processed_img, verbose=0)[0]

    predicted_class = class_names[np.argmax(prediction)]

    fatigue = fatigue_stage(prediction)

    confidence = np.max(prediction) * 100

  
    st.subheader("Prediction Result")

    st.write("**Eye/Mouth State:**", predicted_class)

    st.write("**Driver Fatigue Level:**", fatigue)

    st.write(f"**Model Confidence:** {confidence:.2f}%")

    
    st.subheader("Prediction Probabilities")

    fig, ax = plt.subplots(figsize=(8,5))

    bars = ax.bar(class_names, prediction, color=['red','green','blue','orange'])

    ax.set_ylabel("Probability")
    ax.set_title("Model Confidence")
    ax.set_ylim(0,1)

    # show values above bars
    for bar, prob in zip(bars, prediction):
        ax.text(bar.get_x() + bar.get_width()/2, prob + 0.02,
                f"{prob:.2f}", ha='center')

    st.pyplot(fig)

    # Probability Table

    probs_df = pd.DataFrame({
        "Class": class_names,
        "Probability (%)": np.round(prediction*100,2)
    })

    st.subheader("Detailed Prediction")

    st.dataframe(probs_df)