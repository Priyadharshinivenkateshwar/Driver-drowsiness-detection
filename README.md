# Driver Drowsiness Detection using Deep Learning

## Project Overview
This project detects driver drowsiness using deep learning and computer vision.  
The system analyzes facial indicators such as **eye closure and yawning** to determine the driver's fatigue level.

The model classifies images into four states:
- Closed
- Open
- No Yawn
- Yawn

These predictions are converted into three fatigue stages:
- **Alert**
- **Mild Fatigue**
- **Severe Fatigue**

## Technologies Used
- Python
- TensorFlow / Keras
- Convolutional Neural Networks (CNN)
- MobileNetV2 (Transfer Learning)
- OpenCV
- Streamlit

## Project Files
- `driver_drowsiness.ipynb` – Model training and analysis
- `app.py` – Streamlit web application
- `Models/` – Saved trained models
- `Datasets/` – Image dataset
- `confusion_matrix.png` – Model evaluation
- `fatigue_progression.png` – Fatigue progression curve

## Output
- Model prediction for driver state
- Fatigue level detection
- Confusion matrix
- Fatigue progression curve
