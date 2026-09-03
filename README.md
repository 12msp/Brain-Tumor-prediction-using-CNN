# Brain Tumor Classification Using Deep Learning

## Project Overview

This project is a deep learning-based Brain Tumor Classification system that classifies MRI images into four categories:

* Glioma
* Meningioma
* No Tumor
* Pituitary Tumor

## Technologies Used

* Python
* TensorFlow
* Keras
* OpenCV
* NumPy
* Streamlit

## Model Workflow

MRI Image → Image Preprocessing → CNN Model → Prediction → Tumor Classification

## Preprocessing

* Images resized to 128 × 128
* Pixel values normalized between 0 and 1
* Images converted into the required input format
* Batch dimension added before prediction

## Application

The Streamlit application allows users to upload an MRI image and predicts the corresponding brain tumor category along with prediction confidence.

## Disclaimer

This project is developed for educational purposes and should not be used as a substitute for professional medical diagnosis.
