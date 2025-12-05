MNIST Digit Recognition – Streamlit + CNN/ANN
This project allows users to draw a digit (0–9) in a Streamlit UI and get predictions from either a CNN model or an ANN model trained on the MNIST dataset.

Features:

Draw digits using an interactive canvas (streamlit-drawable-canvas)

Predict using two models:

CNN model (best accuracy)

ANN baseline model

Preprocessing pipeline that converts sketches to MNIST-style 28×28 grayscale

Training scripts for both ANN and CNN

Easy UI built with Streamlit

Project Structure:

streamlit_app.py – UI + prediction workflow (uses canvas)

predict.py – Loads models and performs predictions

train_cnn.py – Trains and saves CNN model

train_ann.py – Trains and saves ANN model

utils.py – Image preprocessing helpers

models/ – Stores cnn_model.h5 and ann_model.h5 (generated after training)

How It Works:

User draws a digit in the 280×280 canvas.

Image is processed and converted to MNIST format.

Model predicts digit + confidence score.

Installation:

Install dependencies
pip install -r requirements.txt

Train models (optional if models already exist)
python train_cnn.py
python train_ann.py

Ensure model files exist:
models/cnn_model.h5
models/ann_model.h5

Running the App:
streamlit run streamlit_app.py

Training Details:

CNN model uses Conv2D, MaxPooling, Dense, Dropout layers

ANN model uses Dense layers with dropout

Both trained on the MNIST dataset

Accuracy printed after training

Tech Stack:
Python
TensorFlow / Keras
Streamlit
PIL / Numpy

Notes:

Draw a bold, centered digit for best accuracy

Canvas image is inverted to match MNIST black-background format
