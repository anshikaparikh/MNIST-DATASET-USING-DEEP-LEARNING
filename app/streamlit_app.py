import streamlit as st
from streamlit_drawable_canvas import st_canvas
from PIL import Image
import numpy as np
import io
import os
import sys
from src.predict import load_cnn, load_ann, predict_cnn, predict_ann

st.set_page_config(page_title='Digit Draw & Recognize', layout='centered')


st.title('Draw a digit (0-9)')
st.write('Use the drawing canvas below and click `Predict`')


canvas_result = st_canvas(
fill_color="rgba(0,0,0,0)", # transparent
stroke_width=12,
stroke_color="#000000",
background_color="#FFFFFF",
height=280,
width=280,
drawing_mode='freedraw',
key='canvas',
)


col1, col2 = st.columns(2)
with col1:
    model_type = st.selectbox('Model', ['CNN (recommended)', 'ANN (baseline)'])
with col2:
    predict_btn = st.button('Predict')


# Load models once
@st.cache_resource
def get_models():
    cnn = None
    ann = None
    try:
        cnn = load_cnn('models/cnn_model.h5')
    except Exception as e:
        st.warning('CNN model not found. Train and save models to models/cnn_model.h5')
    try:
        ann = load_ann('models/ann_model.h5')
    except Exception as e:
        st.warning('ANN model not found. Train and save models to models/ann_model.h5')
    return cnn, ann


cnn_model, ann_model = get_models()


if predict_btn:
    if canvas_result.image_data is None:
        st.error('Please draw a digit first!')
else:
# convert numpy RGBA image to PIL
    im = Image.fromarray(canvas_result.image_data.astype('uint8'), 'RGBA')
# convert to RGB then preprocess
    im = im.convert('RGB')


if model_type.startswith('CNN'):
    if cnn_model is None:
        st.error('CNN model not loaded. Train it first.')
    else:
        pred, conf = predict_cnn(cnn_model, im)
        st.success(f'Predicted: {pred} (confidence: {conf:.2%})')
        st.image(im.resize((140,140)))
else:
    if ann_model is None:
        st.error('ANN model not loaded. Train it first.')
    else:
        pred, conf = predict_ann(ann_model, im)
        st.success(f'Predicted: {pred} (confidence: {conf:.2%})')
        st.image(im.resize((140,140)))


st.markdown('---')
st.write('Notes: For best results, draw a single digit centered in the canvas. Use the `stroke_width` control for thicker strokes.')