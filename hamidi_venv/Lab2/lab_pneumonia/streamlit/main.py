# https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia
#Un script python representant une application web car streamlit est une librairie pour creer des applications web en python
#permettant de creer des applications web interactives pour le machine learning et la data science de maniere simple et rapide.

import streamlit as st  
from keras.models import load_model
from PIL import Image
import numpy as np
from pathlib import Path

from util import classify, set_background

BASE_DIR = Path(__file__).resolve().parent
BG_PATH = BASE_DIR / "bgs" / "bg5.png"
MODEL_PATH = BASE_DIR / "model" / "pneumonia_classifier.h5"
LABELS_PATH = BASE_DIR / "model" / "labels.txt"

if BG_PATH.exists():
    set_background(str(BG_PATH))
else:
    st.warning(f"Background not found: {BG_PATH}")

# set title
st.title('Pneumonia classification')

# set header
st.header('Please upload a chest X-ray image')

# upload file
file = st.file_uploader('', type=['jpeg', 'jpg', 'png'])

# load classifier
if not MODEL_PATH.exists():
    st.error(f"Model file missing: {MODEL_PATH}")
    st.stop()
model = load_model(str(MODEL_PATH))

# load class names
if not LABELS_PATH.exists():
    st.error(f"Labels file missing: {LABELS_PATH}")
    st.stop()
with open(LABELS_PATH, 'r') as f:
    class_names = [a[:-1].split(' ')[1] for a in f.readlines()]

# display image
if file is not None:
    image = Image.open(file).convert('RGB')
    st.image(image, use_column_width=True)

    # classify image
    class_name, conf_score = classify(image, model, class_names)

    # write classification
    st.write("## {}".format(class_name))
    st.write("### score: {}%".format(int(conf_score * 1000) / 10))
