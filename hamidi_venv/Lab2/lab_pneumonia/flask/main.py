from flask import Flask, render_template, request
from keras.models import load_model
from PIL import Image
import numpy as np
from util import classify

app = Flask(__name__)

# Load model once (faster)
model = load_model('./model/pneumonia_classifier.h5')

# Load class names
with open('./model/labels.txt', 'r') as f:
    class_names = [line.strip().split(" ")[1] for line in f.readlines()]

@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    score = None
    image_path = None

    if request.method == "POST":
        if "image" not in request.files:
            return render_template("index.html", error="No file uploaded.")

        file = request.files["image"]
        if file.filename == "":
            return render_template("index.html", error="No selected file.")

        # Save file temporarily
        image = Image.open(file).convert("RGB")
        image_path = "static/uploaded_image.png"
        image.save(image_path)

        # Run prediction
        class_name, conf_score = classify(image, model, class_names)
        result = class_name
        score = round(conf_score * 100, 2)

    return render_template("index.html", result=result, score=score, image_path=image_path)

if __name__ == "__main__":
    app.run(debug=True)
