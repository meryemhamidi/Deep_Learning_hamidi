from fastapi import FastAPI, File, UploadFile, HTTPException, Request
from fastapi.responses import JSONResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from keras.models import load_model
from PIL import Image
import numpy as np
import uvicorn
import io

from util import classify

app = FastAPI(
    title="Pneumonia Classification API",
    description="Upload an X-ray image and receive a model prediction.",
    version="1.0.0"
)

# Templates and static files
templates = Jinja2Templates(directory="templates")
app.mount("/static", StaticFiles(directory="static"), name="static")

# Load model and labels
model = load_model('./model/pneumonia_classifier.h5')
with open('./model/labels.txt', 'r') as f:
    class_names = [line.strip().split(" ")[1] for line in f]

# Serve HTML interface
@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

# API endpoint
@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if file.content_type not in ["image/jpeg", "image/jpg", "image/png"]:
        raise HTTPException(status_code=400, detail="Invalid file type")
    
    contents = await file.read()
    try:
        image = Image.open(io.BytesIO(contents)).convert('RGB')
    except Exception:
        raise HTTPException(status_code=400, detail="Could not read image")

    class_name, conf_score = classify(image, model, class_names)
    response = {"class_name": class_name, "confidence": round(float(conf_score), 4)}
    return JSONResponse(content=response)

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
