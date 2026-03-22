from fastapi import FastAPI, File, UploadFile
import numpy as np
from PIL import Image
import joblib
import io

app = FastAPI()

# Load model
model = joblib.load("model/letters_classifying.pkl")

# Mapping
mapping = {
    '1': 'A', '2': 'B', '3': 'C', '4': 'D', '5': 'E', '6': 'F', '7': 'G',
    '8': 'H', '9': 'I', '10': 'J', '11': 'K', '12': 'L', '13': 'M',
    '14': 'N', '15': 'O', '16': 'P', '17': 'Q', '18': 'R',
    '19': 'S', '20': 'T', '21': 'U', '22': 'V', '23': 'W',
    '24': 'X', '25': 'Y', '26': 'Z'
}


@app.get("/")
def home():
    return {"message": "Letter Recognition API is running"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # Read image
    contents = await file.read()
    img = Image.open(io.BytesIO(contents)).convert("L")

    # Preprocess
    img = img.resize((28, 28))
    img_array = np.array(img)

    # Optional (use if needed)
    # img_array = 255 - img_array

    # Normalize
    img_array = img_array.astype(np.float32) / 255.0

    # Flatten
    img_flat = img_array.reshape(1, -1)

    # Predict
    prediction = model.predict(img_flat)[0]

    # Map to letter
    letter = mapping[str(prediction)]

    return {
        "prediction_number": int(prediction),
        "prediction_letter": letter
    }