#  Letter Recognition API (FastAPI + Docker)

##  Project Overview

This project is a Machine Learning API that recognizes handwritten letters (A–Z) from an input image.
The model is based on Logistic Regression and is deployed using FastAPI and Docker.

The system allows users to upload a grayscale image of a handwritten letter, and it returns the predicted letter.

---

##  Model Description

The model used in this project is a Logistic Regression classifier trained on a dataset of handwritten letters.

### Key characteristics:

* Input: 28×28 grayscale images
* Features: 784 pixels (flattened)
* Output: 26 classes (A–Z)
* Preprocessing:

  * Resize image to 28×28
  * Convert to grayscale
  * Normalize pixel values (0–1)
  * Flatten into a vector

Although Logistic Regression is a simple model, it performs well on structured datasets. However, its performance may decrease on external images due to variations in handwriting style, alignment, and lighting conditions.

---

##  API Description

The API is built using FastAPI and provides one main endpoint:

###  `POST /predict`

#### Description:

Accepts an image file and returns the predicted letter.

#### Input:

* File upload (PNG or JPG image)

#### Output (JSON):

```json
{
  "prediction_number": 1,
  "prediction_letter": "A"
}
```

---

##  How to Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/ajiniyazbazarbaev12-dotcom/letter-recognition-api.git letter_recognition
cd letter_recognition
```

### 2. Create virtual environment (optional but recommended)

```bash
python -m venv .venv
source .venv/bin/activate   # Linux / Mac
.venv\Scripts\activate      # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the API

```bash
uvicorn app.main:app --reload
```

### 5. Open in browser

```
http://127.0.0.1:8000/docs
```

You can test the API using the Swagger UI interface.

---

##  Docker Deployment

### 1. Build Docker image

```bash
docker build -t letter-api .
```

### 2. Run container

```bash
docker run -p 8000:8000 letter-api
```

### 3. Access API

```
http://localhost:8000/docs
```

---

##  Project Structure

```
letter_recognition/
│
├── app/
│   └── main.py
│
├── model/
│   └── model.pkl
│
├── Dockerfile
├── requirements.txt
├── README.md
└── .gitignore
```

---

##  Deployment

The model can be deployed on cloud platforms such as:

* DigitalOcean
* Render
* Railway

(Deployment link will be added here)

---

##  Conclusion

This project demonstrates a complete Machine Learning deployment pipeline, including:

* Model training
* API development with FastAPI
* Containerization using Docker
* Preparation for cloud deployment

It highlights how machine learning models can be integrated into real-world applications through APIs.
