from fastapi import FastAPI, Form
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from fastapi.requests import Request
import joblib
import numpy as np

app = FastAPI()

model = joblib.load("model/student_model.pkl")

@app.get("/")
def home():
    return {"message": "Student Performance Prediction API"}

@app.post("/predict")
def predict(hours_studied: float, attendance: float, previous_score: float):
    data = np.array([[hours_studied, attendance, previous_score]])
    prediction = model.predict(data)
    return {"predicted_final_score": round(prediction[0], 2)}


app = FastAPI()
templates = Jinja2Templates(directory="templates")

model = joblib.load("model/student_model.pkl")

@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/predict-ui", response_class=HTMLResponse)
def predict_ui(
    request: Request,
    hours: float = Form(...),
    attendance: float = Form(...),
    previous: float = Form(...)
):
    data = np.array([[hours, attendance, previous]])
    prediction = model.predict(data)[0]

    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "result": round(prediction, 2)
        }
    )
