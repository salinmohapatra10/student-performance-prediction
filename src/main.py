"""FastAPI service for student performance predictions."""
from pathlib import Path
import joblib
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "student_model.joblib"

app = FastAPI(title="Student Performance Prediction API",
              version="1.0.0",
              description="Predicts an estimated final score from academic indicators.")
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_credentials=False,
    allow_methods=["*"], allow_headers=["*"]
)

bundle = None

class StudentInput(BaseModel):
    study_hours: float = Field(ge=0, le=24, description="Daily study hours")
    attendance: float = Field(ge=0, le=100)
    previous_score: float = Field(ge=0, le=100)
    assignments_completed: int = Field(ge=0, le=100)
    sleep_hours: float = Field(ge=0, le=24)

class PredictionOutput(BaseModel):
    predicted_score: float
    performance: str
    message: str

@app.on_event("startup")
def load_model():
    global bundle
    if MODEL_PATH.exists():
        bundle = joblib.load(MODEL_PATH)

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": bundle is not None}

@app.post("/predict", response_model=PredictionOutput)
def predict(student: StudentInput):
    if bundle is None:
        raise HTTPException(status_code=503,
                            detail="Model not found. Run: python -m src.train")
    values = student.model_dump()
    import pandas as pd
    score = float(bundle["model"].predict(pd.DataFrame([values]))[0])
    score = round(max(0.0, min(100.0, score)), 1)
    if score >= 75:
        category, message = "Excellent", "Strong performance predicted. Keep it up!"
    elif score >= 60:
        category, message = "Good", "Good progress. Consistent effort can improve results."
    elif score >= 40:
        category, message = "Needs improvement", "Consider a focused study and attendance plan."
    else:
        category, message = "At risk", "Additional academic support may be helpful."
    return PredictionOutput(predicted_score=score, performance=category, message=message)

# Serve the static frontend from the same FastAPI app.
app.mount("/", StaticFiles(directory=str(ROOT / "frontend"), html=True), name="frontend")
