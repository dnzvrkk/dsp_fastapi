from fastapi import FastAPI
from pydantic import BaseModel, Field
from transformers import pipeline
#fastapi initialization
app = FastAPI(title="MindMate Emotion API")
# Define candidate emotion labels
CANDIDATE_LABELS = [
    "joy",
    "sadness",
    "anger",
    "fear",
    "love",
    "surprise",
    "anxiety",
    "stress",
    "overwhelm",
    "loneliness",
    "guilt",
    "shame",
    "hope",
    "calm"
]
# Initialize the zero-shot classification pipeline with the specified model
classifier = pipeline(
    "zero-shot-classification",
    model="facebook/bart-large-mnli"
)
# Define request and response models for the API
class AnalyzeRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000)
# Define a model for individual emotion scores
class EmotionScore(BaseModel):
    label: str
    score: float
# Define the response model for the analyze endpoint
class AnalyzeResponse(BaseModel):
    primaryEmotion: str
    topEmotions: list[EmotionScore]
    modelVersion: str

@app.get("/")
def root():
    return {"message": "MindMate Zero-Shot Emotion API is running"}
# Define the /analyze endpoint to process incoming text and return emotion analysis results
@app.post("/analyze", response_model=AnalyzeResponse)
def analyze(request: AnalyzeRequest):
    result = classifier(
        request.text,
        candidate_labels=CANDIDATE_LABELS,
        multi_label=True,
        hypothesis_template="This text expresses {}."
    )
# Extract the top emotions based on a score threshold and prepare the response
    top_emotions = []
    for label, score in zip(result["labels"], result["scores"]):
        if score >= 0.30:
            top_emotions.append(
                EmotionScore(
                    label=label,
                    score=float(score)
                )
            )
# Ensure that at least one emotion is included in the response, even if all scores are below the threshold
    if not top_emotions:
        top_emotions.append(
            EmotionScore(
                label=result["labels"][0],
                score=float(result["scores"][0])
            )
        )
# Return the primary emotion (the one with the highest score) and the top emotions in the response
    return AnalyzeResponse(
        primaryEmotion=top_emotions[0].label,
        topEmotions=top_emotions[:3],
        modelVersion="facebook/bart-large-mnli"
    )

    # uvicorn main:app --reload --port 8000