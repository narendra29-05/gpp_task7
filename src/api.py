from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import torch.nn.functional as F
import os

app = FastAPI(title="Sentiment Analysis API")

# Define the request body schema
class SentimentRequest(BaseModel):
    text: str

# Global variables for the model and tokenizer
model = None
tokenizer = None
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

@app.on_event("startup")
def load_model():
    """Load model artifacts on startup to save time per request."""
    global model, tokenizer
    model_path = "model_output"
    
    if not os.path.exists(os.path.join(model_path, "config.json")):
        raise RuntimeError("Model files not found! Run scripts/train.py first.")
    
    print(f"Loading model from {model_path} on {device}...")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path).to(device)
    model.eval() # Set to evaluation mode
    print("✅ Model loaded successfully!")

@app.get("/health")
def health_check():
    return {"status": "ok"}

@app.post("/predict")
async def predict(request: SentimentRequest):
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty")

    try:
        # 1. Tokenize the input text
        inputs = tokenizer(
            request.text, 
            return_tensors="pt", 
            truncation=True, 
            max_length=512
        ).to(device)
        
        # 2. Get model prediction
        with torch.no_grad(): # Disable gradient calculation for faster inference
            outputs = model(**inputs)
            # Use softmax to get probabilities
            probabilities = F.softmax(outputs.logits, dim=-1)
            confidence, predicted_class = torch.max(probabilities, dim=-1)

        # 3. Mapping: 0 -> negative, 1 -> positive
        sentiment_label = "positive" if predicted_class.item() == 1 else "negative"
        
        return {
            "sentiment": sentiment_label,
            "confidence": float(confidence.item())
        }
    except Exception as e:
        print(f"❌ Prediction Error: {e}") # This prints the REAL error in your API terminal
        raise HTTPException(status_code=500, detail=str(e))
if __name__ == "__main__":
    import uvicorn
    import sys

    print("--- Starting Sentiment Analysis API ---")
    
    # Check if the model exists before starting
    if not os.path.exists("model_output/config.json"):
        print("❌ ERROR: Model artifacts not found in 'model_output/'.")
        print("Please run 'python scripts/train.py' first!")
        sys.exit(1)

    try:
        # We use 'app' (the FastAPI instance) and point it to this file
        uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
    except Exception as e:
        print(f"❌ ERROR: The server failed to start: {e}")