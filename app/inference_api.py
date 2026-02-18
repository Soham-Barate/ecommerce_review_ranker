from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional
import pandas as pd
import sys
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.pipeline import pipeline

app = FastAPI(
    title="Ecommerce Review Ranker API",
    description="Production-grade API for ranking product reviews using Pairwise LTR.",
    version="1.0.0"
)

# Input Schema
class ReviewInput(BaseModel):
    review_id: str
    review_text: str
    product_id: str
    user_id: Optional[str] = None
    rating: Optional[int] = None
    helpful_votes: Optional[int] = 0
    total_votes: Optional[int] = 0
    review_date: Optional[str] = None

class RankingResponse(BaseModel):
    ranked_reviews: List[dict]

@app.on_event("startup")
async def load_model():
    """Load model on startup."""
    try:
        pipeline.load_artifacts()
    except Exception as e:
        print(f"Failed to load model artifacts: {e}")
        # In production, we might want to crash if model fails to load
        pass

@app.get("/health")
def health_check():
    return {"status": "healthy", "model_loaded": pipeline.is_loaded}

@app.post("/rank_reviews", response_model=RankingResponse)
async def rank_reviews(reviews: List[ReviewInput]):
    """
    Ranks a list of reviews for a product.
    """
    if not reviews:
        raise HTTPException(status_code=400, detail="Review list cannot be empty")
        
    try:
        # Convert Pydantic models to dicts
        reviews_data = [r.dict() for r in reviews]
        
        # Run pipeline
        ranked_results = pipeline.rank_reviews(reviews_data)
        
        return {"ranked_reviews": ranked_results}
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
