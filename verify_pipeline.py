import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.pipeline import pipeline

def test_pipeline():
    print("Testing Pipeline...")
    
    reviews = [
        {
            "review_id": "1", 
            "review_text": "This product is amazing! I love it. Best purchase ever.", 
            "total_votes": 50, 
            "helpful_votes": 45
        },
        {
            "review_id": "2", 
            "review_text": "It's okay. Not great but does the job.", 
            "total_votes": 10, 
            "helpful_votes": 2
        },
        {
            "review_id": "3", 
            "review_text": "Terrible quality. Do not buy. Waste of money.", 
            "total_votes": 20, 
            "helpful_votes": 15
        },
        {
            "review_id": "4", 
            "review_text": "asdf jkl qoieurop", # Gibberish
            "total_votes": 0, 
            "helpful_votes": 0
        }
    ]
    
    try:
        ranked = pipeline.rank_reviews(reviews)
        print("\nRanking Results:")
        for r in ranked:
            print(f"Rank: {r.get('ranking_score', 0):.4f} | Text: {r['review_text'][:50]}...")
            
        print("\nPipeline Test Passed.")
    except Exception as e:
        print(f"Pipeline Test Failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_pipeline()
