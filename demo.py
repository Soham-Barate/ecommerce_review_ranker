import subprocess
import time
import requests
import json
import sys
import os

def run_demo():
    print("🚀 Starting Inference API server...")
    # Start uvicorn in background
    # Ensure usage of the current python executable
    process = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app.inference_api:app", "--host", "127.0.0.1", "--port", "8001"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=r"d:\Soham_1\ecommerce_review_ranker",
        env={**os.environ}
    )
    
    print("⏳ Waiting for server to startup (25s)...")
    time.sleep(25)
    
    # Sample Data
    # We mix different quality reviews to see how the ranker handles them
    payload = [
        {
            "review_id": "r1",
            "product_id": "p1",
            "review_text": "Absolutely fantastic! The build quality is premium and it works perfectly out of the box. Highly recommended for anyone looking for a durable solution.",
            "total_votes": 50,
            "helpful_votes": 45,
            "note": "High quality positive"
        },
        {
            "review_id": "r2", 
            "product_id": "p1",
            "review_text": "It's okay. I expected better but it does the job.",
            "total_votes": 10,
            "helpful_votes": 2,
             "note": "Mediocre neutral"
        },
        {
            "review_id": "r3",
            "product_id": "p1", 
            "review_text": "DO NOT BUY! Total waste of money. It broke in two days and customer service is non-existent.",
            "total_votes": 100,
            "helpful_votes": 80,
             "note": "High quality negative (warning)"
        },
         {
            "review_id": "r4",
            "product_id": "p1", 
            "review_text": "fsdf sdfsdf werwer",
            "total_votes": 0,
            "helpful_votes": 0,
             "note": "Gibberish"
        }
    ]
    
    print("\n📤 Sending 4 reviews for ranking...")
    try:
        response = requests.post("http://127.0.0.1:8001/rank_reviews", json=payload, timeout=5)
        if response.status_code == 200:
            results = response.json()['ranked_reviews']
            print("\n✅ Ranking Results (Sorted by Relevance):")
            print("="*80)
            print(f"{'Rank':<5} | {'Score':<8} | {'Review Preview':<50}")
            print("-" * 80)
            for i, r in enumerate(results):
                score = r.get('ranking_score', 0)
                text = r['review_text']
                preview = (text[:47] + '...') if len(text) > 47 else text
                print(f"{i+1:<5} | {score:.4f}   | {preview}")
            print("="*80)
        else:
            print(f"❌ Error: {response.text}")
    except Exception as e:
        print(f"❌ Connection failed: {e}")
        # Print stderr if failed
        outs, errs = process.communicate(timeout=1)
        print("Server Stderr:", errs.decode())
    finally:
        print("\n🛑 Stopping server...")
        process.terminate()

if __name__ == "__main__":
    run_demo()
