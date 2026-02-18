import subprocess
import time
import requests
import json
import sys
import os

def run_demo():
    print("🚀 Starting Inference API server...")
    
    # Start uvicorn in background
    process = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app.inference_api:app", "--host", "127.0.0.1", "--port", "8001"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=r"d:\Soham_1\ecommerce_review_ranker",
        env={**os.environ}
    )
    
    print("⏳ Waiting for server to startup (max 60s)...")
    
    server_ready = False
    for i in range(12):
        try:
            r = requests.get("http://127.0.0.1:8001/health", timeout=2)
            if r.status_code == 200:
                print("✅ Server is ready!")
                server_ready = True
                break
        except:
            pass
        time.sleep(5)
        print(f"   ... waiting {5 * (i+1)}s")
        
        # Check if process died
        if process.poll() is not None:
             print("❌ Server process died prematurely.")
             stdout, stderr = process.communicate()
             print("STDOUT:", stdout.decode())
             print("STDERR:", stderr.decode())
             return

    if not server_ready:
        print("❌ Server failed to start in time.")
        process.terminate()
        stdout, stderr = process.communicate()
        print("STDOUT:", stdout.decode())
        print("STDERR:", stderr.decode())
        return

    # Sample Data
    payload = [
        {
            "review_id": "r1", "product_id": "p1",
            "review_text": "Absolutely fantastic! The build quality is premium and it works perfectly out of the box. Highly recommended for anyone looking for a durable solution.",
            "total_votes": 50, "helpful_votes": 45
        },
        {
            "review_id": "r2", "product_id": "p1",
            "review_text": "It's okay. I expected better but it does the job.",
            "total_votes": 10, "helpful_votes": 2
        },
        {
            "review_id": "r3", "product_id": "p1", 
            "review_text": "DO NOT BUY! Total waste of money. It broke in two days and customer service is non-existent.",
            "total_votes": 100, "helpful_votes": 80
        },
         {
            "review_id": "r4", "product_id": "p1", 
            "review_text": "fsdf sdfsdf werwer",
            "total_votes": 0, "helpful_votes": 0
        }
    ]
    
    print("\n📤 Sending 4 reviews for ranking...")
    try:
        response = requests.post("http://127.0.0.1:8001/rank_reviews", json=payload, timeout=10)
        if response.status_code == 200:
            results = response.json()['ranked_reviews']
            print("\n" + "="*80)
            print(f"{'Rank':<5} | {'Score':<8} | {'Review Text (Preview)':<55}")
            print("-" * 80)
            for i, r in enumerate(results):
                score = r.get('ranking_score', 0)
                text = r['review_text']
                # clean newlines
                text = text.replace('\n', ' ')
                preview = (text[:52] + '...') if len(text) > 52 else text
                print(f"{i+1:<5} | {score:.4f}   | {preview}")
            print("="*80)
        else:
            print(f"❌ Error: {response.text}")
    except Exception as e:
        print(f"❌ Connection failed: {e}")
    finally:
        print("\n🛑 Stopping server...")
        try:
            process.terminate()
            process.wait(timeout=2)
        except:
             process.kill()

if __name__ == "__main__":
    run_demo()
