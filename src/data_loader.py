import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta
from pathlib import Path
from src.config import RAW_DATA_DIR, RANDOM_SEED

try:
    from faker import Faker
except ImportError:
    print("Faker not found. Please install it using `pip install Faker`.")
    Faker = None

def generate_synthetic_data(n_samples: int = 2000, output_path: Path = None) -> pd.DataFrame:
    """
    Generates a synthetic ecommerce reviews dataset using Faker.
    
    Args:
        n_samples: Number of reviews to generate.
        output_path: Path to save the generated CSV.
        
    Returns:
        pd.DataFrame: Generated dataset.
    """
    if Faker is None:
        raise ImportError("Faker library is required to generate synthetic data.")

    fake = Faker()
    Faker.seed(RANDOM_SEED)
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    products = [fake.uuid4() for _ in range(n_samples // 10)] # Approx 10 reviews per product
    users = [fake.uuid4() for _ in range(n_samples // 5)]     # Approx 5 reviews per user

    data = []
    
    print(f"Generating {n_samples} synthetic reviews...")
    
    for _ in range(n_samples):
        # Weighted rating generation: More 4s and 5s (typical ecommerce skew)
        rating = np.random.choice([1, 2, 3, 4, 5], p=[0.1, 0.1, 0.15, 0.35, 0.3])
        
        # Helpfulness correlation with length and positivity (heuristic)
        is_detailed = random.random() > 0.7
        total_votes = int(np.random.exponential(scale=5))
        
        # Synthesize text based on rating
        if rating >= 4:
            sents = fake.paragraphs(nb=random.randint(2, 5)) if is_detailed else fake.sentences(nb=random.randint(1, 3))
            text = " ".join(sents)
            if random.random() > 0.5:
                text = "Great product! " + text
        elif rating <= 2:
            sents = fake.paragraphs(nb=random.randint(2, 5)) if is_detailed else fake.sentences(nb=random.randint(1, 3))
            text = " ".join(sents)
            if random.random() > 0.5:
                text = "Terrible. " + text
        else:
            text = " ".join(fake.sentences(nb=random.randint(1, 4)))

        # Gibberish injection (5% chance)
        if random.random() < 0.05:
            text = "".join(random.choices("abcdefghijklmnopqrstuvwxyz ", k=random.randint(10, 50)))

        # Helpfulness logic
        if is_detailed and len(text.split()) > 30:
            helpful_votes = int(total_votes * random.uniform(0.6, 0.9))
        else:
            helpful_votes = int(total_votes * random.uniform(0.0, 0.4))
            
        review_date = fake.date_between(start_date='-2y', end_date='today')

        data.append({
            "review_id": fake.uuid4(),
            "product_id": random.choice(products),
            "user_id": random.choice(users),
            "review_text": text,
            "rating": rating,
            "helpful_votes": helpful_votes,
            "total_votes": total_votes,
            "review_date": review_date
        })

    df = pd.DataFrame(data)
    
    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)
        print(f"Saved synthetic data to {output_path}")

    return df

if __name__ == "__main__":
    output_file = RAW_DATA_DIR / "reviews.csv"
    generate_synthetic_data(n_samples=5000, output_path=output_file)
