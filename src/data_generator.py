# src/data_generator.py
import numpy as np
import pandas as pd
import os

def generate_synthetic_accounts(n=3000, seed=42, out_path="data/synthetic_accounts.csv"):
    np.random.seed(seed)
    rows = []
    for _ in range(n):
        is_fake = np.random.rand() < 0.18  # ~18% fake
        if is_fake:
            followers = int(np.random.exponential(scale=50))
            following = int(np.random.uniform(200, 4000))
            account_age = int(np.random.exponential(scale=90))
            posts_per_day = round(np.random.uniform(0, 5),3)
            avg_likes = round(np.random.exponential(scale=1.5),3)
            bio_len = int(np.random.choice([0, 10, 20]))
            has_pic = int(np.random.choice([0,1], p=[0.75,0.25]))
            spam = int(np.random.poisson(2))
        else:
            followers = int(max(1, np.random.normal(loc=2000, scale=900)))
            following = int(max(1, np.random.normal(loc=600, scale=400)))
            account_age = int(max(1, np.random.normal(loc=1200, scale=500)))
            posts_per_day = round(np.random.uniform(0, 2),3)
            avg_likes = round(max(0.1, np.random.normal(loc=45, scale=25)),3)
            bio_len = int(np.random.randint(20, 250))
            has_pic = int(np.random.choice([0,1], p=[0.05,0.95]))
            spam = int(np.random.poisson(0.1))
        ffr = followers / (following + 1)
        interactions = round(avg_likes * np.random.uniform(0.5, 1.5),3)

        rows.append({
            "followers_count": followers,
            "following_count": following,
            "account_age_days": account_age,
            "avg_posts_per_day": posts_per_day,
            "avg_likes": avg_likes,
            "bio_length": bio_len,
            "has_profile_pic": has_pic,
            "interactions_per_post": interactions,
            "follower_following_ratio": round(ffr,3),
            "spam_words_count": spam,
            "is_fake": int(is_fake)
        })

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Synthetic dataset written to: {out_path} (n={n})")
    return df

if __name__ == "__main__":
    generate_synthetic_accounts()
