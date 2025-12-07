# src/preprocess.py
import pandas as pd
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib

FEATURES = [
    'followers_count','following_count','account_age_days',
    'avg_posts_per_day','avg_likes','bio_length','has_profile_pic',
    'interactions_per_post','follower_following_ratio','spam_words_count'
]

def load_dataset(path="data/synthetic_accounts.csv"):
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found. Generate dataset first.")
    return pd.read_csv(path)

def prepare_X_y(df):
    X = df[FEATURES].copy()
    y = df['is_fake'].astype(int).copy()
    return X, y

def split_and_scale(df_path="data/synthetic_accounts.csv",
                    test_size=0.2, random_state=42,
                    scaler_path="models/scaler.joblib"):
    df = load_dataset(df_path)
    X, y = prepare_X_y(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, stratify=y, test_size=test_size, random_state=random_state
    )
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    os.makedirs(os.path.dirname(scaler_path), exist_ok=True)
    joblib.dump(scaler, scaler_path)
    return X_train_s, X_test_s, y_train, y_test, scaler

if __name__ == "__main__":
    # quick test
    df = load_dataset("data/synthetic_accounts.csv")
    X, y = prepare_X_y(df)
    print("Loaded dataset, shape:", df.shape)
