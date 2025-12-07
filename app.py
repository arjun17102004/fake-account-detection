# app.py
import os
from flask import Flask, render_template, request, redirect, url_for, flash
from src.data_generator import generate_synthetic_accounts
from src.train_rf import train_and_save
from src.inference import predict

app = Flask(__name__)
app.secret_key = "replace-with-a-random-secret"  # for flash messages

@app.route("/", methods=["GET","POST"])
def index():
    if request.method == "POST":
        try:
            sample = {
                "followers_count": int(request.form.get("followers_count", 0)),
                "following_count": int(request.form.get("following_count", 0)),
                "account_age_days": int(request.form.get("account_age_days", 0)),
                "avg_posts_per_day": float(request.form.get("avg_posts_per_day", 0.0)),
                "avg_likes": float(request.form.get("avg_likes", 0.0)),
                "bio_length": int(request.form.get("bio_length", 0)),
                "has_profile_pic": int(request.form.get("has_profile_pic", 0)),
                "interactions_per_post": float(request.form.get("interactions_per_post", 0.0)),
                "follower_following_ratio": float(request.form.get("follower_following_ratio", 0.0)),
                "spam_words_count": int(request.form.get("spam_words_count", 0))
            }
        except ValueError:
            flash("Invalid input types — please fill numbers correctly.", "danger")
            return redirect(url_for("index"))

        try:
            pred, prob = predict(sample)
        except Exception as e:
            flash(str(e), "danger")
            return redirect(url_for("index"))

        label = "Fake" if pred==1 else "Real"
        prob_pct = round(prob*100, 2)
        return render_template("result.html", sample=sample, label=label, prob=prob_pct)

    return render_template("index.html")

@app.route("/generate")
def generate():
    generate_synthetic_accounts(n=3000, out_path="data/synthetic_accounts.csv")
    flash("Generated synthetic_accounts.csv", "success")
    return redirect(url_for("index"))

@app.route("/train")
def train():
    train_and_save(data_path="data/synthetic_accounts.csv",
                   model_path="models/rf_model.joblib",
                   scaler_path="models/scaler.joblib",
                   outputs_dir="outputs")
    flash("Random Forest model trained and saved", "success")
    return redirect(url_for("index"))

if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    os.makedirs("models", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)
    app.run(debug=True)
