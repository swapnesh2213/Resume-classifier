import csv
import os
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request
from pypdf import PdfReader

from utils import clean_text

app = Flask(__name__)
model = joblib.load("model.joblib")
tfidf = model.named_steps["tfidf"]
clf = model.named_steps["clf"]
classes = [str(c) for c in clf.classes_]
terms = tfidf.get_feature_names_out()

FEEDBACK_FILE = "data/feedback.csv"

# Role profiles saved by train.py
profiles = joblib.load("profiles.joblib")
overall = np.mean([profiles[c] for c in classes], axis=0)

def get_scores(X):
    if hasattr(clf, "predict_proba"):
        return clf.predict_proba(X)[0]
    d = clf.decision_function(X)[0]  # e.g. LinearSVC: convert scores to percentages
    e = np.exp(d - d.max())
    return e / e.sum()


def pick(order, keep, n):
    out = []
    for i in order:
        if keep(i):
            out.append(str(terms[i]))
            if len(out) == n:
                break
    return out


def analyze(text, target=None):
    X = tfidf.transform([clean_text(text)])
    scores = get_scores(X)
    ranked = np.argsort(scores)[::-1]
    predictions = [
        {"category": classes[i], "score": round(float(scores[i]) * 100, 1)}
        for i in ranked[:3]
    ]

    if target not in classes:
        target = predictions[0]["category"]

    resume_vec = X.toarray()[0]
    in_resume = resume_vec > 0

    # terms that are distinctive for the target role (more common there than elsewhere)
    lift = profiles[target] - overall
    order = lift.argsort()[::-1]

    coverage = round(100 * in_resume[order[:30]].mean())
    strengths = pick(order, lambda i: in_resume[i], 8)
    gaps = pick(order, lambda i: not in_resume[i], 10)

    # most distinctive terms of this resume itself
    keywords = pick(resume_vec.argsort()[::-1], lambda i: resume_vec[i] > 0, 10)

    return {
        "predictions": predictions,
        "target": target,
        "target_score": round(float(scores[classes.index(target)]) * 100, 1),
        "coverage": coverage,
        "strengths": strengths,
        "gaps": gaps,
        "keywords": keywords,
        "clean_text": clean_text(text),
    }


@app.route("/")
def home():
    return render_template("index.html", categories=classes)


@app.route("/predict", methods=["POST"])
def predict():
    text = request.form.get("text", "").strip()
    target = request.form.get("target", "")
    file = request.files.get("file")

    if file and file.filename:
        if file.filename.lower().endswith(".pdf"):
            reader = PdfReader(file)
            text = "\n".join(page.extract_text() or "" for page in reader.pages)
        else:
            text = file.read().decode("utf-8", errors="ignore")

    if len(text.split()) < 20:
        return jsonify({"error": "Please provide a longer resume (at least 20 words)."}), 400

    return jsonify(analyze(text, target))


@app.route("/feedback", methods=["POST"])
def feedback():
    data = request.get_json(force=True)
    text = clean_text(data.get("text", ""))
    correct = data.get("correct")
    if correct not in classes or len(text.split()) < 20:
        return jsonify({"error": "Invalid feedback."}), 400
    os.makedirs("data", exist_ok=True)
    is_new = not os.path.exists(FEEDBACK_FILE)
    with open(FEEDBACK_FILE, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if is_new:
            writer.writerow(["clean", "Category", "predicted", "timestamp"])
        writer.writerow([text, correct, data.get("predicted", ""),
                         datetime.now().isoformat(timespec="seconds")])
    return jsonify({"ok": True})


if __name__ == "__main__":
    app.run(port=5001, debug=False)