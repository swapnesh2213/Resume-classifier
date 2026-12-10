import joblib
from sklearn.calibration import CalibratedClassifierCV
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

# 1. Load the cleaned data
df = pd.read_csv("data/clean_resumes.csv").dropna()
import os
if os.path.exists("data/feedback.csv"):
    fb = pd.read_csv("data/feedback.csv")[["clean", "Category"]].dropna()
    df = pd.concat([df, fb], ignore_index=True)
    print("Added", len(fb), "feedback resumes")
X, y = df["clean"], df["Category"]

# 2. Split: 80% for training, 20% for testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
print("Training resumes:", len(X_train), "| Test resumes:", len(X_test))


# 3. A pipeline = TF-IDF + a classifier, packaged together
def make_model(classifier):
    return Pipeline([
        ("tfidf", TfidfVectorizer(stop_words="english", ngram_range=(1, 2),
                                  min_df=2, sublinear_tf=True)),
        ("clf", classifier),
    ])


models = {
    "Naive Bayes": MultinomialNB(),
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "Linear SVM": LinearSVC(class_weight="balanced"),
}

# 4. Train each model and compare accuracy on the test set
best_name, best_model, best_acc = None, None, 0
for name, clf in models.items():
    model = make_model(clf)
    model.fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test))
    print(f"{name:20s} accuracy: {acc:.3f}")
    if acc > best_acc:
        best_name, best_model, best_acc = name, model, acc

# 5. Detailed report for the best model
print(f"\nBest model: {best_name} ({best_acc:.3f})\n")
print(classification_report(y_test, best_model.predict(X_test), zero_division=0))

# 6. Retrain on ALL data and save for the website
best_model.fit(X, y)
joblib.dump(best_model, "model.joblib")
print("Saved model.joblib")
import numpy as np
X_all = best_model.named_steps["tfidf"].transform(X)
profiles = {
    c: np.asarray(X_all[(y == c).values].mean(axis=0)).ravel().astype("float32")
    for c in best_model.named_steps["clf"].classes_
}
joblib.dump(profiles, "profiles.joblib")
print("Saved profiles.joblib")