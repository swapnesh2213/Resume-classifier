# Resume Role Fit Analyzer

A web app that reads a resume, predicts which job category it fits, and shows which key terms for a target role the resume already uses or is missing.

**Live demo:** https://resume-classifier-wp5j.onrender.com
(Hosted on a free plan, so the first load after a period of inactivity can take up to a minute.)

## Features

- Paste resume text or upload a PDF or TXT file
- Predicts the top 3 job categories out of 24
- Role fit analysis: pick a target role and see the model match, a key-term coverage score, the role terms your resume already uses, and common terms it lacks
- Highlights the most distinctive terms in your own resume
- Feedback buttons that collect corrected labels for future retraining

## How it works

1. Resume text is cleaned (lowercased, links, emails and symbols removed).
2. It is converted to TF-IDF features (unigrams and bigrams).
3. A linear classifier trained on labeled resumes predicts the category.
4. For role fit, each category has a profile of its most distinctive terms (terms more common in that role than across all roles). The resume is compared against that profile.

## Results

Trained on the Kaggle "Resume Dataset" (2,484 resumes, 24 categories). The best model was a Linear SVM, with about **68% accuracy** on a held-out 20% test set. Random guessing would score about 4%. Categories with distinctive vocabulary (designer, aviation, construction, HR, IT) score well, while overlapping ones (consultant, sales, business development) are harder.

## Tech stack

Python, scikit-learn, Flask, pypdf, gunicorn, deployed on Render.

## Run locally

```bash
git clone https://github.com/swapnesh2213/Resume-classifier.git
cd Resume-classifier
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Then open http://127.0.0.1:5001.

To retrain, download the dataset into a `data/` folder as `Resume.csv`, then run:

```bash
python prepare_data.py
python train.py
```

## Limitations

- The dataset is small and uses a fairly uniform resume style, so unusual formats and roles outside the 24 categories may be misclassified.
- "Missing terms" are patterns from the training data, not real job requirements. Add a keyword to a resume only if it truthfully describes your experience.
- Predictions are suggestions, not hiring decisions.
- Feedback collected on the free host is not permanent, because the server disk resets on restart.

## Privacy

Resumes are processed on the server. Nothing is stored unless you submit feedback, which saves only cleaned text without emails, links or numbers (names may remain).
