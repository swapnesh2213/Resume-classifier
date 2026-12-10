import re


def clean_text(text):
    text = str(text).lower()                        # lowercase everything
    text = re.sub(r"http\S+|www\.\S+", " ", text)   # remove links
    text = re.sub(r"\S+@\S+", " ", text)            # remove emails
    text = re.sub(r"[^a-z\s]", " ", text)           # keep only letters
    text = re.sub(r"\s+", " ", text).strip()        # collapse extra spaces
    return text