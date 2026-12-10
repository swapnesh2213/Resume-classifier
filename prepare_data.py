import pandas as pd
from utils import clean_text

df = pd.read_csv("data/Resume.csv")[["Resume_str", "Category"]]
print("Before:", df.shape)

# remove empty rows and duplicate resumes
df = df.dropna().drop_duplicates(subset="Resume_str")
print("After removing missing/duplicates:", df.shape)

# clean the text
df["clean"] = df["Resume_str"].apply(clean_text)

# drop resumes that are almost empty after cleaning
df = df[df["clean"].str.split().str.len() > 20]
print("After removing very short resumes:", df.shape)

print("\nBEFORE:\n", df["Resume_str"].iloc[0][:300])
print("\nAFTER:\n", df["clean"].iloc[0][:300])

# save the cleaned data for the next step
df[["clean", "Category"]].to_csv("data/clean_resumes.csv", index=False)
print("\nSaved data/clean_resumes.csv")