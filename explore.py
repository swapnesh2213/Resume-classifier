import pandas as pd

df = pd.read_csv("data/Resume.csv")
df = df[["Resume_str", "Category"]]

print("Shape:", df.shape)
print("\nMissing values:\n", df.isna().sum())
print("\nDuplicate resumes:", df.duplicated(subset="Resume_str").sum())
print("\nNumber of categories:", df["Category"].nunique())
print("\nResumes per category:\n", df["Category"].value_counts())

df["words"] = df["Resume_str"].str.split().str.len()
print("\nWords per resume:\n", df["words"].describe())

print("\nSample resume:\n", df["Resume_str"][0][:600])