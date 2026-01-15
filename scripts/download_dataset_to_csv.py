import os
import pandas as pd
from datasets import load_dataset

# Base paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "dataset")
os.makedirs(DATA_DIR, exist_ok=True)

CSV_PATH = os.path.join(DATA_DIR, "data.csv")

print("Downloading CNN/DailyMail dataset (subset)...")

# Load a subset of the training split (e.g. first 5000 examples)
ds = load_dataset("cnn_dailymail", "3.0.0", split="train[:5000]")

# ds has columns: "article", "highlights", ...
print(ds)

# Convert to pandas DataFrame with columns: text + headline
df = pd.DataFrame({
    "text": ds["article"],
    "headline": ds["highlights"]
})

print("Number of rows:", len(df))
print("Saving to:", CSV_PATH)
df.to_csv(CSV_PATH, index=False)

print("✅ Done. data.csv created.")
