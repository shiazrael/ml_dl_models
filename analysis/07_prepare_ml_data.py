import io
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_DIR))

from security.decryption import load_private_dataframe
from security.encryption import DATASET_DIR, load_cipher


# Preserve the original model features and productivity target.
features = [
    "Daily_Phone_Hours",
    "Social_Media_Hours",
    "Sleep_Hours",
    "Stress_Level",
]
target = "Work_Productivity_Score"

df = load_private_dataframe().drop_duplicates().copy()
required = features + [target]
missing = set(required) - set(df.columns)
if missing:
    raise SystemExit(f"Private dataset is missing required columns: {sorted(missing)}")

for column in required:
    df[column] = pd.to_numeric(df[column], errors="coerce")

# Match the original cleaning ranges and exclude incomplete rows from training.
valid_ranges = {
    "Daily_Phone_Hours": (0, 24),
    "Social_Media_Hours": (0, 24),
    "Sleep_Hours": (0, 24),
    "Stress_Level": (0, 10),
    "Work_Productivity_Score": (1, 10),
}
for column, (low, high) in valid_ranges.items():
    df.loc[(df[column] < low) | (df[column] > high), column] = float("nan")

ml_df = df[required].dropna().copy()
if len(ml_df) < 5:
    raise SystemExit("At least five complete daily records are needed for an 80/20 split.")

X_train, X_test, y_train, y_test = train_test_split(
    ml_df[features],
    ml_df[target],
    test_size=0.20,
    random_state=42,
)
train_data = X_train.copy()
train_data[target] = y_train
test_data = X_test.copy()
test_data[target] = y_test

cipher = load_cipher()
DATASET_DIR.mkdir(parents=True, exist_ok=True)
(DATASET_DIR / "ml_training_data.enc").write_bytes(
    cipher.encrypt(train_data.to_csv(index=False).encode("utf-8"))
)
(DATASET_DIR / "ml_testing_data.enc").write_bytes(
    cipher.encrypt(test_data.to_csv(index=False).encode("utf-8"))
)

print("\nMACHINE LEARNING DATA PREPARATION COMPLETE")
print("Private daily records available:", len(ml_df))
print("Training records:", len(X_train))
print("Testing records:", len(X_test))
print("Input variables:", features)
print("Target variable:", target)
print("Encrypted training and testing files saved successfully.")
