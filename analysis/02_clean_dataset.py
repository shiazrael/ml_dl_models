import io
import sys
from pathlib import Path

import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_DIR))
from security.decryption import decrypt_dataset
from security.encryption import DATASET_DIR, load_cipher

decrypted_data = decrypt_dataset()
if decrypted_data is None:
    raise SystemExit("Unable to load encrypted private data. Cleaning stopped.")
df = pd.read_csv(io.BytesIO(decrypted_data))
cleaning_log = []
duplicates = int(df.duplicated().sum())
df = df.drop_duplicates().copy()
cleaning_log.append(f"Exact duplicate daily rows removed: {duplicates}")

valid_ranges = {
    "Daily_Phone_Hours": (0, 24),
    "Social_Media_Hours": (0, 24),
    "Sleep_Hours": (0, 24),
    "Stress_Level": (0, 10),
    "Work_Productivity_Score": (1, 10),
}
for column, (low, high) in valid_ranges.items():
    values = pd.to_numeric(df[column], errors="coerce")
    invalid = values.notna() & ((values < low) | (values > high))
    count = int(invalid.sum())
    df.loc[invalid, column] = float("nan")
    cleaning_log.append(f"{column}: {count} out-of-range values set to missing")

cipher = load_cipher()
DATASET_DIR.mkdir(parents=True, exist_ok=True)
(DATASET_DIR / "cleaned_private_dataset.enc").write_bytes(
    cipher.encrypt(df.to_csv(index=False).encode("utf-8"))
)
print("\nPRIVATE DATASET CLEANING COMPLETE")
for entry in cleaning_log:
    print("-", entry)
print("Clean daily rows:", len(df))
print("Encrypted cleaned dataset saved successfully.")
