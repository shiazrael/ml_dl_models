import io
import sys
from pathlib import Path

import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_DIR))
from security.decryption import decrypt_dataset

decrypted_data = decrypt_dataset()
if decrypted_data is None:
    raise SystemExit("Unable to load encrypted private data. EDA stopped.")
df = pd.read_csv(io.BytesIO(decrypted_data))

print("\nPRIVATE DAILY DATASET EXPLORATION")
print("Date range:", df["DATE"].min(), "to", df["DATE"].max())
print("Daily record count:", len(df))
numeric_columns = [
    "Daily_Phone_Hours", "Social_Media_Hours", "Sleep_Hours",
    "Stress_Level", "Work_Productivity_Score", "App_Log_Hours",
]
print("\nSUMMARY STATISTICS")
print(df[numeric_columns].describe().round(3))
print("\nSOURCE LABELS (preserved from input)")
if "Original_Data_Source" in df:
    print(df["Original_Data_Source"].value_counts(dropna=False).to_string())
