import io
import sys
from pathlib import Path

import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_DIR))
from security.decryption import decrypt_dataset

decrypted_data = decrypt_dataset()
if decrypted_data is None:
    raise SystemExit("Unable to load encrypted private data. Inspection stopped.")
df = pd.read_csv(io.BytesIO(decrypted_data))

print("\nPRIVATE DATASET OVERVIEW")
print("Number of daily records:", df.shape[0])
print("Number of columns:", df.shape[1])
print("\nCOLUMN INFORMATION")
print(df.info())
print("\nFIRST FIVE DAILY RECORDS")
print(df.head())
print("\nMISSING VALUES")
print(df.isnull().sum())
print("\nDUPLICATE RECORDS")
print("Duplicate rows:", df.duplicated().sum())
print("\nNUMERICAL SUMMARY")
print(df.describe().round(3))
