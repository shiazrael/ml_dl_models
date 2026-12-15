import io
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent.parent / "results" / ".mplconfig"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_DIR))
from security.decryption import decrypt_dataset

decrypted_data = decrypt_dataset()
if decrypted_data is None:
    raise SystemExit("Unable to load encrypted private data. Correlation analysis stopped.")
df = pd.read_csv(io.BytesIO(decrypted_data))
columns = [
    "Daily_Phone_Hours", "Social_Media_Hours", "Sleep_Hours",
    "Stress_Level", "Work_Productivity_Score",
]
analysis_df = df[columns].apply(pd.to_numeric, errors="coerce")
correlation_matrix = analysis_df.corr(method="pearson")
print("\nCORRELATION MATRIX")
print(correlation_matrix.round(3))

RESULTS_DIR = PROJECT_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
correlation_matrix.to_csv(RESULTS_DIR / "correlation_matrix.csv")
fig, axis = plt.subplots(figsize=(9, 7))
image = axis.imshow(correlation_matrix, cmap="coolwarm", vmin=-1, vmax=1)
fig.colorbar(image, ax=axis, label="Pearson correlation")
axis.set_xticks(range(len(columns)), columns, rotation=35, ha="right")
axis.set_yticks(range(len(columns)), columns)
axis.set_title("Correlation between phone use, sleep, stress and productivity")
for row in range(len(columns)):
    for col in range(len(columns)):
        value = correlation_matrix.iloc[row, col]
        axis.text(col, row, "N/A" if pd.isna(value) else f"{value:.2f}",
                  ha="center", va="center", color="black")
fig.tight_layout()
fig.savefig(RESULTS_DIR / "correlation_heatmap.png", dpi=240)
plt.close(fig)
print("Correlation matrix and graph saved under results/.")
