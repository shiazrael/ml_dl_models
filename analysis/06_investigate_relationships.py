import io
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent.parent / "results" / ".mplconfig"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_DIR))
from security.decryption import decrypt_dataset

decrypted_data = decrypt_dataset()
if decrypted_data is None:
    raise SystemExit("Unable to load encrypted private data. Relationship analysis stopped.")
df = pd.read_csv(io.BytesIO(decrypted_data))
relationship_df = df[["Daily_Phone_Hours", "Stress_Level"]].apply(
    pd.to_numeric, errors="coerce"
).dropna()
if len(relationship_df) < 2:
    raise SystemExit("At least two complete daily rows are required for this analysis.")

correlation = relationship_df["Daily_Phone_Hours"].corr(relationship_df["Stress_Level"])
print("\nPHONE USAGE AND STRESS CORRELATION")
print("Daily records:", len(relationship_df))
print("Pearson correlation:", round(correlation, 4))
relationship_df["Phone_Usage_Group"] = pd.cut(relationship_df["Daily_Phone_Hours"], bins=6)
print("\nAVERAGE STRESS BY PHONE-USAGE RANGE")
print(relationship_df.groupby("Phone_Usage_Group", observed=True)["Stress_Level"].agg(["count", "mean"]).round(2))

RESULTS_DIR = PROJECT_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
fig, axis = plt.subplots(figsize=(8, 5.5))
axis.scatter(relationship_df["Daily_Phone_Hours"], relationship_df["Stress_Level"],
             alpha=0.75, s=55, color="#1f77b4", label="Daily record")
if relationship_df["Daily_Phone_Hours"].nunique() > 1:
    slope, intercept = np.polyfit(relationship_df["Daily_Phone_Hours"], relationship_df["Stress_Level"], 1)
    x = np.linspace(relationship_df["Daily_Phone_Hours"].min(), relationship_df["Daily_Phone_Hours"].max(), 100)
    axis.plot(x, slope * x + intercept, color="#d62728", linewidth=2, label="Linear trend")
axis.set_title("Daily phone usage and stress")
axis.set_xlabel("Phone usage (hours per day)")
axis.set_ylabel("Stress score (1–10)")
axis.grid(True, linestyle="--", alpha=0.3)
axis.legend()
fig.tight_layout()
fig.savefig(RESULTS_DIR / "phone_usage_vs_stress.png", dpi=240)
plt.close(fig)
print("Scatterplot saved under results/.")
