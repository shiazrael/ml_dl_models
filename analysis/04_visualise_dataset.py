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
    raise SystemExit("Unable to load encrypted private data. Visualisation stopped.")
df = pd.read_csv(io.BytesIO(decrypted_data))
RESULTS_DIR = PROJECT_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

plots = [
    ("Daily_Phone_Hours", "Daily phone usage", "Hours per day", "daily_phone_usage.png"),
    ("Social_Media_Hours", "Daily social-media usage", "Hours per day", "social_media_usage.png"),
    ("Sleep_Hours", "Daily sleep duration", "Hours", "sleep_hours.png"),
    ("Stress_Level", "Daily stress scores", "Score (1–10)", "stress_levels.png"),
    ("Work_Productivity_Score", "Daily productivity scores", "Score (1–10)", "productivity_scores.png"),
]
for column, title, xlabel, filename in plots:
    values = pd.to_numeric(df[column], errors="coerce").dropna()
    fig, axis = plt.subplots(figsize=(8, 4.8))
    if column == "Work_Productivity_Score":
        counts = values.value_counts().sort_index()
        axis.bar(counts.index, counts.values, color="#8e2030", edgecolor="white")
        axis.set_xticks(range(1, 11))
        axis.set_ylabel("Number of daily records")
    else:
        axis.hist(values, bins=min(10, max(4, len(values))), color="#8e2030", edgecolor="white")
        axis.set_ylabel("Number of daily records")
    axis.set_title(title)
    axis.set_xlabel(xlabel)
    axis.grid(axis="y", alpha=0.22)
    axis.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / filename, dpi=240)
    plt.close(fig)
print("Five private-dataset graphs saved under results/.")
