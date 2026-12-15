import io
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent.parent / "results" / ".mplconfig"))
import matplotlib.pyplot as plt
import pandas as pd
from cryptography.fernet import InvalidToken
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_DIR))
RESULTS_DIR = PROJECT_DIR / "results"
from security.encryption import load_cipher

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
cipher = load_cipher()
models = {
    "Linear Regression": "linear_regression_predictions.enc",
    "Random Forest": "random_forest_predictions.enc",
    "Gradient Boosting": "gradient_boosting_predictions.enc",
}
comparison = []
try:
    for model_name, filename in models.items():
        encrypted_data = (RESULTS_DIR / filename).read_bytes()
        decrypted_data = cipher.decrypt(encrypted_data)
        df = pd.read_csv(io.BytesIO(decrypted_data))
        actual = df["Actual_Productivity"]
        predicted = df["Predicted_Productivity"]
        comparison.append({
            "Model": model_name,
            "MAE": mean_absolute_error(actual, predicted),
            "RMSE": mean_squared_error(actual, predicted) ** 0.5,
            "R2": r2_score(actual, predicted),
        })
except InvalidToken:
    raise SystemExit("Decryption failed. Check the encryption key or prediction files.")
except FileNotFoundError as error:
    raise SystemExit(f"Required prediction file not found: {error}")

comparison_df = pd.DataFrame(comparison)
print("\n===== MACHINE LEARNING MODEL COMPARISON =====")
print(comparison_df.round(4).to_string(index=False))
(RESULTS_DIR / "model_comparison.enc").write_bytes(
    cipher.encrypt(comparison_df.to_csv(index=False).encode("utf-8"))
)

# The graph contains aggregate model scores only, not participant-level values.
fig, axes = plt.subplots(1, 3, figsize=(13, 4.7))
metrics = [("MAE", "Mean Absolute Error (lower is better)"),
           ("RMSE", "Root Mean Squared Error (lower is better)"),
           ("R2", "R-squared (higher is better)")]
colors = ["#8E2030", "#D09A44", "#426B87"]
for axis, (column, title) in zip(axes, metrics):
    bars = axis.bar(comparison_df["Model"], comparison_df[column], color=colors)
    axis.set_title(title, fontsize=11, weight="bold")
    axis.tick_params(axis="x", rotation=25, labelsize=9)
    axis.grid(axis="y", alpha=0.25)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)
    for bar, value in zip(bars, comparison_df[column]):
        offset = max(abs(value) * 0.025, 0.02)
        axis.text(bar.get_x() + bar.get_width() / 2, value + offset,
                  f"{value:.3f}", ha="center", va="bottom", fontsize=9)
fig.suptitle("Productivity model comparison", fontsize=16, weight="bold")
fig.text(0.5, 0.01, "Private daily data • 80/20 random split • small-sample results",
         ha="center", fontsize=9)
fig.tight_layout(rect=(0, 0.04, 1, 0.94))
fig.savefig(RESULTS_DIR / "model_comparison.png", dpi=220, bbox_inches="tight")
plt.close(fig)
print("Encrypted model comparison and graph saved successfully.")
