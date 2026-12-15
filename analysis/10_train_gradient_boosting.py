import io
import sys
from pathlib import Path

import joblib
import pandas as pd
from cryptography.fernet import InvalidToken
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_DIR))
DATASET_DIR = PROJECT_DIR / "dataset"
RESULTS_DIR = PROJECT_DIR / "results"
from security.encryption import load_cipher

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
cipher = load_cipher()
try:
    train_bytes = cipher.decrypt((DATASET_DIR / "ml_training_data.enc").read_bytes())
    test_bytes = cipher.decrypt((DATASET_DIR / "ml_testing_data.enc").read_bytes())
except InvalidToken:
    raise SystemExit("Decryption failed. Check the encryption key or split files.")
except FileNotFoundError as error:
    raise SystemExit(f"Required encrypted dataset file not found: {error}")

train_df = pd.read_csv(io.BytesIO(train_bytes))
test_df = pd.read_csv(io.BytesIO(test_bytes))
features = ["Daily_Phone_Hours", "Social_Media_Hours", "Sleep_Hours", "Stress_Level"]
target = "Work_Productivity_Score"
X_train, y_train = train_df[features], train_df[target]
X_test, y_test = test_df[features], test_df[target]

model = GradientBoostingRegressor(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=3,
    random_state=42,
)
print("\nTraining Gradient Boosting model...")
model.fit(X_train, y_train)
predictions = model.predict(X_test)
mae = mean_absolute_error(y_test, predictions)
rmse = mean_squared_error(y_test, predictions) ** 0.5
r2 = r2_score(y_test, predictions)
print("\nGRADIENT BOOSTING RESULTS")
print("Mean Absolute Error (MAE):", round(mae, 4))
print("Root Mean Squared Error (RMSE):", round(rmse, 4))
print("R-squared (R2):", round(r2, 4))

results = pd.DataFrame({"Actual_Productivity": y_test.to_numpy(), "Predicted_Productivity": predictions})
(RESULTS_DIR / "gradient_boosting_predictions.enc").write_bytes(
    cipher.encrypt(results.to_csv(index=False).encode("utf-8"))
)
model_buffer = io.BytesIO()
joblib.dump(model, model_buffer)
(RESULTS_DIR / "gradient_boosting_model.enc").write_bytes(cipher.encrypt(model_buffer.getvalue()))
print("Encrypted prediction results and trained model saved successfully.")
