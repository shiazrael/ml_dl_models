# Combined private-data machine-learning models

This folder contains the original three regressors plus `run_combined_private_models.py`, which trains/evaluates them on the combined group dataset.

## Run

From this folder:

```powershell
python -m pip install -r requirements.txt
python run_combined_private_models.py
```

The default run includes all participant-confirmed real records and uses leave-one-participant-out validation. If a future dataset has rows that remain flagged as simulated, they can be excluded with:

```powershell
python run_combined_private_models.py --exclude-simulated
```

To decrypt a generated file locally with the same package key, for example:

```powershell
python run_combined_private_models.py --decrypt results/private_cv_predictions.enc --decrypted-output private_cv_predictions.csv
```

The script predicts `productivity_score` from phone hours, social-media hours, sleep, and stress. It compares Linear Regression, Random Forest (100 trees), and Gradient Boosting (100 estimators). Pseudonymous participant IDs are used only as validation groups, never as model inputs. Row-level predictions and fitted model files are encrypted with Fernet. Aggregate results and graphs are saved under `results/`.

The supplied combined-data result is: Linear Regression MAE 2.8466 / RMSE 3.8819 / R² -3.7526; Random Forest 2.2311 / 3.1037 / -2.0381; Gradient Boosting 2.3902 / 3.2971 / -2.4285. Random Forest ranks best by error, but all R² values are negative and the five-contributor sample is small, so the comparison is exploratory.

The row-level private dataset is included for the group workflow. Keep the package private; do not upload it publicly without the contributors' informed permission and course approval. The generated Fernet key is local and must not be shared with the ZIP.
