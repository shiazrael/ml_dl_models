"""Train and compare the three project regressors on participant-grouped data."""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from cryptography.fernet import Fernet
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline


SOCIAL_APPS = {"tiktok", "instagram", "x", "twitter", "facebook", "snapchat"}
FEATURES = ["phone_hours", "social_media_hours", "sleep_hours", "stress_score"]
TARGET = "productivity_score"


class SecureStore:
    """Encrypt private rows, predictions, and serialized models with Fernet."""

    def __init__(self, key_path: Path):
        self.key_path = key_path
        self.key_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.key_path.exists():
            self.key_path.write_bytes(Fernet.generate_key())
        self.cipher = Fernet(self.key_path.read_bytes())

    def encrypt_bytes(self, source: bytes, destination: Path) -> None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(self.cipher.encrypt(source))

    def encrypt_frame(self, frame: pd.DataFrame, destination: Path) -> None:
        self.encrypt_bytes(frame.to_csv(index=False).encode("utf-8"), destination)

    def decrypt_file(self, source: Path, destination: Path) -> None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(self.cipher.decrypt(source.read_bytes()))


class CombinedPrivateDataset:
    """Join daily survey metrics to app totals without using IDs as predictors."""

    def __init__(self, daily_path: Path, apps_path: Path, exclude_simulated: bool = False):
        self.daily_path = daily_path
        self.apps_path = apps_path
        self.exclude_simulated = exclude_simulated

    @staticmethod
    def _as_bool(values: pd.Series) -> pd.Series:
        return values.astype(str).str.strip().str.casefold().isin({"true", "1", "yes"})

    def load(self) -> pd.DataFrame:
        daily = pd.read_csv(self.daily_path, encoding="utf-8-sig")
        apps = pd.read_csv(self.apps_path, encoding="utf-8-sig")
        required_daily = {"participant_id", "date", *FEATURES, TARGET, "is_simulated"}
        required_apps = {"participant_id", "date", "app_name", "duration_minutes", "is_simulated"}
        missing_daily = required_daily - set(daily.columns)
        missing_apps = required_apps - set(apps.columns)
        if missing_daily or missing_apps:
            raise ValueError(f"Combined dataset columns missing: daily={sorted(missing_daily)}, apps={sorted(missing_apps)}")

        # The merged audit file already contains app totals; recompute them from
        # the app-level source so the modeling step has one clear derivation.
        daily = daily.drop(columns=["app_log_hours", "social_media_hours", "app_rows", "app_minus_phone_hours"], errors="ignore")

        daily["is_simulated"] = self._as_bool(daily["is_simulated"])
        apps["is_simulated"] = self._as_bool(apps["is_simulated"])
        if self.exclude_simulated:
            daily = daily.loc[~daily["is_simulated"]].copy()
            participant_ids = set(daily["participant_id"].astype(str))
            apps = apps.loc[(~apps["is_simulated"]) & apps["participant_id"].astype(str).isin(participant_ids)].copy()

        apps["duration_minutes"] = pd.to_numeric(apps["duration_minutes"], errors="coerce")
        if apps["duration_minutes"].isna().any() or (apps["duration_minutes"] < 0).any():
            raise ValueError("App log contains missing or negative usage durations")
        app_names = apps["app_name"].fillna("").astype(str).str.strip()
        if app_names.eq("").any():
            raise ValueError("App log contains an empty app name")
        apps["is_social"] = app_names.str.casefold().isin(SOCIAL_APPS)
        apps["social_minutes"] = apps["duration_minutes"].where(apps["is_social"], 0)
        app_totals = apps.groupby(["participant_id", "date"], as_index=False).agg(
            app_log_hours=("duration_minutes", lambda x: x.sum() / 60),
            social_media_hours=("social_minutes", lambda x: x.sum() / 60),
            app_rows=("app_name", "size"),
        )
        daily["participant_id"] = daily["participant_id"].astype(str)
        apps["participant_id"] = apps["participant_id"].astype(str)
        data = daily.merge(app_totals, on=["participant_id", "date"], how="left", validate="one_to_one")
        if data["social_media_hours"].isna().any():
            missing = data.loc[data["social_media_hours"].isna(), ["participant_id", "date"]]
            raise ValueError(f"No app log for daily rows: {missing.to_dict(orient='records')}")
        for column in [*FEATURES, TARGET]:
            data[column] = pd.to_numeric(data[column], errors="coerce")
        if data[[*FEATURES, TARGET]].isna().any().any():
            raise ValueError("Model dataset has missing or non-numeric feature/target values")
        ranges = {"phone_hours": (0, 24), "social_media_hours": (0, 24), "sleep_hours": (0, 24), "stress_score": (0, 10), TARGET: (1, 10)}
        for column, (low, high) in ranges.items():
            if not data[column].between(low, high).all():
                raise ValueError(f"{column} contains a value outside {low}..{high}")
        if data["participant_id"].nunique() < 2:
            raise ValueError("Participant-grouped evaluation requires at least two participants")
        return data.sort_values(["participant_id", "date"]).reset_index(drop=True)


class GroupedModelEvaluator:
    """Compare the original regressors with leave-one-participant-out validation."""

    MODEL_FACTORIES = {
        "Linear Regression": lambda: LinearRegression(),
        "Random Forest": lambda: RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=1),
        "Gradient Boosting": lambda: GradientBoostingRegressor(n_estimators=100, random_state=42),
    }

    def __init__(self, frame: pd.DataFrame, results_dir: Path, secure_store: SecureStore):
        self.frame = frame
        self.results_dir = results_dir
        self.secure_store = secure_store

    @staticmethod
    def _metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
        return {
            "MAE": round(float(mean_absolute_error(actual, predicted)), 4),
            "RMSE": round(float(np.sqrt(mean_squared_error(actual, predicted))), 4),
            "R2": round(float(r2_score(actual, predicted)), 4),
        }

    def evaluate(self) -> dict:
        self.results_dir.mkdir(parents=True, exist_ok=True)
        x = self.frame[FEATURES]
        y = self.frame[TARGET].to_numpy(dtype=float)
        groups = self.frame["participant_id"].astype(str).to_numpy()
        splitter = LeaveOneGroupOut()
        all_predictions = []
        fold_rows = []
        results = {}

        for name, factory in self.MODEL_FACTORIES.items():
            predicted = np.full(len(self.frame), np.nan, dtype=float)
            fold_predicted = []
            for fold_number, (train_index, test_index) in enumerate(splitter.split(x, y, groups), start=1):
                model = make_pipeline(SimpleImputer(strategy="median"), factory())
                model.fit(x.iloc[train_index], y[train_index])
                fold_prediction = model.predict(x.iloc[test_index])
                predicted[test_index] = fold_prediction
                fold_predicted.extend(fold_prediction.tolist())
                fold_rows.append({
                    "model": name,
                    "fold": fold_number,
                    "held_out_participant": str(groups[test_index][0]),
                    "test_rows": int(len(test_index)),
                    **self._metrics(y[test_index], fold_prediction),
                })
            results[name] = {
                **self._metrics(y, predicted),
                "folds": int(len(np.unique(groups))),
                "rows_scored": int(len(y)),
            }
            all_predictions.append(pd.DataFrame({
                "participant_id": groups,
                "date": self.frame["date"].astype(str).to_numpy(),
                "actual_productivity": y,
                "predicted_productivity": predicted,
                "model": name,
            }))

            final_model = make_pipeline(SimpleImputer(strategy="median"), factory())
            final_model.fit(x, y)
            model_buffer = io.BytesIO()
            joblib.dump(final_model, model_buffer)
            safe_name = name.lower().replace(" ", "_")
            self.secure_store.encrypt_bytes(model_buffer.getvalue(), self.results_dir / "models" / f"{safe_name}.joblib.enc")

        predictions = pd.concat(all_predictions, ignore_index=True)
        fold_frame = pd.DataFrame(fold_rows)
        self.secure_store.encrypt_frame(predictions, self.results_dir / "private_cv_predictions.enc")
        self.secure_store.encrypt_frame(fold_frame, self.results_dir / "private_fold_metrics.enc")
        comparison = pd.DataFrame([{"Model": model, **values} for model, values in results.items()])
        comparison.to_csv(self.results_dir / "private_model_comparison.csv", index=False)
        report = {
            "dataset": "combined private records",
            "total_private_participants": int(self.frame["participant_id"].nunique()),
            "daily_rows_scored": int(len(self.frame)),
            "validation": "Leave-one-participant-out cross-validation; each participant is held out for an entire fold.",
            "features": FEATURES,
            "target": TARGET,
            "models": results,
            "limitations": [
                "This is a small convenience sample of five contributors over 19 days.",
                "Pseudonymous participant IDs are split as groups; daily rows from one person never appear in both sides of a fold.",
                "The original source labels and the distinction between phone-hour summary fields are retained in the dataset audit.",
                "The model predicts a self-reported productivity score; it does not identify general activities, diagnose stress, or establish causation.",
                "One contributor clarified that their records are real despite an original source label saying simulated; both the correction and original label are retained for audit.",
            ],
        }
        (self.results_dir / "private_model_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        self._write_graphs(comparison, predictions)
        self.secure_store.encrypt_bytes(self.frame.to_csv(index=False).encode("utf-8"), self.results_dir / "private_model_dataset.enc")
        return report

    def _write_graphs(self, comparison: pd.DataFrame, predictions: pd.DataFrame) -> None:
        plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
        fig, ax = plt.subplots(figsize=(8.4, 4.8), constrained_layout=True)
        xpos = np.arange(len(comparison))
        width = 0.34
        ax.bar(xpos - width / 2, comparison["MAE"], width, label="MAE", color="#A91F32")
        ax.bar(xpos + width / 2, comparison["RMSE"], width, label="RMSE", color="#D7A54A")
        ax.set_xticks(xpos, comparison["Model"], rotation=10, ha="right")
        ax.set_ylabel("Error (productivity points; lower is better)")
        ax.set_title("Participant-held-out model comparison")
        ax.legend(frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
        fig.savefig(self.results_dir / "private_model_comparison.png", dpi=180)
        plt.close(fig)

        fig, axes = plt.subplots(1, len(self.MODEL_FACTORIES), figsize=(12, 4.2), constrained_layout=True, sharex=True, sharey=True)
        for ax, (model_name, frame) in zip(axes, predictions.groupby("model", sort=False)):
            ax.scatter(frame["actual_productivity"], frame["predicted_productivity"], color="#A91F32", alpha=0.74, s=26)
            ax.plot([1, 10], [1, 10], color="#6E5E60", linestyle="--", linewidth=1)
            ax.set_title(model_name)
            ax.set_xlabel("Actual score")
            ax.grid(alpha=0.2)
            ax.spines[["top", "right"]].set_visible(False)
        axes[0].set_ylabel("Predicted score")
        fig.savefig(self.results_dir / "private_actual_vs_predicted.png", dpi=180)
        plt.close(fig)

        fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.2), constrained_layout=True)
        use_names = ["Phone hours", "Social media", "Sleep"]
        use_means = [self.frame["phone_hours"].mean(), self.frame["social_media_hours"].mean(), self.frame["sleep_hours"].mean()]
        score_names = ["Stress", "Productivity"]
        score_means = [self.frame["stress_score"].mean(), self.frame["productivity_score"].mean()]
        for ax, labels, values, title, color in [
            (axes[0], use_names, use_means, "Daily means (hours)", "#A91F32"),
            (axes[1], score_names, score_means, "Daily means (out of 10)", "#D7A54A"),
        ]:
            bars = ax.bar(labels, values, color=color, width=0.62)
            ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)
            ax.set_title(title)
            ax.tick_params(axis="x", rotation=12)
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", alpha=0.2)
        axes[0].set_ylabel("Hours per day")
        axes[1].set_ylabel("Score")
        fig.savefig(self.results_dir / "private_summary_means.png", dpi=180)
        plt.close(fig)

        corr_columns = [*FEATURES, TARGET]
        corr = self.frame[corr_columns].corr(numeric_only=True)
        fig, ax = plt.subplots(figsize=(7.1, 5.4), constrained_layout=True)
        image = ax.imshow(corr.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1)
        labels = ["Phone h", "Social h", "Sleep h", "Stress", "Productivity"]
        ax.set_xticks(np.arange(len(labels)), labels, rotation=25, ha="right")
        ax.set_yticks(np.arange(len(labels)), labels)
        for row in range(len(labels)):
            for col in range(len(labels)):
                ax.text(col, row, f"{corr.iloc[row, col]:.2f}", ha="center", va="center", color="#241014", fontsize=9)
        ax.set_title("Combined private-data correlations")
        fig.colorbar(image, ax=ax, shrink=0.82, label="Pearson correlation")
        fig.savefig(self.results_dir / "private_correlation_heatmap.png", dpi=180)
        plt.close(fig)


def locate_paths(project_root: Path) -> tuple[Path, Path, Path, Path]:
    candidates = [project_root / "private_dataset", project_root / "resources" / "private_dataset"]
    data_dir = next((path for path in candidates if (path / "combined_private_daily.csv").exists()), None)
    if data_dir is None:
        raise FileNotFoundError("Could not locate private_dataset/combined_private_daily.csv")
    results_dir = project_root / "results"
    key_path = project_root / "security" / "encryption.key"
    return data_dir / "combined_private_daily.csv", data_dir / "combined_private_app_usage.csv", results_dir, key_path


def main() -> None:
    project_root = Path(__file__).resolve().parent
    default_daily, default_apps, default_results, default_key = locate_paths(project_root)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--daily", type=Path, default=default_daily)
    parser.add_argument("--apps", type=Path, default=default_apps)
    parser.add_argument("--results", type=Path, default=default_results)
    parser.add_argument("--key", type=Path, default=default_key)
    parser.add_argument("--exclude-simulated", action="store_true", help="Exclude rows still flagged as simulated in the combined source")
    parser.add_argument("--decrypt", type=Path, help="Optional Fernet-encrypted output to decrypt using the local key")
    parser.add_argument("--decrypted-output", type=Path, help="Destination path used with --decrypt")
    args = parser.parse_args()

    if args.decrypt:
        destination = args.decrypted_output or Path.cwd() / args.decrypt.name.removesuffix(".enc")
        SecureStore(args.key).decrypt_file(args.decrypt, destination)
        print(f"Decrypted file saved to {destination}")
        return

    dataset = CombinedPrivateDataset(args.daily, args.apps, exclude_simulated=args.exclude_simulated).load()
    secure_store = SecureStore(args.key)
    secure_store.encrypt_bytes(args.daily.read_bytes(), args.results / "combined_private_daily.enc")
    secure_store.encrypt_bytes(args.apps.read_bytes(), args.results / "combined_private_app_usage.enc")
    report = GroupedModelEvaluator(dataset, args.results, secure_store).evaluate()
    if args.exclude_simulated:
        report["run_type"] = "sensitivity analysis excluding rows still flagged as simulated"
        (args.results / "private_model_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
