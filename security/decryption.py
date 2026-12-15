"""Decrypt private inputs in memory and align them by calendar date."""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
from cryptography.fernet import InvalidToken

from security.encryption import DATASET_DIR, load_cipher

SOCIAL_APPS = {"tiktok", "instagram", "x", "twitter", "facebook", "snapchat"}


def decrypt_private_sources() -> tuple[bytes, bytes] | None:
    """Return decrypted app-log and daily-metrics CSV bytes, without writing plaintext."""
    try:
        cipher = load_cipher()
        app_bytes = cipher.decrypt((DATASET_DIR / "private_app_usage.enc").read_bytes())
        metrics_bytes = cipher.decrypt((DATASET_DIR / "private_daily_metrics.enc").read_bytes())
        return app_bytes, metrics_bytes
    except InvalidToken:
        print("Decryption failed: the key is wrong or an encrypted file is damaged.")
        return None
    except FileNotFoundError as error:
        print(f"Encrypted private input or key not found: {error}")
        return None


def load_private_dataframe() -> pd.DataFrame:
    """Build the daily table expected by the original analysis/model scripts."""
    decrypted = decrypt_private_sources()
    if decrypted is None:
        raise RuntimeError("Unable to decrypt private data. Analysis stopped.")
    app_bytes, metric_bytes = decrypted
    apps = pd.read_csv(io.BytesIO(app_bytes), encoding="utf-8-sig")
    daily = pd.read_csv(io.BytesIO(metric_bytes), encoding="utf-8-sig")

    required_apps = {"date", "app_name", "duration_minutes"}
    required_daily = {
        "DATE", "Phone Hours", "Stress (1-10)", "Productivity (1-10)", "Sleep (in hours)"
    }
    if not required_apps.issubset(apps.columns):
        raise ValueError(f"App log missing columns: {sorted(required_apps - set(apps.columns))}")
    if not required_daily.issubset(daily.columns):
        raise ValueError(f"Daily metrics missing columns: {sorted(required_daily - set(daily.columns))}")

    apps["date"] = pd.to_datetime(apps["date"], errors="coerce").dt.normalize()
    daily["date"] = pd.to_datetime(daily["DATE"], dayfirst=True, errors="coerce").dt.normalize()
    if apps["date"].isna().any() or daily["date"].isna().any():
        raise ValueError("Private files contain dates that could not be read.")
    if daily["date"].duplicated().any():
        raise ValueError("Daily metrics must contain no more than one row per date.")
    apps["duration_minutes"] = pd.to_numeric(apps["duration_minutes"], errors="coerce")
    if apps["duration_minutes"].isna().any() or (apps["duration_minutes"] < 0).any():
        raise ValueError("App log contains missing or negative usage durations.")

    app_names = apps["app_name"].fillna("").astype(str).str.strip().str.casefold()
    apps["_social_minutes"] = apps["duration_minutes"].where(app_names.isin(SOCIAL_APPS), 0.0)
    apps["_category"] = np.where(app_names.isin(SOCIAL_APPS), "social_media", "other")
    app_daily = apps.groupby("date", as_index=False).agg(
        App_Log_Hours=("duration_minutes", lambda values: values.sum() / 60.0),
        Social_Media_Hours=("_social_minutes", lambda values: values.sum() / 60.0),
        App_Rows=("app_name", "size"),
    )
    daily = daily.merge(app_daily, on="date", how="left", validate="one_to_one")
    if daily["App_Rows"].isna().any():
        raise ValueError("Some daily metric dates have no matching app-log records.")

    output = daily.rename(columns={
        "Phone Hours": "Daily_Phone_Hours",
        "Stress (1-10)": "Stress_Level",
        "Productivity (1-10)": "Work_Productivity_Score",
        "Sleep (in hours)": "Sleep_Hours",
        "Total Phone Hours": "Total_Phone_Hours",
        "data_source": "Original_Data_Source",
    })
    output["DATE"] = output["date"].dt.strftime("%Y-%m-%d")
    for column in [
        "Daily_Phone_Hours", "Social_Media_Hours", "Stress_Level",
        "Work_Productivity_Score", "Sleep_Hours", "Total_Phone_Hours", "App_Log_Hours"
    ]:
        if column in output:
            output[column] = pd.to_numeric(output[column], errors="coerce")
    return output.drop(columns=["date"])


def decrypt_dataset() -> bytes | None:
    """Compatibility function used by the original numbered analysis scripts."""
    try:
        return load_private_dataframe().to_csv(index=False).encode("utf-8")
    except (RuntimeError, ValueError) as error:
        print(error)
        return None


if __name__ == "__main__":
    data = decrypt_dataset()
    if data is not None:
        print("Encrypted private data decrypted in memory and matched by date.")
        print(f"Daily records available: {len(pd.read_csv(io.BytesIO(data)))}")
