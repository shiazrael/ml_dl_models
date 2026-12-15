"""Encrypt the private phone-use sources and model files with Fernet."""
from __future__ import annotations

from pathlib import Path
from cryptography.fernet import Fernet

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_DIR / "dataset"
RAW_DIR = PROJECT_DIR / "resources" / "private_dataset"
SECURITY_DIR = PROJECT_DIR / "security"
KEY_FILE = SECURITY_DIR / "encryption.key"


def generate_key() -> None:
    """Create a local key if needed. Keep this file private and out of shared ZIPs."""
    SECURITY_DIR.mkdir(parents=True, exist_ok=True)
    if not KEY_FILE.exists():
        KEY_FILE.write_bytes(Fernet.generate_key())
        print("Encryption key generated. Keep security/encryption.key private.")
    else:
        print("Existing encryption key found.")


def load_cipher() -> Fernet:
    if not KEY_FILE.exists():
        raise FileNotFoundError(
            "Encryption key not found. Run: python security/encryption.py"
        )
    return Fernet(KEY_FILE.read_bytes())


def encrypt_dataset() -> None:
    """Encrypt the two source CSVs without changing or deleting the originals."""
    generate_key()
    cipher = load_cipher()
    files = {
        RAW_DIR / "app_usage_source.csv": DATASET_DIR / "private_app_usage.enc",
        RAW_DIR / "daily_metrics_source.csv": DATASET_DIR / "private_daily_metrics.enc",
    }
    for source, encrypted in files.items():
        if not source.exists():
            raise FileNotFoundError(f"Private input file not found: {source}")
        encrypted.parent.mkdir(parents=True, exist_ok=True)
        encrypted.write_bytes(cipher.encrypt(source.read_bytes()))
        print(f"Encrypted private dataset: {encrypted.name}")


if __name__ == "__main__":
    encrypt_dataset()
