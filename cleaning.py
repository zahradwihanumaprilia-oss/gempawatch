"""Pembersihan data gempa (mengikuti langkah di notebook EDA).

Bisa dipakai dari app.py, atau dijalankan langsung:
    python cleaning.py
Hasilnya disimpan ke data/data_aktif.csv
"""
import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_PATH = os.path.join(BASE_DIR, "data", "katalog_gempa.csv")
ACTIVE_PATH = os.path.join(BASE_DIR, "data", "data_aktif.csv")

REQUIRED_COLUMNS = ["tgl", "lat", "lon", "depth", "mag", "remark"]


def categorize(mag):
    """Kecil < 3.0 | Sedang 3.0 - 3.99 | Kuat >= 4.0 (sama seperti notebook)."""
    return pd.cut(
        mag,
        bins=[float("-inf"), 3.0, 4.0, float("inf")],
        labels=["Kecil", "Sedang", "Kuat"],
        right=False,
    )


def validate_columns(df):
    """Kembalikan daftar kolom wajib yang tidak ada."""
    cols = [c.strip().lower() for c in df.columns]
    return [c for c in REQUIRED_COLUMNS if c not in cols]


def clean_data(df):
    df = df.copy()
    df.columns = [c.strip().lower() for c in df.columns]

    # Buang kolom yang tidak dipakai (ot, strike, dip, rake) -> sisakan 6 kolom
    df = df[REQUIRED_COLUMNS]

    # Tipe data
    df["tgl"] = pd.to_datetime(df["tgl"], errors="coerce")
    for col in ["lat", "lon", "depth", "mag"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["remark"] = df["remark"].astype(str).str.strip()

    # Buang baris yang tidak lengkap
    df = df.dropna(subset=REQUIRED_COLUMNS).reset_index(drop=True)

    # Kolom kategori kekuatan
    df["keterangan"] = categorize(df["mag"])
    return df


def build_active_dataset(src=RAW_PATH, dst=ACTIVE_PATH):
    raw = pd.read_csv(src)
    clean = clean_data(raw)
    clean.to_csv(dst, index=False)
    return clean


if __name__ == "__main__":
    out = build_active_dataset()
    print(f"Selesai: {len(out)} baris disimpan ke {ACTIVE_PATH}")
