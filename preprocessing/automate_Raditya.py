"""
automate_Raditya.py
========================
Otomatisasi data preprocessing untuk dataset Telco Customer Churn.

File ini adalah hasil konversi dari tahapan manual pada
`Eksperimen_Raditya.ipynb`. Menjalankan file ini secara langsung akan
membaca dataset mentah, melakukan seluruh langkah pembersihan/encoding/
scaling yang sama seperti pada notebook eksperimen, lalu menyimpan hasilnya
(siap dilatih) ke folder `namadataset_preprocessing/`.

Cara pakai (CLI):
    python automate_Raditya.py \
        --input ../namadataset_raw/Telco-Customer-Churn.csv \
        --output namadataset_preprocessing

Atau diimpor sebagai modul:
    from automate_Nama_siswa import preprocess_pipeline
    X_train, X_test, y_train, y_test = preprocess_pipeline("data.csv", "out/")
"""

import argparse
import os

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

TARGET_COL = "Churn"
ID_COL = "customerID"
NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]


def load_data(input_path: str) -> pd.DataFrame:
    """Memuat dataset mentah dari file CSV."""
    df = pd.read_csv(input_path)
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Membersihkan data: drop kolom ID, perbaiki tipe data, tangani missing value."""
    df = df.copy()

    if ID_COL in df.columns:
        df = df.drop(columns=[ID_COL])

    # TotalCharges terbaca sebagai string dan berisi beberapa nilai kosong
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())

    # Buang duplikat jika ada
    df = df.drop_duplicates()

    return df


def encode_features(df: pd.DataFrame) -> pd.DataFrame:
    """Encode target biner dan seluruh fitur kategorikal (one-hot)."""
    df = df.copy()

    # Target: Yes/No -> 1/0
    df[TARGET_COL] = LabelEncoder().fit_transform(df[TARGET_COL])

    categorical_cols = df.select_dtypes(include="object").columns.tolist()
    df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

    return df


def scale_numeric(df: pd.DataFrame, numeric_cols=NUMERIC_COLS) -> pd.DataFrame:
    """Standarisasi fitur numerik agar berskala sama."""
    df = df.copy()
    scaler = StandardScaler()
    df[numeric_cols] = scaler.fit_transform(df[numeric_cols])
    return df


def split_and_save(df: pd.DataFrame, output_dir: str, test_size: float = 0.2, random_state: int = 42):
    """Split train/test lalu simpan sebagai CSV siap dilatih."""
    os.makedirs(output_dir, exist_ok=True)

    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    train_df = X_train.copy()
    train_df[TARGET_COL] = y_train.values
    test_df = X_test.copy()
    test_df[TARGET_COL] = y_test.values

    train_path = os.path.join(output_dir, "train.csv")
    test_path = os.path.join(output_dir, "test.csv")
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    print(f"[automate_Raditya] train.csv disimpan di: {train_path} ({train_df.shape})")
    print(f"[automate_Raditya] test.csv disimpan di: {test_path} ({test_df.shape})")

    return X_train, X_test, y_train, y_test


def preprocess_pipeline(input_path: str, output_dir: str):
    """Fungsi utama: menjalankan seluruh tahapan preprocessing secara otomatis
    dan mengembalikan data yang siap dilatih (X_train, X_test, y_train, y_test).
    """
    df = load_data(input_path)
    df = clean_data(df)
    df = encode_features(df)
    df = scale_numeric(df)
    X_train, X_test, y_train, y_test = split_and_save(df, output_dir)
    return X_train, X_test, y_train, y_test


def main():
    parser = argparse.ArgumentParser(description="Automate preprocessing Telco Customer Churn dataset")
    parser.add_argument(
        "--input", type=str, default="../namadataset_raw/Telco-Customer-Churn.csv",
        help="Path ke dataset mentah (CSV)"
    )
    parser.add_argument(
        "--output", type=str, default="namadataset_preprocessing",
        help="Folder output untuk menyimpan hasil preprocessing"
    )
    args = parser.parse_args()

    preprocess_pipeline(args.input, args.output)


if __name__ == "__main__":
    main()
