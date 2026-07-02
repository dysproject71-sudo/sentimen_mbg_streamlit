"""
db.py — Koneksi dan operasi database MySQL (XAMPP)
"""

import mysql.connector
from mysql.connector import Error
import pandas as pd


# ─── Konfigurasi koneksi ───────────────────────────────────────────────────────
DB_CONFIG = {
    "host":     "localhost",
    "port":     3306,
    "user":     "root",
    "password": "",          # kosong untuk XAMPP default
    "database": "db_sentimen_mbg",
    "charset":  "utf8mb4",
}


def get_connection():
    """Buka koneksi ke MySQL. Raise Error jika gagal."""
    return mysql.connector.connect(**DB_CONFIG)


# ─── Users ────────────────────────────────────────────────────────────────────

def login_user(username: str, password: str) -> dict | None:
    """Return dict user jika kredensial cocok, None jika tidak."""
    try:
        conn = get_connection()
        cur  = conn.cursor(dictionary=True)
        cur.execute(
            "SELECT * FROM users WHERE username=%s AND password=%s",
            (username, password),
        )
        user = cur.fetchone()
        cur.close()
        conn.close()
        return user
    except Error as e:
        print(f"[DB] login_user error: {e}")
        return None


# ─── Dataset Sentimen ─────────────────────────────────────────────────────────

def get_dataset() -> pd.DataFrame:
    """Ambil seluruh dataset dari tabel dataset_sentimen."""
    try:
        conn = get_connection()
        df   = pd.read_sql("SELECT * FROM dataset_sentimen ORDER BY id", conn)
        conn.close()
        # Normalkan nama kolom agar cocok dengan kode (DB simpan lowercase)
        df = df.rename(columns={
            "username": "Username",
            "datetime": "Datetime",
            "text":     "Text",
            "label":    "label",
        })
        return df
    except Error as e:
        print(f"[DB] get_dataset error: {e}")
        return pd.DataFrame()


def count_dataset() -> int:
    try:
        conn = get_connection()
        cur  = conn.cursor()
        cur.execute("SELECT COUNT(*) FROM dataset_sentimen")
        n = cur.fetchone()[0]
        cur.close(); conn.close()
        return n
    except Error:
        return 0


def insert_dataset(df: pd.DataFrame) -> tuple[int, str]:
    """
    Insert DataFrame ke dataset_sentimen.
    Return (jumlah_baris, pesan).
    """
    expected = ["Username","Datetime","Text","skor_sentimen",
                "n_kata_positif","n_kata_negatif","label"]
    missing  = [c for c in expected if c not in df.columns]
    if missing:
        return 0, f"Kolom tidak ditemukan: {missing}"

    sql = """INSERT INTO dataset_sentimen
             (username,datetime,text,skor_sentimen,n_kata_positif,n_kata_negatif,label)
             VALUES (%s,%s,%s,%s,%s,%s,%s)"""

    rows = 0
    try:
        conn = get_connection()
        cur  = conn.cursor()
        for _, row in df.iterrows():
            try:
                dt = pd.to_datetime(row["Datetime"])
            except Exception:
                dt = None
            cur.execute(sql, (
                str(row["Username"]) if pd.notna(row["Username"]) else None,
                dt,
                str(row["Text"])     if pd.notna(row["Text"])     else None,
                float(row["skor_sentimen"])   if pd.notna(row["skor_sentimen"])   else None,
                int(row["n_kata_positif"])    if pd.notna(row["n_kata_positif"])  else None,
                int(row["n_kata_negatif"])    if pd.notna(row["n_kata_negatif"]) else None,
                str(row["label"])    if pd.notna(row["label"])    else None,
            ))
            rows += 1
        conn.commit()
        cur.close(); conn.close()
        return rows, "Sukses"
    except Error as e:
        return rows, str(e)


def delete_dataset() -> str:
    try:
        conn = get_connection()
        cur  = conn.cursor()
        cur.execute("DELETE FROM dataset_sentimen")
        conn.commit()
        cur.close(); conn.close()
        return "Sukses"
    except Error as e:
        return str(e)


def get_dataset_filtered(label: str = "Semua", tgl_awal=None, tgl_akhir=None) -> pd.DataFrame:
    conditions = []
    params     = []
    if label != "Semua":
        conditions.append("label = %s"); params.append(label)
    if tgl_awal:
        conditions.append("DATE(datetime) >= %s"); params.append(str(tgl_awal))
    if tgl_akhir:
        conditions.append("DATE(datetime) <= %s"); params.append(str(tgl_akhir))

    where = ("WHERE " + " AND ".join(conditions)) if conditions else ""
    sql   = f"SELECT * FROM dataset_sentimen {where} ORDER BY datetime"

    try:
        conn = get_connection()
        df   = pd.read_sql(sql, conn, params=params if params else None)
        conn.close()
        df = df.rename(columns={"username":"Username","datetime":"Datetime","text":"Text"})
        return df
    except Error as e:
        print(f"[DB] get_dataset_filtered error: {e}")
        return pd.DataFrame()


# ─── Hasil Evaluasi ───────────────────────────────────────────────────────────

def save_evaluasi(nama_model: str, accuracy: float, precision: float,
                  recall: float, f1: float) -> str:
    sql = """INSERT INTO hasil_evaluasi
             (nama_model,accuracy,precision_score,recall,f1_score)
             VALUES (%s,%s,%s,%s,%s)"""
    try:
        conn = get_connection()
        cur  = conn.cursor()
        cur.execute(sql, (nama_model, accuracy, precision, recall, f1))
        conn.commit()
        cur.close(); conn.close()
        return "Sukses"
    except Error as e:
        return str(e)


def get_evaluasi() -> pd.DataFrame:
    try:
        conn = get_connection()
        df   = pd.read_sql(
            "SELECT * FROM hasil_evaluasi ORDER BY tanggal_evaluasi DESC", conn
        )
        conn.close()
        return df
    except Error:
        return pd.DataFrame()


def test_connection() -> tuple[bool, str]:
    try:
        conn = get_connection()
        conn.close()
        return True, "Koneksi database berhasil!"
    except Error as e:
        return False, str(e)
