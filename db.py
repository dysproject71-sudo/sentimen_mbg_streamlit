"""
db.py — Koneksi dan operasi database SQLite (TANPA XAMPP / MySQL)

Database disimpan sebagai satu file .sqlite di folder data/.
Tidak perlu server database terpisah — cukup Python (modul sqlite3 bawaan).

Fitur tambahan:
- set_db_path()      : ganti file database aktif (dipakai saat user upload file .sqlite)
- init_db()          : membuat skema tabel + akun admin default jika belum ada
- get_db_bytes()     : baca isi file database (untuk tombol Download/Backup)
- replace_db_bytes() : timpa file database dengan bytes hasil upload user
- reset_db()         : buat ulang database kosong dari nol
- get_db_stats()     : info ukuran file & jumlah baris tiap tabel (untuk halaman Kelola Database)
"""

import os
import shutil
import sqlite3
from datetime import datetime

import pandas as pd

# ─── Lokasi file database ──────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
os.makedirs(DATA_DIR, exist_ok=True)

DEFAULT_DB_PATH = os.path.join(DATA_DIR, "db_sentimen_mbg.sqlite")

# Path database yang sedang aktif (bisa diganti lewat halaman "Kelola Database")
_current_db_path = DEFAULT_DB_PATH

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    username      TEXT NOT NULL UNIQUE,
    password      TEXT NOT NULL,
    nama_lengkap  TEXT NOT NULL,
    role          TEXT NOT NULL DEFAULT 'user',
    created_at    TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS dataset_sentimen (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    username         TEXT,
    datetime         TEXT,
    text             TEXT,
    skor_sentimen    REAL,
    n_kata_positif   INTEGER,
    n_kata_negatif   INTEGER,
    label            TEXT,
    created_at       TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS hasil_evaluasi (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    nama_model       TEXT NOT NULL,
    accuracy         REAL,
    precision_score  REAL,
    recall           REAL,
    f1_score         REAL,
    tanggal_evaluasi TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
"""


# ─── Koneksi & inisialisasi ────────────────────────────────────────────────

def get_db_path() -> str:
    """Path file database SQLite yang sedang aktif."""
    return _current_db_path


def get_connection() -> sqlite3.Connection:
    """Buka koneksi ke file SQLite aktif."""
    conn = sqlite3.connect(_current_db_path, check_same_thread=False)
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db(path: str | None = None) -> None:
    """
    Buat skema tabel (jika belum ada) + akun admin default pada file database
    yang ditunjuk. Aman dipanggil berulang kali (idempotent).
    """
    target = path or _current_db_path
    os.makedirs(os.path.dirname(os.path.abspath(target)) or ".", exist_ok=True)
    conn = sqlite3.connect(target)
    cur = conn.cursor()
    cur.executescript(SCHEMA)
    cur.execute("SELECT COUNT(*) FROM users WHERE username = 'admin'")
    if cur.fetchone()[0] == 0:
        cur.execute(
            "INSERT INTO users (username, password, nama_lengkap, role) "
            "VALUES (?,?,?,?)",
            ("admin", "admin123", "Administrator", "admin"),
        )
    conn.commit()
    conn.close()


def set_db_path(path: str) -> None:
    """Ganti file database aktif (dipakai setelah upload file .sqlite baru)."""
    global _current_db_path
    _current_db_path = path
    init_db(path)  # pastikan skema lengkap walau file lama/kosong


# Inisialisasi otomatis saat modul pertama kali diimpor
init_db()


# ─── Kelola file database (upload / download / reset) ─────────────────────

def get_db_bytes() -> bytes:
    """Baca seluruh isi file database aktif (untuk tombol Download/Backup)."""
    with open(_current_db_path, "rb") as f:
        return f.read()


def replace_db_bytes(file_bytes: bytes) -> tuple[bool, str]:
    """
    Timpa database aktif dengan file .sqlite/.db hasil upload user.
    File lama otomatis dicadangkan (*.bak-YYYYmmddHHMMSS) sebelum ditimpa.
    """
    try:
        # Validasi ringan: file SQLite valid harus bisa dibuka & punya tabel users
        tmp_path = _current_db_path + ".upload_tmp"
        with open(tmp_path, "wb") as f:
            f.write(file_bytes)

        try:
            test_conn = sqlite3.connect(tmp_path)
            test_conn.execute("SELECT name FROM sqlite_master LIMIT 1")
            test_conn.close()
        except sqlite3.DatabaseError:
            os.remove(tmp_path)
            return False, "File bukan database SQLite yang valid."

        # Backup file lama jika ada
        if os.path.exists(_current_db_path):
            backup = f"{_current_db_path}.bak-{datetime.now():%Y%m%d%H%M%S}"
            shutil.copy2(_current_db_path, backup)

        shutil.move(tmp_path, _current_db_path)
        init_db(_current_db_path)  # pastikan tabel yang wajib tetap ada
        return True, "Database berhasil diganti dengan file yang diupload."
    except Exception as e:
        return False, str(e)


def reset_db() -> tuple[bool, str]:
    """Hapus semua data & buat ulang database kosong (skema tetap ada)."""
    try:
        conn = get_connection()
        cur = conn.cursor()
        cur.executescript("""
            DELETE FROM dataset_sentimen;
            DELETE FROM hasil_evaluasi;
            DELETE FROM users;
        """)
        conn.commit()
        conn.close()
        init_db(_current_db_path)  # buat ulang akun admin default
        return True, "Database berhasil direset ke kondisi awal."
    except Exception as e:
        return False, str(e)


def get_db_stats() -> dict:
    """Info ringkas: ukuran file & jumlah baris tiap tabel."""
    stats = {
        "path": _current_db_path,
        "size_kb": 0.0,
        "users": 0,
        "dataset_sentimen": 0,
        "hasil_evaluasi": 0,
    }
    if os.path.exists(_current_db_path):
        stats["size_kb"] = os.path.getsize(_current_db_path) / 1024
    try:
        conn = get_connection()
        cur = conn.cursor()
        for tbl in ("users", "dataset_sentimen", "hasil_evaluasi"):
            cur.execute(f"SELECT COUNT(*) FROM {tbl}")
            stats[tbl] = cur.fetchone()[0]
        conn.close()
    except sqlite3.Error:
        pass
    return stats


# ─── Users ──────────────────────────────────────────────────────────────────

def login_user(username: str, password: str) -> dict | None:
    """Return dict user jika kredensial cocok, None jika tidak."""
    try:
        conn = get_connection()
        conn.row_factory = sqlite3.Row
        cur = conn.cursor()
        cur.execute(
            "SELECT * FROM users WHERE username=? AND password=?",
            (username, password),
        )
        row = cur.fetchone()
        conn.close()
        return dict(row) if row else None
    except sqlite3.Error as e:
        print(f"[DB] login_user error: {e}")
        return None


# ─── Dataset Sentimen ───────────────────────────────────────────────────────

def get_dataset() -> pd.DataFrame:
    """Ambil seluruh dataset dari tabel dataset_sentimen."""
    try:
        conn = get_connection()
        df = pd.read_sql("SELECT * FROM dataset_sentimen ORDER BY id", conn)
        conn.close()
        # Normalkan nama kolom agar cocok dengan kode (DB simpan lowercase)
        df = df.rename(columns={
            "username": "Username",
            "datetime": "Datetime",
            "text":     "Text",
            "label":    "label",
        })
        return df
    except sqlite3.Error as e:
        print(f"[DB] get_dataset error: {e}")
        return pd.DataFrame()


def count_dataset() -> int:
    try:
        conn = get_connection()
        cur = conn.cursor()
        cur.execute("SELECT COUNT(*) FROM dataset_sentimen")
        n = cur.fetchone()[0]
        cur.close(); conn.close()
        return n
    except sqlite3.Error:
        return 0


def insert_dataset(df: pd.DataFrame) -> tuple[int, str]:
    """
    Insert DataFrame ke dataset_sentimen.
    Return (jumlah_baris, pesan).
    """
    expected = ["Username","Datetime","Text","skor_sentimen",
                "n_kata_positif","n_kata_negatif","label"]
    missing = [c for c in expected if c not in df.columns]
    if missing:
        return 0, f"Kolom tidak ditemukan: {missing}"

    sql = """INSERT INTO dataset_sentimen
             (username,datetime,text,skor_sentimen,n_kata_positif,n_kata_negatif,label)
             VALUES (?,?,?,?,?,?,?)"""

    rows = 0
    try:
        conn = get_connection()
        cur = conn.cursor()
        for _, row in df.iterrows():
            try:
                dt = pd.to_datetime(row["Datetime"])
                dt = dt.strftime("%Y-%m-%d %H:%M:%S") if pd.notna(dt) else None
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
    except sqlite3.Error as e:
        return rows, str(e)


def delete_dataset() -> str:
    try:
        conn = get_connection()
        cur = conn.cursor()
        cur.execute("DELETE FROM dataset_sentimen")
        conn.commit()
        cur.close(); conn.close()
        return "Sukses"
    except sqlite3.Error as e:
        return str(e)


def get_dataset_filtered(label: str = "Semua", tgl_awal=None, tgl_akhir=None) -> pd.DataFrame:
    conditions = []
    params = []
    if label != "Semua":
        conditions.append("label = ?"); params.append(label)
    if tgl_awal:
        conditions.append("DATE(datetime) >= ?"); params.append(str(tgl_awal))
    if tgl_akhir:
        conditions.append("DATE(datetime) <= ?"); params.append(str(tgl_akhir))

    where = ("WHERE " + " AND ".join(conditions)) if conditions else ""
    sql = f"SELECT * FROM dataset_sentimen {where} ORDER BY datetime"

    try:
        conn = get_connection()
        df = pd.read_sql(sql, conn, params=params if params else None)
        conn.close()
        df = df.rename(columns={"username":"Username","datetime":"Datetime","text":"Text"})
        return df
    except sqlite3.Error as e:
        print(f"[DB] get_dataset_filtered error: {e}")
        return pd.DataFrame()


# ─── Hasil Evaluasi ─────────────────────────────────────────────────────────

def save_evaluasi(nama_model: str, accuracy: float, precision: float,
                  recall: float, f1: float) -> str:
    sql = """INSERT INTO hasil_evaluasi
             (nama_model,accuracy,precision_score,recall,f1_score)
             VALUES (?,?,?,?,?)"""
    try:
        conn = get_connection()
        cur = conn.cursor()
        cur.execute(sql, (nama_model, accuracy, precision, recall, f1))
        conn.commit()
        cur.close(); conn.close()
        return "Sukses"
    except sqlite3.Error as e:
        return str(e)


def get_evaluasi() -> pd.DataFrame:
    try:
        conn = get_connection()
        df = pd.read_sql(
            "SELECT * FROM hasil_evaluasi ORDER BY tanggal_evaluasi DESC", conn
        )
        conn.close()
        return df
    except sqlite3.Error:
        return pd.DataFrame()


def test_connection() -> tuple[bool, str]:
    try:
        conn = get_connection()
        conn.execute("SELECT 1")
        conn.close()
        return True, f"Koneksi database berhasil! ({_current_db_path})"
    except sqlite3.Error as e:
        return False, str(e)