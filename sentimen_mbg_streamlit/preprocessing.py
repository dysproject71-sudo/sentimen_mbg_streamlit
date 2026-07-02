"""
preprocessing.py — Pipeline preprocessing teks bahasa Indonesia
"""

import re
import string
import nltk
import pandas as pd

# Download NLTK data (hanya sekali)
for pkg in ["stopwords", "punkt"]:
    try:
        nltk.data.find(f"corpora/{pkg}" if pkg == "stopwords" else f"tokenizers/{pkg}")
    except LookupError:
        nltk.download(pkg, quiet=True)

from nltk.corpus import stopwords

# Sastrawi stemmer
try:
    from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
    _factory = StemmerFactory()
    _stemmer = _factory.create_stemmer()
    SASTRAWI_AVAILABLE = True
except ImportError:
    SASTRAWI_AVAILABLE = False
    _stemmer = None

# Stopword bahasa Indonesia
_STOPWORDS = set(stopwords.words("indonesian"))
# Tambahan stopword manual
_STOPWORDS.update([
    "yg","yang","ini","itu","di","ke","dari","dan","atau","tapi","tdk",
    "tidak","bukan","juga","sudah","belum","akan","bisa","ada","dgn",
    "dengan","untuk","pada","karena","jika","kalau","lagi","sama",
    "nya","aja","saja","tp","ya","gak","ga","sy","sih","lah","kah",
    "pun","nih","dong","deh","kok","kan","iya","ok","okelah",
])


# ─── Fungsi per-langkah ───────────────────────────────────────────────────────

def case_folding(text: str) -> str:
    return str(text).lower()

def clean_url(text: str) -> str:
    return re.sub(r"https?://\S+|www\.\S+", " ", text)

def clean_mention(text: str) -> str:
    return re.sub(r"@\w+", " ", text)

def clean_hashtag(text: str) -> str:
    return re.sub(r"#\w+", " ", text)

def clean_angka(text: str) -> str:
    return re.sub(r"\d+", " ", text)

def clean_punctuation(text: str) -> str:
    return text.translate(str.maketrans(string.punctuation,
                                        " " * len(string.punctuation)))

def clean_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()

def remove_stopwords(text: str) -> str:
    return " ".join(w for w in text.split() if w not in _STOPWORDS)

def stemming(text: str) -> str:
    if SASTRAWI_AVAILABLE and _stemmer:
        return _stemmer.stem(text)
    return text  # fallback jika Sastrawi tidak terinstall


# ─── Pipeline lengkap ────────────────────────────────────────────────────────

def preprocess(text: str) -> str:
    """Jalankan seluruh pipeline preprocessing."""
    text = case_folding(text)
    text = clean_url(text)
    text = clean_mention(text)
    text = clean_hashtag(text)
    text = clean_angka(text)
    text = clean_punctuation(text)
    text = clean_whitespace(text)
    text = remove_stopwords(text)
    text = stemming(text)
    text = clean_whitespace(text)
    return text


def preprocess_with_steps(text: str) -> dict:
    """
    Jalankan pipeline dan kembalikan hasil setiap tahap.
    Berguna untuk ditampilkan di halaman Preprocessing.
    """
    steps = {}
    t = str(text)
    steps["Teks Asli"]           = t
    t = case_folding(t);         steps["Case Folding"]       = t
    t = clean_url(t);            steps["Hapus URL"]          = t
    t = clean_mention(t);        steps["Hapus Mention (@)"]  = t
    t = clean_hashtag(t);        steps["Hapus Hashtag (#)"]  = t
    t = clean_angka(t);          steps["Hapus Angka"]        = t
    t = clean_punctuation(t);    steps["Hapus Tanda Baca"]   = t
    t = clean_whitespace(t);     steps["Hapus Spasi Lebih"]  = t
    t = remove_stopwords(t);     steps["Hapus Stopwords"]    = t
    t = stemming(t);             steps["Stemming"]           = t
    t = clean_whitespace(t);     steps["Hasil Akhir"]        = t
    return steps


def preprocess_dataframe(df: pd.DataFrame,
                          text_col: str = "Text") -> pd.DataFrame:
    """
    Tambahkan kolom 'text_clean' ke DataFrame berisi hasil preprocessing.
    """
    df = df.copy()
    df["text_clean"] = df[text_col].astype(str).apply(preprocess)
    return df
