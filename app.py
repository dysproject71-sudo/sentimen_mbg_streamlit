"""
app.py — Aplikasi utama Streamlit
Sistem Analisis Klasifikasi Sentimen MBG
"""

import os, io, warnings
from datetime import datetime as datetime_mod
warnings.filterwarnings("ignore")

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from wordcloud import WordCloud

# Import modul lokal
import db
import model as ml
from preprocessing import preprocess_dataframe, preprocess_with_steps

# ─── Konfigurasi halaman ─────────────────────────────────────────────────────
st.set_page_config(
    page_title="Sentimen MBG",
    page_icon="🍱",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── CSS kustom ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* Sidebar */
[data-testid="stSidebar"] { background: #1a1f36; }
[data-testid="stSidebar"] * { color: #e0e6ff !important; }
[data-testid="stSidebar"] .stRadio label { font-size: 0.95rem; padding: 4px 0; }

/* Metric cards */
div[data-testid="metric-container"] {
    background: linear-gradient(135deg,#1e2a4a,#2d3b6b);
    border-radius: 12px; padding: 16px; border: 1px solid #3a4a7a;
}
div[data-testid="metric-container"] label { color: #a0b0e0 !important; }
div[data-testid="metric-container"] [data-testid="stMetricValue"] {
    color: #ffffff !important; font-size: 2rem !important;
}

/* Tombol utama */
.stButton > button {
    background: linear-gradient(135deg,#3a6cf4,#7c3aed);
    color: white; border: none; border-radius: 8px;
    padding: 8px 20px; font-weight: 600;
}
.stButton > button:hover { opacity: 0.88; }

/* Header banner */
.banner {
    background: linear-gradient(135deg,#1a1f36 0%,#3a6cf4 100%);
    border-radius: 14px; padding: 24px 32px; margin-bottom: 24px;
    color: white;
}
.banner h1 { margin: 0; font-size: 1.7rem; }
.banner p  { margin: 4px 0 0 0; opacity: .8; font-size: .95rem; }

/* Label sentimen */
.tag-positif { background:#16a34a; color:white; padding:3px 10px;
               border-radius:999px; font-size:.8rem; font-weight:600; }
.tag-netral  { background:#2563eb; color:white; padding:3px 10px;
               border-radius:999px; font-size:.8rem; font-weight:600; }
.tag-negatif { background:#dc2626; color:white; padding:3px 10px;
               border-radius:999px; font-size:.8rem; font-weight:600; }
</style>
""", unsafe_allow_html=True)

# ─── Session state defaults ───────────────────────────────────────────────────
for key, val in {
    "logged_in": False, "user": None,
    "train_results": None, "best_model": None,
}.items():
    if key not in st.session_state:
        st.session_state[key] = val


# ═══════════════════════════════════════════════════════════════════════════════
# HALAMAN LOGIN
# ═══════════════════════════════════════════════════════════════════════════════
def halaman_login():
    col1, col2, col3 = st.columns([1, 1.6, 1])
    with col2:
        st.markdown("""
        <div style='text-align:center; padding:40px 0 20px 0;'>
          <div style='font-size:3rem;'>🍱</div>
          <h2 style='margin:8px 0 4px 0;'>Sistem Klasifikasi Sentimen</h2>
          <p style='color:#888; font-size:.9rem;'>
            Program Makan Bergizi Gratis · Media Sosial X
          </p>
        </div>
        """, unsafe_allow_html=True)

        with st.form("login_form"):
            username = st.text_input("Username", placeholder="Masukkan username")
            password = st.text_input("Password", type="password",
                                     placeholder="Masukkan password")
            submit   = st.form_submit_button("🔐 Login", use_container_width=True)

        if submit:
            if not username or not password:
                st.error("Username dan password tidak boleh kosong.")
                return

            ok, msg = db.test_connection()
            if not ok:
                st.error(f"❌ Koneksi database gagal: {msg}")
                st.info("Buka menu 'Kelola Database' setelah login untuk mengatur file database.")
                return

            user = db.login_user(username, password)
            if user:
                st.session_state.logged_in = True
                st.session_state.user      = user
                st.success(f"✅ Selamat datang, {user['nama_lengkap']}!")
                st.rerun()
            else:
                st.error("Username atau password salah.")

        st.markdown("""
        <div style='text-align:center;margin-top:12px;color:#999;font-size:.8rem;'>
          Default: <b>admin</b> / <b>admin123</b>
        </div>""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# SIDEBAR NAVIGASI
# ═══════════════════════════════════════════════════════════════════════════════
MENU_ITEMS = [
    "🏠 Dashboard",
    "🗄️ Kelola Database",
    "📤 Import Dataset",
    "📋 Data Sentimen",
    "🔧 Preprocessing",
    "🤖 Training Model",
    "📊 Evaluasi Model",
    "🔮 Klasifikasi Sentimen",
]

def render_sidebar() -> str:
    with st.sidebar:
        st.markdown("""
        <div style='text-align:center;padding:16px 0 8px 0;'>
          <div style='font-size:2rem;'>🍱</div>
          <div style='font-weight:700;font-size:1rem;'>Sentimen MBG</div>
          <div style='font-size:.75rem;opacity:.6;'>Analisis Sosmed X</div>
        </div>
        <hr style='border-color:#3a4a7a;margin:8px 0 16px 0;'>
        """, unsafe_allow_html=True)

        user = st.session_state.user
        if user:
            st.markdown(f"""
            <div style='background:#2a3560;border-radius:10px;padding:10px 14px;margin-bottom:16px;'>
              <div style='font-size:.8rem;opacity:.7;'>Login sebagai</div>
              <div style='font-weight:700;'>{user['nama_lengkap']}</div>
              <div style='font-size:.75rem;opacity:.6;text-transform:uppercase;'>
                {user['role']}
              </div>
            </div>
            """, unsafe_allow_html=True)

        menu = st.radio("Navigasi", MENU_ITEMS, label_visibility="collapsed")

        st.markdown("<hr style='border-color:#3a4a7a;'>", unsafe_allow_html=True)
        if st.button("🚪 Logout", use_container_width=True):
            st.session_state.logged_in = False
            st.session_state.user      = None
            st.rerun()

        ok, _ = db.test_connection()
        status = "🟢 Database Terhubung" if ok else "🔴 Database Terputus"
        st.markdown(f"<div style='font-size:.75rem;opacity:.7;margin-top:8px;'>{status}</div>",
                    unsafe_allow_html=True)
    return menu


# ═══════════════════════════════════════════════════════════════════════════════
# HELPER GRAFIK
# ═══════════════════════════════════════════════════════════════════════════════
COLORS = {"Positif": "#16a34a", "Netral": "#2563eb", "Negatif": "#dc2626"}

def make_pie(counts: pd.Series) -> go.Figure:
    fig = px.pie(
        values=counts.values, names=counts.index,
        color=counts.index,
        color_discrete_map=COLORS,
        hole=0.45,
    )
    fig.update_traces(textposition="outside", textinfo="percent+label")
    fig.update_layout(
        showlegend=True, margin=dict(t=30, b=30, l=10, r=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig

def make_bar(counts: pd.Series) -> go.Figure:
    fig = px.bar(
        x=counts.index, y=counts.values,
        color=counts.index, color_discrete_map=COLORS,
        text=counts.values,
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(
        showlegend=False, xaxis_title="Sentimen", yaxis_title="Jumlah",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(t=20, b=20),
    )
    return fig

def make_trend(df: pd.DataFrame) -> go.Figure:
    df2 = df.copy()
    # Kolom datetime bisa "Datetime" (setelah rename) atau "datetime"
    dt_col = "Datetime" if "Datetime" in df2.columns else "datetime"
    df2["date"] = pd.to_datetime(df2[dt_col], errors="coerce").dt.date
    trend = (df2.groupby(["date","label"])
               .size().reset_index(name="count"))
    fig = px.line(
        trend, x="date", y="count", color="label",
        color_discrete_map=COLORS, markers=True,
    )
    fig.update_layout(
        xaxis_title="Tanggal", yaxis_title="Jumlah",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        legend_title="Sentimen", margin=dict(t=20, b=20),
    )
    return fig

def make_wordcloud(texts: pd.Series, title: str = ""):
    text = " ".join(texts.dropna().astype(str))
    if not text.strip():
        return None
    wc = WordCloud(
        width=800, height=400, background_color="white",
        max_words=150, colormap="viridis",
        collocations=False,
    ).generate(text)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=14, fontweight="bold", pad=10)
    plt.tight_layout()
    return fig

def make_confusion_matrix(cm, labels):
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=labels, yticklabels=labels, ax=ax,
                linewidths=0.5)
    ax.set_xlabel("Prediksi"); ax.set_ylabel("Aktual")
    plt.tight_layout()
    return fig


# ═══════════════════════════════════════════════════════════════════════════════
# HALAMAN DASHBOARD
# ═══════════════════════════════════════════════════════════════════════════════
def halaman_dashboard():
    st.markdown("""
    <div class='banner'>
      <h1>🏠 Dashboard</h1>
      <p>Ringkasan data sentimen Program Makan Bergizi Gratis</p>
    </div>""", unsafe_allow_html=True)

    df = db.get_dataset()

    if df.empty:
        st.info("📭 Belum ada data. Silakan import dataset terlebih dahulu.")
        return

    counts = df["label"].value_counts()
    total  = len(df)
    pos    = counts.get("Positif", 0)
    net    = counts.get("Netral",  0)
    neg    = counts.get("Negatif", 0)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("📊 Total Data",    f"{total:,}")
    c2.metric("✅ Positif",       f"{pos:,}",
              f"{pos/total*100:.1f}%")
    c3.metric("⚖️ Netral",        f"{net:,}",
              f"{net/total*100:.1f}%")
    c4.metric("❌ Negatif",       f"{neg:,}",
              f"{neg/total*100:.1f}%")

    st.markdown("<br>", unsafe_allow_html=True)

    col_pie, col_bar = st.columns(2)
    with col_pie:
        st.subheader("Distribusi Sentimen")
        st.plotly_chart(make_pie(counts), use_container_width=True)
    with col_bar:
        st.subheader("Jumlah per Label")
        st.plotly_chart(make_bar(counts), use_container_width=True)

    st.subheader("📈 Tren Sentimen Harian")
    st.plotly_chart(make_trend(df), use_container_width=True)

    st.subheader("🗃️ Tabel Data Sentimen")
    label_filter = st.selectbox("Filter Label", ["Semua","Positif","Netral","Negatif"])
    view = df if label_filter == "Semua" else df[df["label"] == label_filter]
    st.dataframe(
        view[["Username","Datetime","Text","label"]].rename(columns={
            "Text":"Teks","label":"Label",
        }),
        use_container_width=True, height=340,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# HALAMAN KELOLA DATABASE (SQLite — tanpa XAMPP)
# ═══════════════════════════════════════════════════════════════════════════════
def halaman_database():
    st.markdown("""
    <div class='banner'>
      <h1>🗄️ Kelola Database</h1>
      <p>Database SQLite lokal — tidak perlu XAMPP / server MySQL</p>
    </div>""", unsafe_allow_html=True)

    stats = db.get_db_stats()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("💾 Ukuran File", f"{stats['size_kb']:.1f} KB")
    c2.metric("👤 Users", f"{stats['users']:,}")
    c3.metric("📋 Data Sentimen", f"{stats['dataset_sentimen']:,}")
    c4.metric("📊 Hasil Evaluasi", f"{stats['hasil_evaluasi']:,}")

    st.caption(f"📍 Lokasi file aktif: `{stats['path']}`")

    ok, msg = db.test_connection()
    if ok:
        st.success(f"🟢 {msg}")
    else:
        st.error(f"🔴 {msg}")

    st.markdown("---")

    tab_upload, tab_backup, tab_reset = st.tabs(
        ["📤 Upload Database", "⬇️ Backup / Download", "♻️ Reset Database"]
    )

    # ── Upload / ganti file database ────────────────────────────────────
    with tab_upload:
        st.subheader("Upload File Database (.sqlite / .db)")
        st.write(
            "Punya file database SQLite dari komputer/perangkat lain? "
            "Upload di sini untuk menggantikan database yang sedang aktif. "
            "Database lama akan otomatis dicadangkan (`.bak-tanggaljam`) "
            "sebelum ditimpa."
        )
        up_db = st.file_uploader(
            "Pilih file database", type=["sqlite", "db", "sqlite3"],
            key="upload_db_file",
        )
        if up_db is not None:
            st.info(f"File dipilih: **{up_db.name}** ({up_db.size/1024:.1f} KB)")
            konfirmasi = st.checkbox(
                "Saya paham data yang sedang aktif akan digantikan oleh file ini."
            )
            if st.button("🚀 Ganti Database Sekarang", disabled=not konfirmasi,
                        use_container_width=True):
                with st.spinner("Mengganti database…"):
                    ok, msg = db.replace_db_bytes(up_db.getvalue())
                if ok:
                    st.success(f"✅ {msg}")
                    st.rerun()
                else:
                    st.error(f"❌ Gagal: {msg}")

    # ── Backup / download ───────────────────────────────────────────────
    with tab_backup:
        st.subheader("Download / Backup Database Saat Ini")
        st.write(
            "Unduh file database aktif sebagai cadangan, atau untuk dipindahkan "
            "ke komputer lain (tinggal upload lagi lewat tab **Upload Database**)."
        )
        try:
            db_bytes = db.get_db_bytes()
            st.download_button(
                "⬇️ Download Database (.sqlite)",
                data=db_bytes,
                file_name=f"db_sentimen_mbg_{datetime_mod.now():%Y%m%d_%H%M%S}.sqlite",
                mime="application/octet-stream",
                use_container_width=True,
            )
        except FileNotFoundError:
            st.warning("File database belum ada.")

    # ── Reset ────────────────────────────────────────────────────────────
    with tab_reset:
        st.subheader("Reset Database ke Kondisi Awal")
        st.warning(
            "⚠️ Semua data (dataset sentimen, hasil evaluasi, dan pengguna) "
            "akan dihapus. Akun **admin/admin123** akan dibuat ulang."
        )
        konfirmasi_reset = st.checkbox("Saya yakin ingin mereset database ini.")
        if st.button("♻️ Reset Sekarang", disabled=not konfirmasi_reset,
                    use_container_width=True):
            with st.spinner("Mereset database…"):
                ok, msg = db.reset_db()
            if ok:
                st.success(f"✅ {msg}")
                st.rerun()
            else:
                st.error(f"❌ Gagal: {msg}")


# ═══════════════════════════════════════════════════════════════════════════════
# HALAMAN IMPORT DATASET
# ═══════════════════════════════════════════════════════════════════════════════
def halaman_import():
    st.markdown("""
    <div class='banner'>
      <h1>📤 Import Dataset</h1>
      <p>Upload file CSV atau Excel ke database</p>
    </div>""", unsafe_allow_html=True)

    n_exist = db.count_dataset()
    if n_exist > 0:
        st.warning(f"⚠️ Database sudah berisi **{n_exist:,}** baris data.")
        hapus = st.checkbox("Hapus data lama sebelum import ulang")
    else:
        hapus = False

    uploaded = st.file_uploader(
        "Pilih file CSV atau Excel",
        type=["csv","xlsx","xls"],
    )

    if uploaded:
        try:
            if uploaded.name.endswith(".csv"):
                df_up = pd.read_csv(uploaded)
            else:
                df_up = pd.read_excel(uploaded)
        except Exception as e:
            st.error(f"Gagal membaca file: {e}"); return

        st.subheader("Preview Data (5 baris pertama)")
        st.dataframe(df_up.head(), use_container_width=True)
        st.caption(f"Total baris: {len(df_up):,} | Kolom: {list(df_up.columns)}")

        required = {"Username","Datetime","Text","skor_sentimen",
                    "n_kata_positif","n_kata_negatif","label"}
        missing  = required - set(df_up.columns)
        if missing:
            st.error(f"Kolom berikut tidak ditemukan: {missing}")
            return

        if st.button("💾 Simpan ke Database", use_container_width=True):
            with st.spinner("Menyimpan data…"):
                if hapus:
                    msg = db.delete_dataset()
                    if msg != "Sukses":
                        st.error(f"Gagal hapus data lama: {msg}"); return
                    st.success("Data lama berhasil dihapus.")

                n, msg = db.insert_dataset(df_up)
                if msg == "Sukses":
                    st.success(f"✅ {n:,} baris berhasil disimpan ke database!")
                else:
                    st.error(f"Gagal: {msg}")
    else:
        # Tampilkan contoh format
        st.info("Format kolom yang diharapkan:")
        sample = pd.DataFrame({
            "Username":       ["user_001"],
            "Datetime":       ["2025-01-01 10:00:00"],
            "Text":           ["Program MBG sangat bermanfaat"],
            "skor_sentimen":  [0.8],
            "n_kata_positif": [2],
            "n_kata_negatif": [0],
            "label":          ["Positif"],
        })
        st.dataframe(sample, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# HALAMAN DATA SENTIMEN
# ═══════════════════════════════════════════════════════════════════════════════
def halaman_data():
    st.markdown("""
    <div class='banner'>
      <h1>📋 Data Sentimen</h1>
      <p>Tampilkan dan filter seluruh data dari database</p>
    </div>""", unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    label = col1.selectbox("Filter Label", ["Semua","Positif","Netral","Negatif"])
    tgl_awal  = col2.date_input("Dari Tanggal", value=None)
    tgl_akhir = col3.date_input("Sampai Tanggal", value=None)

    df = db.get_dataset_filtered(
        label=label,
        tgl_awal=tgl_awal  if tgl_awal  else None,
        tgl_akhir=tgl_akhir if tgl_akhir else None,
    )

    if df.empty:
        st.info("Tidak ada data yang cocok dengan filter.")
        return

    st.caption(f"Menampilkan **{len(df):,}** data")
    st.dataframe(
        df[["id","Username","Datetime","Text","skor_sentimen",
            "n_kata_positif","n_kata_negatif","label"]],
        use_container_width=True, height=440,
    )

    # Download
    csv = df.to_csv(index=False).encode("utf-8")
    st.download_button("⬇️ Download CSV", csv,
                       file_name="data_sentimen.csv", mime="text/csv")


# ═══════════════════════════════════════════════════════════════════════════════
# HALAMAN PREPROCESSING
# ═══════════════════════════════════════════════════════════════════════════════
def halaman_preprocessing():
    st.markdown("""
    <div class='banner'>
      <h1>🔧 Preprocessing Teks</h1>
      <p>Lihat tahapan preprocessing dan hasil akhir pada dataset</p>
    </div>""", unsafe_allow_html=True)

    tab1, tab2 = st.tabs(["🔍 Demo Per-Teks", "📋 Hasil pada Dataset"])

    with tab1:
        st.subheader("Demo Preprocessing")
        contoh = st.text_area(
            "Masukkan teks:",
            value="Program MBG yang diluncurkan @pemerintah sangat membantu "
                  "anak-anak kurang mampu! #MakanBergizi #GiziGratis 🍱 "
                  "https://berita.com/mbg-2025",
            height=100,
        )
        if st.button("🔄 Proses"):
            steps = preprocess_with_steps(contoh)
            for step, result in steps.items():
                col_step, col_result = st.columns([1, 3])
                col_step.markdown(f"**{step}**")
                col_result.code(result if result else "(kosong)")

    with tab2:
        st.subheader("Preprocessing pada Dataset")
        df = db.get_dataset()
        if df.empty:
            st.info("Import dataset terlebih dahulu.")
            return

        n = st.slider("Jumlah baris yang diproses", 10, min(500, len(df)), 50)
        df_sample = df.head(n).copy()

        if st.button("▶️ Jalankan Preprocessing"):
            with st.spinner("Memproses teks…"):
                df_sample = preprocess_dataframe(df_sample, "Text")

            show = df_sample[["Text","text_clean","label"]].rename(columns={
                "Text":"Teks Asli","text_clean":"Hasil Preprocessing","label":"Label"
            })
            st.dataframe(show, use_container_width=True, height=400)

            csv = show.to_csv(index=False).encode("utf-8")
            st.download_button("⬇️ Download Hasil", csv,
                               file_name="hasil_preprocessing.csv",
                               mime="text/csv")


# ═══════════════════════════════════════════════════════════════════════════════
# HALAMAN TRAINING MODEL
# ═══════════════════════════════════════════════════════════════════════════════
def halaman_training():
    st.markdown("""
    <div class='banner'>
      <h1>🤖 Training Model</h1>
      <p>Latih SVM, Random Forest, dan Naive Bayes dengan TF-IDF</p>
    </div>""", unsafe_allow_html=True)

    df = db.get_dataset()
    if df.empty:
        st.warning("Import dataset terlebih dahulu."); return

    st.info(f"Dataset tersedia: **{len(df):,} baris**")

    with st.expander("⚙️ Parameter Training"):
        test_size = st.slider("Proporsi data uji (%)", 10, 40, 20) / 100
        st.caption(f"Data latih: {100*(1-test_size):.0f}% | Data uji: {100*test_size:.0f}%")

    if ml.models_trained():
        st.success("✅ Model sudah pernah dilatih. Anda bisa melatih ulang.")

    if st.button("🚀 Mulai Training", use_container_width=True):
        with st.spinner("Melatih model… (mungkin beberapa menit)"):
            results = ml.train_models(df, test_size=test_size)

        st.session_state.train_results = results
        st.session_state.best_model    = ml.best_model_name(results)

        # Simpan ke database
        for nama, r in results.items():
            db.save_evaluasi(nama, r["accuracy"], r["precision"],
                             r["recall"], r["f1"])

        st.success("✅ Training selesai! Semua model berhasil dilatih.")
        st.balloons()

        # Ringkasan cepat
        summary = pd.DataFrame({
            k: {
                "Accuracy":  f"{v['accuracy']:.4f}",
                "Precision": f"{v['precision']:.4f}",
                "Recall":    f"{v['recall']:.4f}",
                "F1-Score":  f"{v['f1']:.4f}",
            } for k, v in results.items()
        }).T
        st.subheader("Ringkasan Hasil")
        st.dataframe(summary, use_container_width=True)
        st.info(f"🏆 Model terbaik: **{st.session_state.best_model}**")


# ═══════════════════════════════════════════════════════════════════════════════
# HALAMAN EVALUASI MODEL
# ═══════════════════════════════════════════════════════════════════════════════
def halaman_evaluasi():
    st.markdown("""
    <div class='banner'>
      <h1>📊 Evaluasi Model</h1>
      <p>Confusion matrix, classification report, dan perbandingan model</p>
    </div>""", unsafe_allow_html=True)

    results = st.session_state.get("train_results")

    if not results:
        # Coba ambil dari DB
        df_eval = db.get_evaluasi()
        if not df_eval.empty:
            st.subheader("Riwayat Evaluasi dari Database")
            st.dataframe(
                df_eval[["nama_model","accuracy","precision_score",
                          "recall","f1_score","tanggal_evaluasi"]],
                use_container_width=True,
                 hide_index=True,
            )
        else:
            st.info("Latih model terlebih dahulu di halaman Training Model.")
        return

    best = st.session_state.best_model
    st.success(f"🏆 Model terbaik sesi ini: **{best}**")

    # Tabel perbandingan
    compare = pd.DataFrame({
        k: {
            "Accuracy":  v["accuracy"],
            "Precision": v["precision"],
            "Recall":    v["recall"],
            "F1-Score":  v["f1"],
        } for k, v in results.items()
    }).T.reset_index().rename(columns={"index": "Model"})

    st.subheader("📋 Perbandingan Metrik Evaluasi")
    st.dataframe(compare, use_container_width=True)

    # Bar chart perbandingan
    fig_compare = px.bar(
        compare.melt(id_vars="Model", var_name="Metrik", value_name="Nilai"),
        x="Model", y="Nilai", color="Metrik",
        barmode="group", text_auto=".3f",
        title="Perbandingan Metrik Antar Model",
    )
    fig_compare.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(fig_compare, use_container_width=True)

    # Detail per model
    st.subheader("🔎 Detail Setiap Model")
    tabs = st.tabs(list(results.keys()))
    for tab, (name, r) in zip(tabs, results.items()):
        with tab:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Accuracy",  f"{r['accuracy']:.4f}")
            c2.metric("Precision", f"{r['precision']:.4f}")
            c3.metric("Recall",    f"{r['recall']:.4f}")
            c4.metric("F1-Score",  f"{r['f1']:.4f}")

            col_rep, col_cm = st.columns([1, 1])
            with col_rep:
                st.text("Classification Report:")
                st.code(r["report"], language=None)
            with col_cm:
                st.text("Confusion Matrix:")
                fig_cm = make_confusion_matrix(r["cm"], r["labels"])
                st.pyplot(fig_cm)
                plt.close()


# ═══════════════════════════════════════════════════════════════════════════════
# HALAMAN PREDIKSI
# ═══════════════════════════════════════════════════════════════════════════════
SENTIMEN_EMOJI = {"Positif": "✅", "Netral": "⚖️", "Negatif": "❌"}
SENTIMEN_COLOR = {"Positif": "#16a34a", "Netral": "#2563eb", "Negatif": "#dc2626"}

def halaman_prediksi():
    st.markdown("""
    <div class='banner'>
      <h1>🔮 Klasifikasi Sentimen</h1>
      <p>Masukkan opini baru dan lihat hasil klasifikasi</p>
    </div>""", unsafe_allow_html=True)

    if not ml.models_trained():
        st.warning("Model belum dilatih. Latih model terlebih dahulu.")
        return

    model_choice = st.selectbox(
        "Pilih Model",
        ["SVM", "Random Forest", "Naive Bayes"],
    )

    teks_input = st.text_area(
        "Masukkan teks opini:",
        height=120,
        placeholder="Contoh: Program makan bergizi gratis sangat membantu murid SD di pelosok...",
    )

    if st.button("🔮 Klasifikasi Sekarang", use_container_width=True):
        if not teks_input.strip():
            st.error("Teks tidak boleh kosong."); return

        with st.spinner("Menganalisis sentimen…"):
            result = ml.predict_text(teks_input, model_choice)

        if "error" in result:
            st.error(result["error"]); return

        pred  = result["prediksi"]
        emoji = SENTIMEN_EMOJI.get(pred, "❓")
        color = SENTIMEN_COLOR.get(pred, "#888")

        st.markdown(f"""
        <div style='background:linear-gradient(135deg,#1e2a4a,#2d3b6b);
                    border-radius:14px;padding:24px;border:2px solid {color};
                    margin:16px 0;'>
          <div style='font-size:.85rem;color:#aaa;'>Hasil Klasifikasi ({result["model"]})</div>
          <div style='font-size:2.5rem;font-weight:800;color:{color};margin:8px 0;'>
            {emoji} {pred}
          </div>
        </div>
        """, unsafe_allow_html=True)

        col_orig, col_clean = st.columns(2)
        col_orig.markdown("**Teks Asli**")
        col_orig.info(result["teks_asli"])
        col_clean.markdown("**Setelah Preprocessing**")
        col_clean.info(result["teks_bersih"] or "(kosong setelah preprocessing)")

        if result.get("probabilitas"):
            st.subheader("Probabilitas Kelas")
            proba = result["probabilitas"]
            fig_p = px.bar(
                x=list(proba.keys()), y=list(proba.values()),
                color=list(proba.keys()), color_discrete_map=COLORS,
                text=[f"{v:.2%}" for v in proba.values()],
                range_y=[0, 1],
            )
            fig_p.update_layout(
                showlegend=False,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig_p, use_container_width=True)

        with st.expander("🔍 Lihat Tahapan Preprocessing"):
            for step, val in result["langkah"].items():
                c1, c2 = st.columns([1,3])
                c1.markdown(f"**{step}**")
                c2.code(val if val else "(kosong)")


# ═══════════════════════════════════════════════════════════════════════════════
# HALAMAN VISUALISASI (terpisah, diakses dari Dashboard dan Evaluasi)
# tapi juga bisa dipakai sebagai sub-tab
# ═══════════════════════════════════════════════════════════════════════════════
def section_visualisasi_wordcloud(df: pd.DataFrame):
    st.subheader("☁️ Word Cloud")
    if "text_clean" not in df.columns:
        df = preprocess_dataframe(df, "text")

    tab_all, tab_pos, tab_net, tab_neg = st.tabs(
        ["Semua", "Positif", "Netral", "Negatif"]
    )
    pairs = [
        (tab_all, df["text_clean"],                               "Semua Sentimen"),
        (tab_pos, df[df["label"]=="Positif"]["text_clean"],       "Sentimen Positif"),
        (tab_net, df[df["label"]=="Netral"]["text_clean"],        "Sentimen Netral"),
        (tab_neg, df[df["label"]=="Negatif"]["text_clean"],       "Sentimen Negatif"),
    ]
    for tab, texts, title in pairs:
        with tab:
            fig = make_wordcloud(texts, title)
            if fig:
                st.pyplot(fig); plt.close()
            else:
                st.info("Tidak ada teks cukup untuk wordcloud.")


# ═══════════════════════════════════════════════════════════════════════════════
# ROUTING UTAMA
# ═══════════════════════════════════════════════════════════════════════════════
def main():
    if not st.session_state.logged_in:
        halaman_login()
        return

    menu = render_sidebar()

    if   menu == "🏠 Dashboard":           halaman_dashboard()
    elif menu == "🗄️ Kelola Database":     halaman_database()
    elif menu == "📤 Import Dataset":      halaman_import()
    elif menu == "📋 Data Sentimen":       halaman_data()
    elif menu == "🔧 Preprocessing":       halaman_preprocessing()
    elif menu == "🤖 Training Model":      halaman_training()
    elif menu == "📊 Evaluasi Model":      halaman_evaluasi()
    elif menu == "🔮 Klasifikasi Sentimen":   halaman_prediksi()


if __name__ == "__main__":
    main()
