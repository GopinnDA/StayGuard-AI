import os
import pandas as pd
import streamlit as st
from utils.predictor import (
    load_feature_config,
    load_artifacts,
    predict_cancellation,
    get_risk_profile,
)

st.set_page_config(
    page_title="StayGuard AI — Hotel Cancellation Intelligence",
    page_icon="🏨",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "results")


def get_palette(dark_mode: bool):
    if dark_mode:
        return {
            "bg_main": "#0B1120",
            "bg_sidebar": "#0F172A",
            "bg_card": "#111827",
            "bg_input": "#1E293B",
            "text_primary": "#F8FAFC",
            "text_secondary": "#94A3B8",
            "border": "#1F2937",
            "accent": "#38BDF8",
            "accent_soft": "rgba(56, 189, 248, 0.14)",
            "hero_grad": "linear-gradient(135deg, #0F172A 0%, #1E3A5F 55%, #0C4A6E 100%)",
            "shadow": "0 8px 24px rgba(0, 0, 0, 0.35)",
        }
    return {
        "bg_main": "#F8FAFC",
        "bg_sidebar": "#FFFFFF",
        "bg_card": "#FFFFFF",
        "bg_input": "#FFFFFF",
        "text_primary": "#0F172A",
        "text_secondary": "#475569",
        "border": "#E2E8F0",
        "accent": "#0F4C81",
        "accent_soft": "rgba(15, 76, 129, 0.08)",
        "hero_grad": "linear-gradient(135deg, #0F2942 0%, #0F4C81 55%, #1D6FA5 100%)",
        "shadow": "0 6px 20px rgba(15, 23, 42, 0.06)",
    }


def apply_custom_css(p: dict):
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"] {{
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
        }}

        [data-testid="stAppViewContainer"], .stApp {{
            background-color: {p['bg_main']};
            color: {p['text_primary']};
        }}

        [data-testid="stHeader"] {{
            background-color: transparent;
        }}

        [data-testid="stSidebar"] {{
            background-color: {p['bg_sidebar']};
            border-right: 1px solid {p['border']};
        }}

        [data-testid="stSidebar"] * {{
            color: {p['text_primary']};
        }}

        .block-container {{
            padding-top: 2rem;
            padding-bottom: 3rem;
            max-width: 1220px;
        }}

        h1, h2, h3, h4 {{
            color: {p['text_primary']} !important;
            letter-spacing: -0.02em;
        }}

        p, label, .stMarkdown, .stCaption {{
            color: {p['text_primary']};
        }}

        /* Hero Banner */
        .hero-box {{
            background: {p['hero_grad']};
            border-radius: 18px;
            padding: 2rem 2.25rem;
            color: #FFFFFF !important;
            box-shadow: {p['shadow']};
            margin-bottom: 1.5rem;
            border: 1px solid rgba(255,255,255,0.08);
        }}
        .hero-badge {{
            display: inline-block;
            background: rgba(255, 255, 255, 0.16);
            color: #E0F2FE !important;
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            padding: 0.3rem 0.75rem;
            border-radius: 999px;
            margin-bottom: 0.8rem;
            text-transform: uppercase;
        }}
        .hero-title {{
            font-size: 1.95rem;
            font-weight: 800;
            margin: 0 0 0.5rem 0;
            color: #FFFFFF !important;
            line-height: 1.2;
        }}
        .hero-sub {{
            font-size: 0.98rem;
            color: rgba(255, 255, 255, 0.86) !important;
            margin: 0;
            max-width: 760px;
            line-height: 1.6;
        }}

        /* KPI & Info Cards */
        .kpi-card {{
            background: {p['bg_card']};
            border: 1px solid {p['border']};
            border-top: 3px solid {p['accent']};
            border-radius: 14px;
            padding: 1.15rem 1.25rem;
            box-shadow: {p['shadow']};
            height: 100%;
        }}
        .kpi-label {{
            font-size: 0.78rem;
            font-weight: 600;
            color: {p['text_secondary']} !important;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 0.35rem;
        }}
        .kpi-value {{
            font-size: 1.65rem;
            font-weight: 800;
            color: {p['text_primary']} !important;
            line-height: 1.15;
        }}
        .kpi-note {{
            font-size: 0.8rem;
            color: {p['text_secondary']} !important;
            margin-top: 0.3rem;
        }}

        .panel-card {{
            background: {p['bg_card']};
            border: 1px solid {p['border']};
            border-radius: 16px;
            padding: 1.4rem 1.5rem;
            box-shadow: {p['shadow']};
            margin-bottom: 1.25rem;
        }}
        .panel-title {{
            font-size: 1.05rem;
            font-weight: 700;
            color: {p['text_primary']} !important;
            margin: 0 0 0.55rem 0;
        }}
        .panel-text {{
            font-size: 0.92rem;
            color: {p['text_secondary']} !important;
            line-height: 1.65;
            margin: 0;
        }}

        /* Form Styling */
        [data-testid="stForm"] {{
            background: {p['bg_card']};
            border: 1px solid {p['border']};
            border-radius: 16px;
            padding: 1.5rem 1.6rem;
            box-shadow: {p['shadow']};
        }}

        /* Result Card */
        .result-card {{
            background: {p['bg_card']};
            border: 1px solid {p['border']};
            border-radius: 16px;
            padding: 1.5rem;
            box-shadow: {p['shadow']};
            margin-top: 1rem;
        }}
        .risk-pill {{
            display: inline-block;
            font-size: 0.82rem;
            font-weight: 700;
            padding: 0.35rem 0.9rem;
            border-radius: 999px;
            letter-spacing: 0.03em;
        }}
        .risk-high {{ background: rgba(239, 68, 68, 0.16); color: #EF4444 !important; border: 1px solid rgba(239, 68, 68, 0.35); }}
        .risk-mid  {{ background: rgba(245, 158, 11, 0.16); color: #F59E0B !important; border: 1px solid rgba(245, 158, 11, 0.35); }}
        .risk-low  {{ background: rgba(16, 185, 129, 0.16); color: #10B981 !important; border: 1px solid rgba(16, 185, 129, 0.35); }}

        .action-item {{
            background: {p['accent_soft']};
            border-left: 3px solid {p['accent']};
            border-radius: 8px;
            padding: 0.65rem 0.95rem;
            margin-bottom: 0.5rem;
            font-size: 0.9rem;
            color: {p['text_primary']} !important;
        }}

        /* Tabs */
        button[data-baseweb="tab"] {{
            font-weight: 600;
            color: {p['text_secondary']} !important;
        }}
        button[data-baseweb="tab"][aria-selected="true"] {{
            color: {p['accent']} !important;
        }}

        /* Primary Button */
        button[kind="primary"] {{
            border-radius: 10px !important;
            font-weight: 700 !important;
            padding: 0.55rem 1.2rem !important;
            color: #FFFFFF !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def safe_index(options, value, fallback=0):
    return options.index(value) if value in options else fallback


@st.cache_resource
def init_models():
    return load_artifacts()


@st.cache_data
def init_config():
    return load_feature_config()


@st.cache_data
def load_comparison_table():
    csv_path = os.path.join(RESULTS_DIR, "model_comparison.csv")
    if os.path.exists(csv_path):
        return pd.read_csv(csv_path)
    return None


config = init_config()
preprocessor, models = init_models()
comparison_df = load_comparison_table()

# ======================== SIDEBAR ========================
with st.sidebar:
    st.markdown("### 🏨 StayGuard AI")
    st.caption("Hotel Cancellation Intelligence")
    dark_mode = st.toggle("🌙 Mode Gelap", value=False)
    st.divider()
    page = st.radio(
        "Menu Utama",
        ["🏠 Overview", "🔮 Prediksi Risiko", "📊 Model Analytics", "ℹ️ Tentang Proyek"],
        label_visibility="collapsed",
    )
    st.divider()
    st.caption("UAP Pembelajaran Mesin • UMM")

palette = get_palette(dark_mode)
apply_custom_css(palette)

# ======================== HALAMAN 1: OVERVIEW ========================
if page == "🏠 Overview":
    st.markdown(
        """
        <div class="hero-box">
            <div class="hero-badge">Travel & Hospitality AI • Deep Learning</div>
            <div class="hero-title">StayGuard AI — Prediksi Pembatalan Reservasi Hotel</div>
            <div class="hero-sub">
                Platform analitik prediktif untuk mendeteksi risiko pembatalan kamar sejak tamu melakukan
                pemesanan menggunakan perbandingan <b>Feedforward Neural Network (FNN)</b>, <b>XGBoost</b>,
                dan <b>Random Forest</b>.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    best_acc = f"{comparison_df['Accuracy'].max() * 100:.2f}%" if comparison_df is not None else "81.17%"
    best_auc = f"{comparison_df['ROC-AUC'].max():.4f}" if comparison_df is not None else "0.8428"

    c1, c2, c3, c4 = st.columns(4)
    kpis = [
        ("Dataset Bersih", f"{config['dataset_rows_cleaned']:,}", "Rekam reservasi unik"),
        ("Fitur Prediktif", f"{len(config['all_features'])} Kolom", "Bebas data leakage"),
        ("Akurasi Terbaik", best_acc, "Model FNN (Test Set)"),
        ("ROC-AUC Terbaik", best_auc, "Model XGBoost (Test Set)"),
    ]
    for col, (label, val, note) in zip([c1, c2, c3, c4], kpis):
        col.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">{label}</div>
                <div class="kpi-value">{val}</div>
                <div class="kpi-note">{note}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.write("")
    left, right = st.columns([1.15, 1])
    with left:
        st.markdown(
            """
            <div class="panel-card">
                <div class="panel-title">🎯 Nilai Bisnis untuk Manajemen Hotel</div>
                <div class="panel-text">
                    Pembatalan mendadak (<i>last-minute cancellation</i>) menyebabkan kamar kosong dan
                    hilangnya potensi pendapatan. Dengan memprediksi risiko batal lebih awal, hotel dapat
                    menerapkan kebijakan <b>deposit selektif</b>, mengirim <b>pengingat H-7 otomatis</b>,
                    serta mengoptimalkan strategi <i>overbooking</i> secara terukur.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with right:
        st.markdown(
            """
            <div class="panel-card">
                <div class="panel-title">⚙️ Pipeline Pemodelan</div>
                <div class="panel-text">
                    Data mentah <b>119.390 baris</b> dibersihkan dari duplikat, anomali tamu/harga,
                    dan kolom bocor (<code>reservation_status</code>). Pembagian data dilakukan secara
                    <i>stratified</i> <b>80% Train / 10% Validation / 10% Test</b>.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if comparison_df is not None:
        st.subheader("Ringkasan Performa 3 Model (Held-Out Test Set)")
        st.dataframe(comparison_df, hide_index=True)

# ======================== HALAMAN 2: PREDIKSI ========================
elif page == "🔮 Prediksi Risiko":
    st.markdown(
        """
        <div class="hero-box">
            <div class="hero-badge">Real-Time Risk Simulator</div>
            <div class="hero-title">Simulasi Risiko Pembatalan Reservasi</div>
            <div class="hero-sub">
                Isi profil pemesanan kamar atau gunakan tombol preset cepat di bawah untuk melihat
                prediksi probabilitas batal dan rekomendasi tindakan operasional hotel.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Preset 1-klik untuk mempermudah demo
    if "preset" not in st.session_state:
        st.session_state["preset"] = "normal"

    pcol1, pcol2, pcol3, pcol4 = st.columns([1, 1, 1, 1.5])
    if pcol1.button("⚡ Preset: Risiko Tinggi"):
        st.session_state["preset"] = "high"
    if pcol2.button("✅ Preset: Risiko Rendah"):
        st.session_state["preset"] = "low"
    if pcol3.button("🔄 Reset Default"):
        st.session_state["preset"] = "normal"

    preset_mode = st.session_state["preset"]
    defaults = {
        "normal": dict(hotel="City Hotel", month="July", lead=45, wkend=1, wk=2, adr=100.0, adults=2, children=0, rep=0, prev_c=0, seg="Online TA", cust="Transient", meal="BB", dep="No Deposit", park=0, req=1),
        "high": dict(hotel="City Hotel", month="August", lead=260, wkend=2, wk=4, adr=165.0, adults=2, children=0, rep=0, prev_c=2, seg="Online TA", cust="Transient", meal="BB", dep="Non Refund", park=0, req=0),
        "low": dict(hotel="Resort Hotel", month="November", lead=5, wkend=1, wk=1, adr=85.0, adults=2, children=1, rep=1, prev_c=0, seg="Direct", cust="Transient", meal="BB", dep="No Deposit", park=1, req=3),
    }[preset_mode]

    model_choice = st.selectbox(
        "Pilih Model AI Utama",
        list(models.keys()),
        index=0,
        help="FNN unggul di Akurasi & F1-Score, XGBoost unggul di ROC-AUC & kecepatan, Random Forest unggul di Precision.",
    )

    opts = config["categorical_options"]

    with st.form("booking_form"):
        st.markdown("#### 1. Detail Menginap & Waktu")
        c1, c2, c3 = st.columns(3)
        hotel = c1.selectbox("Tipe Hotel", opts["hotel"], index=safe_index(opts["hotel"], defaults["hotel"]))
        arrival_month = c2.selectbox("Bulan Kedatangan", opts["arrival_date_month"], index=safe_index(opts["arrival_date_month"], defaults["month"]))
        lead_time = c3.number_input("Lead Time (hari sebelum check-in)", min_value=0, max_value=750, value=defaults["lead"])

        c4, c5, c6 = st.columns(3)
        weekend_nights = c4.number_input("Malam Akhir Pekan", min_value=0, max_value=20, value=defaults["wkend"])
        week_nights = c5.number_input("Malam Hari Kerja", min_value=0, max_value=40, value=defaults["wk"])
        adr = c6.number_input("Harga per Malam / ADR (EUR)", min_value=0.0, max_value=2000.0, value=defaults["adr"], step=5.0)

        st.markdown("#### 2. Profil Tamu & Saluran Pemesanan")
        c7, c8, c9 = st.columns(3)
        adults = c7.number_input("Jumlah Dewasa", min_value=1, max_value=20, value=defaults["adults"])
        children = c8.number_input("Jumlah Anak-anak", min_value=0, max_value=10, value=defaults["children"])
        is_repeated = c9.selectbox("Tamu Berulang?", options=[0, 1], index=defaults["rep"], format_func=lambda x: "Ya" if x == 1 else "Tidak")

        c10, c11, c12 = st.columns(3)
        prev_cancel = c10.number_input("Riwayat Pembatalan Sebelumnya", min_value=0, max_value=30, value=defaults["prev_c"])
        market_segment = c11.selectbox("Segmen Pasar", opts["market_segment"], index=safe_index(opts["market_segment"], defaults["seg"]))
        customer_type = c12.selectbox("Tipe Pelanggan", opts["customer_type"], index=safe_index(opts["customer_type"], defaults["cust"]))

        st.markdown("#### 3. Paket, Deposit & Permintaan Khusus")
        c13, c14, c15, c16 = st.columns(4)
        meal = c13.selectbox("Paket Makan", opts["meal"], index=safe_index(opts["meal"], defaults["meal"]))
        deposit_type = c14.selectbox("Tipe Deposit", opts["deposit_type"], index=safe_index(opts["deposit_type"], defaults["dep"]))
        parking = c15.number_input("Slot Parkir Diminta", min_value=0, max_value=5, value=defaults["park"])
        special_req = c16.number_input("Permintaan Khusus", min_value=0, max_value=5, value=defaults["req"])

        st.write("")
        submitted = st.form_submit_button("🔍 Analisis Risiko Pembatalan", type="primary")

    if submitted:
        user_input = {
            "hotel": hotel,
            "arrival_date_month": arrival_month,
            "meal": meal,
            "market_segment": market_segment,
            "deposit_type": deposit_type,
            "customer_type": customer_type,
            "lead_time": lead_time,
            "stays_in_weekend_nights": weekend_nights,
            "stays_in_week_nights": week_nights,
            "adults": adults,
            "children": children,
            "is_repeated_guest": is_repeated,
            "previous_cancellations": prev_cancel,
            "adr": adr,
            "required_car_parking_spaces": parking,
            "total_of_special_requests": special_req,
        }

        pred_label, prob = predict_cancellation(
            user_input, model_choice, preprocessor, models, config["all_features"]
        )
        risk_title, alert_type, actions = get_risk_profile(prob)
        pill_cls = {"error": "risk-high", "warning": "risk-mid", "success": "risk-low"}[alert_type]
        status_text = "Berpotensi BATAL" if pred_label == 1 else "Kemungkinan CHECK-IN"

        st.markdown(
            f"""
            <div class="result-card">
                <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px; margin-bottom:1rem;">
                    <div>
                        <div class="kpi-label">Hasil Prediksi • {model_choice}</div>
                        <div style="font-size:1.55rem; font-weight:800;">{status_text}</div>
                    </div>
                    <span class="risk-pill {pill_cls}">{risk_title} • {prob*100:.2f}%</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.progress(min(max(prob, 0.0), 1.0))

        st.markdown("#### Rekomendasi Aksi Operasional")
        for act in actions:
            st.markdown(f'<div class="action-item">{act}</div>', unsafe_allow_html=True)

        with st.expander("📋 Lihat Perbandingan Prediksi Ketiga Model"):
            rows = []
            for m_name in models.keys():
                lbl, p_val = predict_cancellation(
                    user_input, m_name, preprocessor, models, config["all_features"]
                )
                rows.append({
                    "Model": m_name,
                    "Prediksi": "Batal" if lbl == 1 else "Tidak Batal",
                    "Probabilitas Batal (%)": round(p_val * 100, 2),
                })
            st.dataframe(pd.DataFrame(rows), hide_index=True)

# ======================== HALAMAN 3: ANALYTICS ========================
elif page == "📊 Model Analytics":
    st.markdown(
        """
        <div class="hero-box">
            <div class="hero-badge">Benchmark & Evaluation</div>
            <div class="hero-title">Evaluasi & Perbandingan Model AI</div>
            <div class="hero-sub">
                Analisis metrik klasifikasi, efisiensi komputasi, kurva ROC-AUC, confusion matrix,
                serta fitur paling berpengaruh pada data uji terpisah (8.697 sampel).
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    w1, w2, w3 = st.columns(3)
    winners = [
        ("🏆 Akurasi & F1 Terbaik", "FNN (Deep Learning)", "Acc 81.17% • F1 60.13% • 0.24 MB"),
        ("⚡ ROC-AUC & Tercepat", "XGBoost", "AUC 0.8428 • Train 1.86 dtk"),
        ("🎯 Precision Tertinggi", "Random Forest", "Precision 73.50% • Minim false alarm"),
    ]
    for col, (lbl, val, note) in zip([w1, w2, w3], winners):
        col.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">{lbl}</div>
                <div class="kpi-value" style="font-size:1.25rem;">{val}</div>
                <div class="kpi-note">{note}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.write("")
    if comparison_df is not None:
        st.subheader("Tabel Perbandingan Metrik")
        st.dataframe(comparison_df, hide_index=True)

    tab1, tab2, tab3, tab4 = st.tabs([
        "📈 Metrik & ROC-AUC",
        "🧩 Confusion Matrix",
        "🔥 Feature Importance & FNN",
        "🔎 Eksplorasi Data (EDA)",
    ])

    def show_img(filename, caption):
        path = os.path.join(RESULTS_DIR, filename)
        if os.path.exists(path):
            st.image(path, caption=caption)
        else:
            st.info(f"Grafik `{filename}` belum ditemukan di folder `results/`.")

    with tab1:
        col_a, col_b = st.columns(2)
        with col_a:
            show_img("metrics_bar_chart.png", "Perbandingan Metrik Evaluasi Antar Model")
        with col_b:
            show_img("roc_curves.png", "Kurva ROC-AUC Antar Model")

    with tab2:
        show_img("confusion_matrices.png", "Confusion Matrix pada Held-Out Test Set (8.697 Sampel)")

    with tab3:
        col_c, col_d = st.columns(2)
        with col_c:
            show_img("feature_importance.png", "Top 15 Fitur Paling Berpengaruh (XGBoost)")
        with col_d:
            show_img("fnn_training_history.png", "Kurva Training & Validation FNN")

    with tab4:
        col_e, col_f = st.columns(2)
        with col_e:
            show_img("eda_target_distribution.png", "Distribusi Kelas Target (is_canceled)")
        with col_f:
            show_img("eda_numeric_correlation.png", "Korelasi Fitur Numerik terhadap Pembatalan")
        show_img("eda_cancellation_patterns.png", "Pola Pembatalan pada Fitur Kunci")

# ======================== HALAMAN 4: ABOUT ========================
elif page == "ℹ️ Tentang Proyek":
    st.markdown(
        """
        <div class="hero-box">
            <div class="hero-badge">Academic Documentation</div>
            <div class="hero-title">Tentang StayGuard AI</div>
            <div class="hero-sub">
                Proyek Ujian Akhir Praktikum (UAP) Mata Kuliah Pembelajaran Mesin —
                Laboratorium Informatika, Universitas Muhammadiyah Malang.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    a1, a2 = st.columns(2)
    with a1:
        st.markdown(
            """
            <div class="panel-card">
                <div class="panel-title">📂 Dataset & Preprocessing</div>
                <div class="panel-text">
                    • <b>Sumber:</b> Hotel Booking Demand (Kaggle)<br>
                    • <b>Ukuran Awal:</b> 119.390 baris, 32 kolom<br>
                    • <b>Pembersihan:</b> Penghapusan kolom <i>data leakage</i> (<code>reservation_status</code>,
                    <code>reservation_status_date</code>), kolom <code>company</code>, baris 0 tamu, ADR anomali, dan duplikat.<br>
                    • <b>Fitur Akhir:</b> 16 fitur inti (6 kategorikal, 10 numerik) dengan <i>StandardScaler</i> & <i>OneHotEncoder</i>.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with a2:
        st.markdown(
            """
            <div class="panel-card">
                <div class="panel-title">🧠 Arsitektur & Teknologi</div>
                <div class="panel-text">
                    • <b>Deep Learning:</b> Feedforward Neural Network (TensorFlow/Keras, BatchNorm, Dropout, EarlyStopping)<br>
                    • <b>Tree Ensembles:</b> XGBoost & Random Forest (scikit-learn)<br>
                    • <b>Web App & Deployment:</b> Streamlit & Streamlit Community Cloud<br>
                    • <b>Split Data:</b> Stratified 80% Train / 10% Validation / 10% Test
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )