import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import streamlit as st
import pandas as pd
import numpy as np
import sqlite3
import tempfile
import pathlib
import plotly.express as px
import plotly.graph_objects as go

from src.data_processing import prepare_academic_dataset, filter_dataset
from src.topic_modeling import LDAModelTrainer, ModernBERTopicTrainer, compare_topic_models
from src.temporal_analysis import (
    build_topic_popularity_time_series,
    detect_changepoints_ruptures,
    forecast_topic_trend
)
from src.comparative_analysis import (
    analyze_university_topic_focus,
    analyze_discipline_topic_focus,
    classify_rising_falling_topics
)

st.set_page_config(
    page_title="Akademik Trend Analizi & Konu Modelleme Panel",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .metric-card {
        background-color: #1E293B;
        color: #F8FAFC;
        border-radius: 12px;
        padding: 18px 24px;
        border: 1px solid #334155;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
        text-align: center;
        margin-bottom: 15px;
    }
    .metric-val {
        font-size: 28px;
        font-weight: 700;
        color: #38BDF8;
    }
    .metric-label {
        font-size: 14px;
        color: #94A3B8;
        margin-top: 4px;
    }
    .section-header {
        border-left: 4px solid #38BDF8;
        padding-left: 12px;
        margin-top: 20px;
        margin-bottom: 15px;
        font-weight: 700;
        color: #0F172A;
    }
    .dataframe { border-radius: 8px; overflow: hidden; }
</style>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------
# DB column mapping
# -----------------------------------------------------------------
_COL_MAP = {
    'id': 'tez_id', 'title': 'baslik', 'abstract': 'ozet',
    'keywords': 'anahtar_kelimeler', 'year': 'yil',
    'first_author_department': 'disiplin',
    'first_author_university': 'universite'
}


def _read_db_table(conn) -> pd.DataFrame:
    cursor = conn.cursor()
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
    tables = [r[0] for r in cursor.fetchall()]
    if not tables:
        return None
    preferred = ["articles", "tezler", "thesis", "data"]
    table_name = next((t for t in preferred if t in tables), tables[0])
    df = pd.read_sql(f"SELECT * FROM {table_name}", conn)
    return df.rename(columns=_COL_MAP)


def _read_uploaded_file(uploaded_file) -> pd.DataFrame:
    name = uploaded_file.name.lower()
    try:
        if name.endswith(".csv"):
            df = pd.read_csv(uploaded_file)
            st.sidebar.success(f"CSV okundu ({len(df):,} satir)")
            return df
        elif name.endswith((".xlsx", ".xls")):
            df = pd.read_excel(uploaded_file)
            st.sidebar.success(f"Excel okundu ({len(df):,} satir)")
            return df
        elif name.endswith(".db"):
            raw = uploaded_file.read()
            with tempfile.NamedTemporaryFile(delete=False, suffix=".db") as tmp:
                tmp.write(raw)
                tmp_path = tmp.name
            try:
                conn = sqlite3.connect(tmp_path)
                df = _read_db_table(conn)
                conn.close()
            finally:
                os.unlink(tmp_path)
            if df is not None:
                st.sidebar.success(f"SQLite DB okundu ({len(df):,} satir)")
            return df
    except Exception as e:
        st.sidebar.error(f"Dosya okuma hatasi: {e}")
        return None


@st.cache_data(show_spinner="Varsayilan veri seti yukleniyor...")
def _load_default_data() -> pd.DataFrame:
    base = pathlib.Path(__file__).parent
    candidates = [
        base / "data" / "default.db",
        base / "data" / "akademik_tezler.db",
    ]
    for p in candidates:
        if p.exists():
            try:
                conn = sqlite3.connect(str(p))
                df = _read_db_table(conn)
                conn.close()
                if df is not None:
                    return df
            except Exception:
                continue
    return None


@st.cache_data(show_spinner="Metin on-isleme yapiliyor...")
def _cached_prepare(df_raw: pd.DataFrame) -> pd.DataFrame:
    return prepare_academic_dataset(df_raw)


# -----------------------------------------------------------------
# Session state init
# -----------------------------------------------------------------
if "df_raw" not in st.session_state:
    st.session_state["df_raw"] = None
if "loaded_file_name" not in st.session_state:
    st.session_state["loaded_file_name"] = None

st.title("🎓 Akademik Trend Analizi & Konu Modelleme Paneli")
st.markdown("### *Grup 2 – Konu Modelleme, Statistical Changepoint Detection ve Zaman Serisi Tahmini*")
st.markdown("---")

# -----------------------------------------------------------------
# Sidebar controls
# -----------------------------------------------------------------
st.sidebar.header("Veri & Model Ayarlari")
uploaded_file = st.sidebar.file_uploader(
    "Kendi Veri Setinizi Yukleyin (CSV / Excel / SQLite DB)",
    type=["csv", "xlsx", "xls", "db"]
)

st.sidebar.markdown("---")
st.sidebar.header("Konu Modelleme Parametreleri")
num_topics = st.sidebar.slider("Konu Sayisi (k)", min_value=3, max_value=10, value=5)
selected_model_type = st.sidebar.radio(
    "Modelleme Yaklasimi",
    ["Klasik LDA (Gensim)", "BERTopic (Modern Transformer)", "Her Iki Modeli Karsilastir"]
)

st.sidebar.markdown("---")
start_analysis = st.sidebar.button("Modeli Egit ve Analizi Baslat", use_container_width=True)
st.sidebar.markdown("---")

# -----------------------------------------------------------------
# Load data
# -----------------------------------------------------------------
if uploaded_file is not None:
    if st.session_state["loaded_file_name"] != uploaded_file.name:
        with st.spinner(f"'{uploaded_file.name}' okunuyor..."):
            df_loaded = _read_uploaded_file(uploaded_file)
        if df_loaded is not None:
            st.session_state["df_raw"] = df_loaded
            st.session_state["loaded_file_name"] = uploaded_file.name
        else:
            st.error("Dosya okunamadi. Gecerli bir CSV, Excel veya SQLite DB yukleyin.")
            st.stop()
    df_raw = st.session_state["df_raw"]
else:
    if st.session_state["df_raw"] is None or st.session_state["loaded_file_name"] is not None:
        df_default = _load_default_data()
        if df_default is None:
            st.sidebar.warning("Varsayilan DB bulunamadi — lutfen dosya yukleyin.")
            st.warning("Veri bulunamadi. Sol panelden dosyanizi yukleyin.")
            st.stop()
        st.session_state["df_raw"] = df_default
        st.session_state["loaded_file_name"] = None
    df_raw = st.session_state["df_raw"]

# Ensure required columns exist
for col, fallback_col, default in [
    ("baslik", "title", "Akademik Calisma"),
    ("ozet", "abstract", ""),
    ("anahtar_kelimeler", "keywords", ""),
]:
    if col not in df_raw.columns:
        df_raw[col] = df_raw.get(fallback_col, default)
if "yil" not in df_raw.columns:
    df_raw["yil"] = df_raw.get("year", 2020)

min_yr = int(df_raw["yil"].min()) if not df_raw["yil"].isnull().all() else 2014
max_yr = int(df_raw["yil"].max()) if not df_raw["yil"].isnull().all() else 2025

# Filters
_MIN_FILTER_COUNT = 20
st.sidebar.header("Filtreler")
if "disiplin" in df_raw.columns:
    disc_vc = df_raw["disiplin"].value_counts()
    valid_discs = disc_vc[disc_vc >= _MIN_FILTER_COUNT].index.tolist()
    disciplines = ["Tümü"] + sorted(valid_discs)
else:
    disciplines = ["Tümü"]
if "universite" in df_raw.columns:
    uni_vc = df_raw["universite"].value_counts()
    valid_unis = uni_vc[uni_vc >= _MIN_FILTER_COUNT].index.tolist()
    universities = ["Tümü"] + sorted(valid_unis)
else:
    universities = ["Tümü"]

selected_discipline = st.sidebar.selectbox("Disiplin Filtresi", disciplines)
selected_university = st.sidebar.selectbox("Universite Filtresi", universities)
selected_year_range = st.sidebar.slider("Yil Araligi", min_value=min_yr, max_value=max_yr, value=(min_yr, max_yr))
st.sidebar.markdown(f"Toplam kayit: **{len(df_raw):,}**")

# -----------------------------------------------------------------
# Data preparation (cached) & filtering
# -----------------------------------------------------------------
df_prepared = _cached_prepare(df_raw)
df_filtered = filter_dataset(
    df_prepared,
    discipline=selected_discipline,
    university=selected_university,
    year_range=selected_year_range
)

if len(df_filtered) < 5:
    st.warning("Secilen filtrelere uygun yeterli veri bulunamadi. Filtreleri esnetin.")
    st.stop()

st.sidebar.markdown(f"Filtrelenmis kayit: **{len(df_filtered):,}**")

# -----------------------------------------------------------------
# Topic modeling (button-triggered, cached in session_state)
# -----------------------------------------------------------------
_texts_list = df_filtered["cleaned_text"].tolist()
_model_key = f"{len(_texts_list)}_{selected_discipline}_{selected_university}_{selected_year_range}_{num_topics}_{selected_model_type}"

if st.session_state.get("_model_key") != _model_key:
    if not start_analysis:
        st.warning("Yeni veri/filtre secildi. Islem baslatmak icin sol paneldeki **'Modeli Egit ve Analizi Baslat'** butonuna tiklayin.")
        st.stop()

    need_lda = selected_model_type != "BERTopic (Modern Transformer)"
    need_bert = selected_model_type != "Klasik LDA (Gensim)"

    if need_lda:
        with st.spinner(f"LDA modeli egitiliyor ({len(_texts_list):,} dokuman)..."):
            trainer_lda = LDAModelTrainer(num_topics=num_topics)
            lda_res = trainer_lda.fit(_texts_list)
    else:
        lda_res = None

    if need_bert:
        with st.spinner(f"BERTopic/NMF modeli egitiliyor ({len(_texts_list):,} dokuman)..."):
            trainer_bert = ModernBERTopicTrainer(num_topics=num_topics)
            bert_res = trainer_bert.fit(_texts_list)
    else:
        bert_res = None

    st.session_state["_model_key"] = _model_key
    st.session_state["_lda_res"] = lda_res
    st.session_state["_bert_res"] = bert_res
else:
    lda_res = st.session_state["_lda_res"]
    bert_res = st.session_state["_bert_res"]

primary_res = lda_res if lda_res is not None else bert_res

df_filtered = df_filtered.copy()
df_filtered["konu_id"] = [f"Konu {t+1}" for t in primary_res["dominant_topics"]]
df_filtered["konu_etiketi"] = [
    f"Konu {t+1}: " + ", ".join(primary_res["topic_words"].get(t, [])[:3])
    for t in primary_res["dominant_topics"]
]

# -----------------------------------------------------------------
# TABS
# -----------------------------------------------------------------
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Genel Bakis",
    "Konu Modelleme",
    "Zamansal Analiz & Changepoints",
    "Trend Tahmini & Rapor",
    "Karsilastirmali Analiz"
])

# TAB 1
with tab1:
    st.markdown("### Veri Seti ve Temel Istatistikler")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f'<div class="metric-card"><div class="metric-val">{len(df_filtered):,}</div><div class="metric-label">Analiz Edilen Tez Sayisi</div></div>', unsafe_allow_html=True)
    with col2:
        st.markdown(f'<div class="metric-card"><div class="metric-val">{selected_year_range[0]} - {selected_year_range[1]}</div><div class="metric-label">Yil Araligi</div></div>', unsafe_allow_html=True)
    with col3:
        top_disc = df_filtered["disiplin"].mode().iloc[0] if "disiplin" in df_filtered.columns and not df_filtered["disiplin"].mode().empty else "N/A"
        st.markdown(f'<div class="metric-card"><div class="metric-val">{top_disc}</div><div class="metric-label">En Cok Veri Iceren Disiplin</div></div>', unsafe_allow_html=True)
    with col4:
        top_uni = df_filtered["universite"].mode().iloc[0] if "universite" in df_filtered.columns and not df_filtered["universite"].mode().empty else "N/A"
        st.markdown(f'<div class="metric-card"><div class="metric-val">{top_uni}</div><div class="metric-label">Lider Universite</div></div>', unsafe_allow_html=True)

    st.markdown("---")
    col_chart1, col_chart2 = st.columns(2)
    with col_chart1:
        if "disiplin" in df_filtered.columns:
            disc_counts = df_filtered["disiplin"].value_counts()
            top_n = 10
            top_disc_counts = disc_counts.head(top_n)
            other_count = disc_counts.iloc[top_n:].sum()
            if other_count > 0:
                top_disc_counts = pd.concat([top_disc_counts, pd.Series({"Diger": other_count})])
            pie_df = top_disc_counts.reset_index()
            pie_df.columns = ["disiplin", "count"]
            fig_disc = px.pie(pie_df, names="disiplin", values="count", title="Disiplin Dagilimi (Top 10)", hole=0.4, color_discrete_sequence=px.colors.qualitative.Pastel)
            fig_disc.update_traces(textposition='inside', textinfo='percent+label')
            fig_disc.update_layout(showlegend=False, height=450)
            st.plotly_chart(fig_disc, use_container_width=True)
    with col_chart2:
        if "universite" in df_filtered.columns:
            uni_counts = df_filtered["universite"].value_counts().head(15).reset_index()
            uni_counts.columns = ["universite", "count"]
            fig_uni = px.bar(uni_counts, x="count", y="universite", orientation="h", labels={"universite": "Universite", "count": "Tez Sayisi"}, title="Universitelere Gore Tez Sayilari (Top 15)", color="count", color_continuous_scale="Blues")
            fig_uni.update_layout(yaxis={'categoryorder': 'total ascending'}, height=450)
            st.plotly_chart(fig_uni, use_container_width=True)

    show_cols = [c for c in ["tez_id", "yil", "disiplin", "universite", "baslik", "konu_etiketi"] if c in df_filtered.columns]
    st.dataframe(df_filtered[show_cols].head(20), use_container_width=True)

# TAB 2
with tab2:
    st.markdown("### Konu Modelleme Analizi")

    if lda_res is not None and bert_res is not None:
        comp_table = compare_topic_models(lda_res, bert_res)
        st.dataframe(comp_table, use_container_width=True)
        st.markdown("---")
        col_l, col_r = st.columns(2)
        with col_l:
            st.markdown("#### Klasik LDA (Sklearn)")
            st.info(f"**Model Skoru:** {lda_res['coherence_score']}")
            for tid, words in lda_res["topic_words"].items():
                st.markdown(f"**Konu {tid+1}:** `{'`, `'.join(words)}`")
        with col_r:
            st.markdown("#### BERTopic / NMF")
            st.success(f"**Model Skoru:** {bert_res['coherence_score']}")
            for tid, words in bert_res["topic_words"].items():
                if tid != -1:
                    st.markdown(f"**Konu {tid+1}:** `{'`, `'.join(words)}`")
    else:
        active_res = lda_res if lda_res is not None else bert_res
        st.info(f"**Model:** {active_res['model_type']}  |  **Model Skoru:** {active_res['coherence_score']}")
        for tid, words in active_res["topic_words"].items():
            if tid != -1:
                st.markdown(f"**Konu {tid+1}:** `{'`, `'.join(words)}`")

    st.markdown("---")
    st.markdown("#### Konulara Gore Kelime Agirliklari")
    selected_topic_idx = st.selectbox("Incelemek Istediginiz Konuyu Secin:", list(range(num_topics)), format_func=lambda x: f"Konu {x+1}")
    active_words = primary_res["topic_words"].get(selected_topic_idx, [])
    dummy_freqs = list(range(len(active_words), 0, -1))
    df_kw = pd.DataFrame({"Kelime": active_words, "Onem Derecesi": dummy_freqs})
    fig_kw = px.bar(df_kw, x="Onem Derecesi", y="Kelime", orientation="h", title=f"Konu {selected_topic_idx+1} Kelimeleri", color="Onem Derecesi", color_continuous_scale="Viridis")
    fig_kw.update_layout(yaxis={'categoryorder': 'total ascending'})
    st.plotly_chart(fig_kw, use_container_width=True)

# TAB 3
with tab3:
    st.markdown("### Yil Bazli Konu Populerligi ve Changepoint Detection")
    counts_df, ratios_df = build_topic_popularity_time_series(df_filtered, topic_col="konu_etiketi", year_col="yil")
    fig_ts = px.line(ratios_df, x=ratios_df.index, y=ratios_df.columns, markers=True, title="Yillara Gore Konu Oranlari")
    fig_ts.update_layout(hovermode="x unified")
    st.plotly_chart(fig_ts, use_container_width=True)

    st.markdown("---")
    st.markdown("#### Ruptures ile Tespit Edilen Istatistiksel Kirilma Yillari")
    cp_results = []
    for topic_name in ratios_df.columns:
        cps = detect_changepoints_ruptures(ratios_df[topic_name], pen=1.8)
        cp_str = ", ".join(map(str, cps)) if cps else "Belirgin Trend Kirilmasi Yok"
        cp_results.append({"Konu": topic_name, "Kirilma / Patlama Yillari": cp_str})
    st.dataframe(pd.DataFrame(cp_results), use_container_width=True)

# TAB 4
with tab4:
    st.markdown("### Gelecek Trend Tahmini")
    selected_fc_topic = st.selectbox("Tahmin Yapilacak Konuyu Secin:", ratios_df.columns)
    forecast_df = forecast_topic_trend(ratios_df[selected_fc_topic], forecast_years=3)
    hist_series = ratios_df[selected_fc_topic]

    fig_fc = go.Figure()
    fig_fc.add_trace(go.Scatter(x=hist_series.index, y=hist_series.values, mode="lines+markers", name="Tarihsel Veri", line=dict(color="#3B82F6", width=3)))
    fig_fc.add_trace(go.Scatter(x=forecast_df.index, y=forecast_df["Tahmin"], mode="lines+markers", name="3 Yillik Tahmin", line=dict(color="#10B981", width=3, dash="dash")))
    fig_fc.add_trace(go.Scatter(x=forecast_df.index, y=forecast_df["Üst_Sınır"], mode="lines", name="Ust Guven Siniri", line=dict(width=0), showlegend=False))
    fig_fc.add_trace(go.Scatter(x=forecast_df.index, y=forecast_df["Alt_Sınır"], mode="lines", name="Guven Araligi", fill="tonexty", fillcolor="rgba(16, 185, 129, 0.2)", line=dict(width=0)))
    fig_fc.update_layout(title=f"{selected_fc_topic} - 3 Yillik Trend", hovermode="x unified")
    st.plotly_chart(fig_fc, use_container_width=True)

    st.markdown("---")
    st.markdown("### Otomatik Trend Raporu")
    rising_falling_report = classify_rising_falling_topics(ratios_df)
    st.dataframe(rising_falling_report, use_container_width=True)

# TAB 5
with tab5:
    st.markdown("### Universiteler ve Disiplinler Arasi Karsilastirma")
    col_comp1, col_comp2 = st.columns(2)
    with col_comp1:
        if "universite" in df_filtered.columns:
            _, uni_pct = analyze_university_topic_focus(df_filtered, topic_col="konu_id", uni_col="universite")
            if not uni_pct.empty:
                top_unis = df_filtered["universite"].value_counts().head(15).index
                uni_pct_top = uni_pct.loc[uni_pct.index.isin(top_unis)]
                if not uni_pct_top.empty:
                    fig_hm_uni = px.imshow(uni_pct_top, labels=dict(x="Konular", y="Universiteler", color="Oran (%)"), text_auto=True, color_continuous_scale="Blues")
                    st.plotly_chart(fig_hm_uni, use_container_width=True)
    with col_comp2:
        if "disiplin" in df_filtered.columns:
            _, disc_pct = analyze_discipline_topic_focus(df_filtered, topic_col="konu_id", disc_col="disiplin")
            if not disc_pct.empty:
                fig_hm_disc = px.imshow(disc_pct, labels=dict(x="Konular", y="Disiplinler", color="Oran (%)"), text_auto=True, color_continuous_scale="Purples")
                st.plotly_chart(fig_hm_disc, use_container_width=True)
