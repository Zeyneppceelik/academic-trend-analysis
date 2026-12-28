import os
import sys
import pandas as pd
import sqlite3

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

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
PREFERRED_TABLES = ["articles", "tezler", "thesis", "data"]


def find_database() -> str:
    """TREND_DB verilmişse onu, yoksa data/ klasöründeki ilk uygun veritabanını döndürür."""
    env_path = os.environ.get("TREND_DB")
    candidates = [env_path] if env_path else [
        os.path.join(DATA_DIR, "default.db"),
        os.path.join(DATA_DIR, "akademik_tezler.db"),
    ]
    for path in candidates:
        if os.path.isfile(path) and os.path.getsize(path) > 0:
            return path

    sys.exit(
        "Veritabanı bulunamadı: " + ", ".join(candidates) + "\n"
        "Örnek veri oluşturmak için: python data/sample_data_generator.py"
    )


def read_database(db_path: str) -> pd.DataFrame:
    """Veritabanındaki uygun tabloyu okur."""
    conn = sqlite3.connect(db_path)
    try:
        tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")]
        if not tables:
            sys.exit(f"Veritabanında tablo bulunamadı: {db_path}")
        table = next((t for t in PREFERRED_TABLES if t in tables), tables[0])
        return pd.read_sql(f'SELECT * FROM "{table}"', conn)
    finally:
        conn.close()


def run_pipeline():
    print("=" * 70)
    print("AKADEMİK TREND ANALİZİ: KONU MODELLEME VE ZAMAN SERİSİ TAHMİNİ")
    print("=" * 70)
    
    # Step 1: Data Preparation
    print("\n[1/5] Veri Seti Hazırlanıyor...")
    db_path = find_database()
    print(f"-> Veritabanı: {db_path}")
    df_raw = read_database(db_path)
    
    # Map database columns to expected project columns
    column_mapping = {
        'id': 'tez_id',
        'title': 'baslik',
        'abstract': 'ozet',
        'keywords': 'anahtar_kelimeler',
        'year': 'yil',
        'first_author_department': 'disiplin',
        'first_author_university': 'universite'
    }
    df_raw = df_raw.rename(columns=column_mapping)
        
    print(f"-> Toplam Tez Sayısı: {len(df_raw)}")
    print(f"-> Yıl Aralığı: {df_raw['yil'].min()} - {df_raw['yil'].max()}")
    
    df_prep = prepare_academic_dataset(df_raw)
    
    # Step 2: Topic Modeling
    print("\n[2/5] Konu Modelleme İşlemleri Başlatılıyor...")
    print(" -> Klasik LDA (Sklearn) eğitiliyor...")
    lda_trainer = LDAModelTrainer(num_topics=5)
    lda_res = lda_trainer.fit(df_prep["cleaned_text"].tolist())
    print(f"    LDA Model Skoru (ort. konu güveni): {lda_res['coherence_score']}")
    
    print(" -> BERTopic / Modern Model eğitiliyor...")
    bert_trainer = ModernBERTopicTrainer(num_topics=5)
    bert_res = bert_trainer.fit(df_prep["cleaned_text"].tolist())
    print(f"    BERTopic/NMF Model Skoru: {bert_res['coherence_score']}")
    
    comp_df = compare_topic_models(lda_res, bert_res)
    print("\n--- Model Karşılaştırma Raporu ---")
    print(comp_df.to_string(index=False))
    
    # Attach topic results to dataset
    df_prep["konu_id"] = [f"Konu_{t+1}" for t in lda_res["dominant_topics"]]
    
    # Step 3: Temporal Analysis & Changepoints
    print("\n[3/5] Zamansal Analiz ve Changepoint Detection Yapılıyor...")
    counts_df, ratios_df = build_topic_popularity_time_series(df_prep, topic_col="konu_id", year_col="yil")
    print(" -> Yıllara Göre Konu Oranları (%):")
    print(ratios_df.tail())
    
    print("\n -> Ruptures Kütüphanesi ile Kırılma/Patlama Noktaları (Changepoints):")
    for topic in ratios_df.columns:
        cps = detect_changepoints_ruptures(ratios_df[topic])
        print(f"    - {topic}: Kırılma Yılları = {cps if cps else 'Belirgin Kırılma Yok'}")
        
    # Step 4: Trend Forecasting
    print("\n[4/5] 3 Yıllık Gelecek Trend Tahminleri Hesaplanıyor...")
    for topic in ratios_df.columns:
        fc = forecast_topic_trend(ratios_df[topic], forecast_years=3)
        print(f"\n   [{topic}] Tahmin Tablosu:")
        print(fc.round(2))
        
    # Step 5: Comparative Analysis & Report
    print("\n[5/5] Karşılaştırmalı Üniversite/Disiplin ve Trend Raporu Oluşturuluyor...")
    rising_falling_df = classify_rising_falling_topics(ratios_df)
    print("\n--- Yükselen ve Düşen Konular Otomatik Raporu ---")
    print(rising_falling_df.to_string(index=False))
    
    print("\n Pipeline Başarıyla Tamamlandı! İnteraktif Dashboard için: 'streamlit run app.py'")

if __name__ == "__main__":
    run_pipeline()
