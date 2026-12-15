import os
import random
import pandas as pd
import numpy as np
import sqlite3

# Set seed for reproducibility
random.seed(42)
np.random.seed(42)

TOPICS_INFO = {
    "Yapay Zeka ve Derin Öğrenme": {
        "keywords": ["derin öğrenme", "yapay zeka", "evreşimli sinir ağları", "transformer", "doğal dil işleme", "görüntü işleme", "büyük dil modelleri"],
        "abstract_templates": [
            "Bu çalışmada {kw1} ve {kw2} yöntemleri kullanılarak akademik metinlerin ve görsel verilerin analizi gerçekleştirilmiştir.",
            "Son yıllarda öne çıkan {kw1} yaklaşımı, {kw2} tabanlı mimarilerle birleştirilerek yüksek başarım elde edilmiştir.",
            "{kw1} teknolojisinin {kw2} süreçlerine entegrasyonu incelenmiş ve deneysel sonuçlar karşılaştırılmıştır."
        ],
        "year_weights": {2014: 0.05, 2015: 0.08, 2016: 0.12, 2017: 0.20, 2018: 0.35, 2019: 0.50, 2020: 0.65, 2021: 0.80, 2022: 0.95, 2023: 1.00, 2024: 0.98, 2025: 0.95}
    },
    "Siber Güvenlik ve Bulut Bilişim": {
        "keywords": ["siber güvenlik", "bulut bilişim", "zararlı yazılım tespiti", "kriptografi", "ağ güvenliği", "sızma testi", "kimlik doğrulama"],
        "abstract_templates": [
            "Dağıtık sistemlerde {kw1} risklerini azaltmak amacıyla {kw2} mimarisi geliştirilmiştir.",
            "Bu tezde {kw1} ve {kw2} çözümleri entegre edilerek veri gizliliği ve bütünlüğü sağlanmıştır.",
            "Kurumsal yapılarda {kw1} protokollerinin performans ve güvenlik analizleri yapılmıştır."
        ],
        "year_weights": {2014: 0.40, 2015: 0.45, 2016: 0.50, 2017: 0.55, 2018: 0.60, 2019: 0.65, 2020: 0.70, 2021: 0.75, 2022: 0.70, 2023: 0.65, 2024: 0.60, 2025: 0.55}
    },
    "Yenilenebilir Enerji ve Batarya": {
        "keywords": ["yenilenebilir enerji", "güneş paneli", "lityum iyon batarya", "enerji depolama", "rüzgar türbini", "şebeke entegrasyonu", "güç elektroniği"],
        "abstract_templates": [
            "Sürdürülebilir kalkınma için {kw1} sistemlerinin ve {kw2} teknolojilerinin optimizasyonu gerçekleştirilmiştir.",
            "Bu araştırmada {kw1} verimliliğini artırmak üzere {kw2} modelleri önerilmiştir.",
            "Akıllı şebekelerde {kw1} yönetimi ve {kw2} uygulamalarının etkisi değerlendirilmiştir."
        ],
        "year_weights": {2014: 0.20, 2015: 0.25, 2016: 0.30, 2017: 0.40, 2018: 0.50, 2019: 0.65, 2020: 0.75, 2021: 0.85, 2022: 0.90, 2023: 0.92, 2024: 0.95, 2025: 0.90}
    },
    "Biyoinformatik ve Sağlık Teknolojileri": {
        "keywords": ["biyoinformatik", "genom dizileme", "tıbbi görüntüleme", "kanser tespiti", "biyomedikal sinyal", "EKG analizi", "protein yapısı"],
        "abstract_templates": [
            "Sağlık alanında {kw1} yöntemleri kullanılarak {kw2} verileri analiz edilmiş ve erken teşhis modelleri kurulmuştur.",
            "Klinik veriler üzerinde {kw1} uygulamaları ile {kw2} arasındaki ilişki incelenmiştir.",
            "Bu tez çalışmasında {kw1} algoritması vasıtasıyla {kw2} tespiti otomatikleştirilmiştir."
        ],
        "year_weights": {2014: 0.30, 2015: 0.32, 2016: 0.35, 2017: 0.40, 2018: 0.45, 2019: 0.50, 2020: 0.70, 2021: 0.85, 2022: 0.80, 2023: 0.75, 2024: 0.70, 2025: 0.65}
    },
    "Blokzincir ve Finansal Teknolojiler": {
        "keywords": ["blokzincir", "akıllı sözleşmeler", "kripto para", "fintek", "dağıtık defter", "merkeziyetsiz finans", "dolandırıcılık tespiti"],
        "abstract_templates": [
            "Finans sektöründe {kw1} kullanımı ve {kw2} entegrasyonu üzerine deneysel bir çalışma sunulmaktadır.",
            "Bu tezde {kw1} mimarisiyle {kw2} süreçlerinin güvenliği ve şeffaflığı incelenmiştir.",
            "Geleneksel bankacılık sistemlerinde {kw1} uygulamalarının {kw2} üzerindeki etkileri analiz edilmiştir."
        ],
        "year_weights": {2014: 0.02, 2015: 0.05, 2016: 0.10, 2017: 0.30, 2018: 0.60, 2019: 0.75, 2020: 0.70, 2021: 0.85, 2022: 0.60, 2023: 0.50, 2024: 0.45, 2025: 0.40}
    },
    "Otonom Araçlar ve Robotik": {
        "keywords": ["otonom araçlar", "robotik", "ROS", "lidar", "yol planlama", "insansız hava aracı", "sensör füzyonu"],
        "abstract_templates": [
            "Mobil robotlarda {kw1} denetimi ve {kw2} algoritmaları gerçek zamanlı test edilmiştir.",
            "İnsansız sistemlerde {kw1} ile {kw2} doğruluğunun artırılması hedeflenmiştir.",
            "Bu çalışmada {kw1} teknolojisinin {kw2} senaryolarındaki performansı simüle edilmiştir."
        ],
        "year_weights": {2014: 0.15, 2015: 0.20, 2016: 0.28, 2017: 0.38, 2018: 0.52, 2019: 0.68, 2020: 0.78, 2021: 0.88, 2022: 0.92, 2023: 0.95, 2024: 0.96, 2025: 0.94}
    }
}

UNIVERSITIES = ["ODTÜ", "İTÜ", "Boğaziçi Üniversitesi", "Hacettepe Üniversitesi", "Bilkent Üniversitesi", "Yıldız Teknik Üniversitesi", "Ege Üniversitesi"]
DISCIPLINES = ["Bilgisayar Mühendisliği", "Elektrik-Elektronik Mühendisliği", "Endüstri Mühendisliği", "Biyomedikal Mühendisliği", "Yapay Zeka Mühendisliği", "Yazılım Mühendisliği"]

def generate_sample_academic_data(num_samples: int = 600, output_path: str = None) -> pd.DataFrame:
    """Generates synthetic academic thesis data with realistic topic evolutions across years."""
    records = []
    years = list(range(2014, 2026))
    topic_names = list(TOPICS_INFO.keys())
    
    for i in range(1, num_samples + 1):
        year = random.choice(years)
        
        # Calculate year-weighted probabilities for topics
        weights = [TOPICS_INFO[t]["year_weights"].get(year, 0.1) for t in topic_names]
        total_w = sum(weights)
        norm_weights = [w / total_w for w in weights]
        
        chosen_topic_name = np.random.choice(topic_names, p=norm_weights)
        topic_data = TOPICS_INFO[chosen_topic_name]
        
        kws = random.sample(topic_data["keywords"], min(3, len(topic_data["keywords"])))
        kw1, kw2 = kws[0], kws[1]
        
        template = random.choice(topic_data["abstract_templates"])
        abstract = template.format(kw1=kw1, kw2=kw2) + " Elde edilen deneysel sonuçlar literatürdeki mevcut yöntemlerle karşılaştırılarak üstünlükleri ortaya konmuştur."
        
        title = f"{kw1.capitalize()} ve {kw2.capitalize()} Üzerine Bir Araştırma ve Uygulama"
        keywords_str = ", ".join(kws + random.sample(["analiz", "optimizasyon", "performans", "modelleme"], 2))
        
        university = random.choice(UNIVERSITIES)
        discipline = random.choice(DISCIPLINES)
        
        records.append({
            "tez_id": f"TEZ-{2024000 + i}",
            "baslik": title,
            "ozet": abstract,
            "anahtar_kelimeler": keywords_str,
            "yil": year,
            "disiplin": discipline,
            "universite": university,
            "hedef_konu_etiketi": chosen_topic_name
        })
        
    df = pd.DataFrame(records)
    
    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        # Save as CSV
        df.to_csv(output_path, index=False, encoding="utf-8-sig")
        print(f"Sample dataset saved to: {output_path}")
        
        # Save as SQLite Database
        db_path = output_path.replace('.csv', '.db')
        conn = sqlite3.connect(db_path)
        df.to_sql('tezler', conn, if_exists='replace', index=False)
        conn.close()
        print(f"Sample dataset saved to SQLite database: {db_path}")
        
    return df

if __name__ == "__main__":
    generate_sample_academic_data(600, output_path="data/akademik_tezler.csv")
