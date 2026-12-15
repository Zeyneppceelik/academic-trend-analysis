# Akademik Trend Analizi

Akademik yayın ve tez metinlerinden konu çıkaran, bu konuların yıllar içindeki değişimini izleyen, kırılma noktalarını tespit eden ve üniversite–disiplin bazında karşılaştırma yapan bir Streamlit paneli.

![Python](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-3F4F75?logo=plotly&logoColor=white)

<p align="center">
  <img src="docs/zamansal-analiz.jpg" alt="Yıllara göre konu oranları" width="100%">
  <br>
  <sub>Zamansal analiz sekmesi: 35.742 kayıtlık veri setinde yıllara göre konu oranları</sub>
</p>

---

## İçindekiler

- [Proje Hakkında](#proje-hakkında)
- [Amaç ve Çözülen Problem](#amaç-ve-çözülen-problem)
- [Özellikler](#özellikler)
- [Kullanılan Teknolojiler](#kullanılan-teknolojiler)
- [Sistem Mimarisi](#sistem-mimarisi)
- [Analiz Akışı](#analiz-akışı)
- [Proje Klasör Yapısı](#proje-klasör-yapısı)
- [Kurulum ve Gereksinimler](#kurulum-ve-gereksinimler)
- [Kullanım](#kullanım)
- [Veri Formatı](#veri-formatı)
- [Yöntemler](#yöntemler)
- [Ekran Görüntüleri](#ekran-görüntüleri)
- [Bilinen Sınırlamalar](#bilinen-sınırlamalar)
- [Gelecekteki Geliştirmeler](#gelecekteki-geliştirmeler)
- [Katkıda Bulunma](#katkıda-bulunma)
- [Lisans](#lisans)

---

## Proje Hakkında

Proje, başlık, özet ve anahtar kelimelerden oluşan akademik kayıtları alır, metinleri temizler ve konu modelleme ile her kaydı bir konuya atar. Ardından konuların yıllık payını hesaplayıp zaman serisi analizleri yapar ve sonuçları beş sekmeli bir Streamlit panelinde gösterir.

İki çalışma şekli vardır:

- **Streamlit paneli (`app.py`):** Veri yükleme, filtreleme, model seçimi ve tüm grafikler.
- **Komut satırı akışı (`main.py`):** Aynı analiz adımlarını sırayla çalıştırıp sonuçları terminale yazdırır.

## Amaç ve Çözülen Problem

Binlerce yayının hangi konularda yoğunlaştığını, hangi alanların yükselip hangilerinin durgunlaştığını elle çıkarmak mümkün değildir. Bu proje şu sorulara veri üzerinden cevap aramayı amaçlar:

- Yayınlar hangi konu kümelerine ayrılıyor?
- Bir konunun payı yıllar içinde nasıl değişti, belirgin bir kırılma yaşandı mı?
- Mevcut eğilim sürerse önümüzdeki üç yılda nasıl bir seyir beklenir?
- Üniversiteler ve disiplinler hangi konulara ağırlık veriyor?

## Özellikler

- **Esnek veri girişi:** CSV, Excel (`.xlsx`, `.xls`) veya SQLite (`.db`) dosyası yüklenebilir. Veritabanında `articles`, `tezler`, `thesis` veya `data` tablosu tercih edilir; İngilizce sütun adları otomatik olarak Türkçe karşılıklarına eşlenir.
- **Metin ön işleme:** Başlık, özet ve anahtar kelimeler birleştirilir; küçük harfe çevirme, rakam/noktalama temizliği, Türkçe ve İngilizce durak sözcük ayıklama ve iki harften kısa kelimelerin çıkarılması uygulanır.
- **Filtreleme:** Disiplin, üniversite ve yıl aralığı. Disiplin ve üniversite listelerinde yalnızca en az 20 kaydı olan değerler gösterilir.
- **Konu modelleme:** LDA, BERTopic veya ikisinin karşılaştırması. BERTopic kurulu değilse ya da hata verirse otomatik olarak NMF kullanılır. Konu sayısı 3–10 arasında seçilebilir.
- **Zaman analizi:** Yıllık konu payları (%), PELT algoritmasıyla kırılma yılları ve üç yıllık trend tahmini (güven aralığıyla).
- **Trend raporu:** Son üç yıla göre her konuyu "Yükselen", "Düşen" veya "Kararlı" olarak sınıflandıran tablo.
- **Karşılaştırmalı analiz:** Üniversite × konu ve disiplin × konu dağılımları için ısı haritaları.
- **Performans:** Ön işleme `st.cache_data` ile önbelleğe alınır; model yalnızca "Modeli Eğit ve Analizi Başlat" düğmesine basıldığında eğitilir ve sonuç `session_state` içinde saklanır. 8.000'den fazla kayıt olduğunda LDA 8.000 kayıtlık bir örneklemle eğitilip tüm verilere uygulanır.

## Kullanılan Teknolojiler

| Alan | Teknoloji | Projedeki kullanımı |
|---|---|---|
| Dil | Python 3 | Tüm modüller |
| Arayüz | Streamlit | Panel, kenar çubuğu, sekmeler, önbellek |
| Veri işleme | pandas, NumPy | Veri hazırlama, çapraz tablolar, yıllık oranlar |
| Konu modelleme | scikit-learn | `CountVectorizer` + `LatentDirichletAllocation`, `TfidfVectorizer` + `NMF` |
| Konu modelleme (isteğe bağlı) | BERTopic | Kuruluysa transformer tabanlı konu modeli |
| Kırılma noktası | ruptures | PELT algoritması |
| Zaman serisi | statsmodels | `ARIMA(1,1,0)`, yedek olarak `Holt` |
| Görselleştirme | Plotly | Çizgi, pasta, çubuk grafikler ve ısı haritaları |
| Veri kaynağı | SQLite (`sqlite3`), openpyxl | Veritabanı ve Excel okuma |

## Sistem Mimarisi

Modüllerin ve veri kaynaklarının birbirine nasıl bağlandığını gösterir.

```mermaid
flowchart LR
    subgraph kaynak["Veri kaynakları"]
        CSV[/CSV · Excel/]
        DB[(SQLite)]
    end

    subgraph arayuz["Arayüzler"]
        APP[app.py<br/>Streamlit paneli]
        CLI[main.py<br/>komut satırı]
    end

    subgraph src["src/"]
        DP[data_processing.py<br/>ön işleme, filtre]
        TM[topic_modeling.py<br/>LDA · BERTopic · NMF]
        TA[temporal_analysis.py<br/>oranlar, kırılma, tahmin]
        CA[comparative_analysis.py<br/>karşılaştırma, trend raporu]
    end

    GEN[data/sample_data_generator.py] -->|örnek veri| CSV
    GEN --> DB
    CSV --> APP
    DB --> APP
    DB --> CLI
    APP --> DP
    CLI --> DP
    DP --> TM
    TM --> TA
    TM --> CA
    TA --> CA
```

<p align="center">
  <img src="docs/mimari.png" alt="Sistem mimarisi" width="70%">
</p>

## Analiz Akışı

Bir analiz çalıştırıldığında verinin geçtiği adımları gösterir.

```mermaid
flowchart TD
    A[Ham veri] --> B[Sütun eşleme<br/>title → baslik, year → yil ...]
    B --> C[full_text = başlık + özet + anahtar kelimeler]
    C --> D[cleaned_text<br/>küçük harf, rakam/noktalama, durak sözcükler]
    D --> E[Filtre: disiplin · üniversite · yıl]
    E --> F{Model seçimi}
    F -->|LDA| G[CountVectorizer + LDA]
    F -->|BERTopic| H{BERTopic kurulu mu?}
    H -->|Evet| H1[BERTopic]
    H -->|Hayır / hata| H2[TF-IDF + NMF]
    G --> I[Her kayda baskın konu ataması]
    H1 --> I
    H2 --> I
    I --> J[Yıllık konu oranları %]
    J --> K[PELT ile kırılma yılları]
    J --> L[ARIMA / Holt ile 3 yıllık tahmin]
    J --> M[Yükselen / düşen / kararlı raporu]
    I --> N[Üniversite ve disiplin ısı haritaları]
```

### Modüllerin görevleri

| Dosya | Görev |
|---|---|
| `app.py` | Streamlit paneli: veri yükleme, filtreler, model eğitimi ve beş sekmedeki grafikler. |
| `main.py` | Komut satırı akışı: veriyi okur, iki modeli eğitip karşılaştırır, zaman analizi ve trend raporunu yazdırır. |
| `src/data_processing.py` | `prepare_academic_dataset` ile metinleri birleştirip temizler, `filter_dataset` ile filtre uygular. |
| `src/topic_modeling.py` | `LDAModelTrainer`, `ModernBERTopicTrainer` ve iki modelin sonuçlarını karşılaştıran `compare_topic_models`. |
| `src/temporal_analysis.py` | Yıllık sayı/oran tabloları, kırılma noktası tespiti ve trend tahmini. |
| `src/comparative_analysis.py` | Üniversite ve disiplin çapraz tabloları; yükselen/düşen konu sınıflandırması. |
| `data/sample_data_generator.py` | Kodu denemek için sentetik tez verisi üretir. |

## Proje Klasör Yapısı

```text
academic-trend-analysis/
├── app.py                        # Streamlit paneli
├── main.py                       # Komut satırı analiz akışı
├── requirements.txt              # Python bağımlılıkları
├── .gitignore
├── src/
│   ├── __init__.py
│   ├── data_processing.py        # Veri hazırlama ve metin ön işleme
│   ├── topic_modeling.py         # LDA, BERTopic ve NMF
│   ├── temporal_analysis.py      # Yıllık oranlar, kırılma noktası, tahmin
│   └── comparative_analysis.py   # Karşılaştırmalı analiz ve trend raporu
├── data/
│   ├── sample_data_generator.py  # Örnek veri üreticisi
│   └── akademik_tezler.csv       # Üretilmiş örnek veri (600 kayıt)
└── docs/
    ├── mimari.png
    ├── panel-ana-ekran.jpg
    ├── zamansal-analiz.jpg
    ├── karsilastirmali-analiz.jpg
    └── veri-kaynagi.jpg
```

Veritabanı dosyaları (`*.db`) `.gitignore` ile depo dışında tutulur.

## Kurulum ve Gereksinimler

### Gereksinimler

- Python 3
- `requirements.txt` içindeki paketler
- İsteğe bağlı: BERTopic

### Adımlar

**1. Depoyu klonlayın**

```bash
git clone https://github.com/Zeyneppceelik/academic-trend-analysis.git
cd academic-trend-analysis
```

**2. Sanal ortam oluşturun (önerilir)**

```powershell
# Windows
python -m venv .venv
.venv\Scripts\activate
```

```bash
# Linux / macOS
python3 -m venv .venv
source .venv/bin/activate
```

**3. Bağımlılıkları yükleyin**

```bash
pip install -r requirements.txt
```

**4. (İsteğe bağlı) BERTopic'i yükleyin**

```bash
pip install bertopic
```

BERTopic yüklenmezse "BERTopic" seçeneği otomatik olarak NMF ile çalışır.

## Kullanım

### Streamlit paneli

Önce örnek veritabanını oluşturun. Komut depo kök klasöründen çalıştırılmalıdır:

```bash
python data/sample_data_generator.py
```

Bu komut `data/akademik_tezler.csv` ve `data/akademik_tezler.db` (`tezler` tablosu) dosyalarını üretir. Ardından paneli başlatın:

```bash
streamlit run app.py
```

Panel açılırken sırasıyla `data/default.db` ve `data/akademik_tezler.db` dosyalarını arar. İkisi de yoksa kenar çubuğundan bir dosya yüklemeniz istenir.

1. Kenar çubuğundan isterseniz kendi CSV, Excel veya SQLite dosyanızı yükleyin.
2. Konu sayısını (k) ve modelleme yaklaşımını seçin.
3. Disiplin, üniversite ve yıl aralığı filtrelerini ayarlayın.
4. **Modeli Eğit ve Analizi Başlat** düğmesine basın.
5. Sonuçları sekmelerde inceleyin.

| Sekme | İçerik |
|---|---|
| Genel Bakış | Kayıt sayısı, yıl aralığı, en yoğun disiplin ve üniversite; disiplin pasta grafiği, üniversite çubuk grafiği, ilk 20 kayıt |
| Konu Modelleme | Model skoru, her konunun ilk 10 kelimesi; iki model seçiliyse karşılaştırma tablosu |
| Zamansal Analiz & Changepoints | Yıllara göre konu oranları ve konu başına kırılma yılları |
| Trend Tahmini & Rapor | Seçilen konu için 3 yıllık tahmin ve güven aralığı; yükselen/düşen konu raporu |
| Karşılaştırmalı Analiz | Üniversite × konu ve disiplin × konu ısı haritaları |

### Komut satırı

```bash
python main.py
```

`main.py`, `data/default.db` içindeki `articles` tablosunu okur. Farklı bir dosya için `TREND_DB` ortam değişkeni kullanılabilir:

```powershell
# Windows (PowerShell)
$env:TREND_DB = "D:\veri\makaleler.db"
python main.py
```

```bash
# Linux / macOS
TREND_DB=/veri/makaleler.db python main.py
```

Akış beş adımda ilerler ve konu sayısı 5 olarak sabittir:

```text
[1/5] Veri Seti Hazırlanıyor...
[2/5] Konu Modelleme İşlemleri Başlatılıyor...
[3/5] Zamansal Analiz ve Changepoint Detection Yapılıyor...
[4/5] 3 Yıllık Gelecek Trend Tahminleri Hesaplanıyor...
[5/5] Karşılaştırmalı Üniversite/Disiplin ve Trend Raporu Oluşturuluyor...
```

## Veri Formatı

Analiz için aşağıdaki sütunlar kullanılır. Sol sütundaki İngilizce adlar otomatik olarak sağdaki adlara çevrilir:

| Kaynak sütun | Projedeki ad | Zorunlu mu | Açıklama |
|---|---|---|---|
| `title` | `baslik` | Evet* | Başlık |
| `abstract` | `ozet` | Evet* | Özet |
| `keywords` | `anahtar_kelimeler` | Evet* | Anahtar kelimeler |
| `year` | `yil` | Evet* | Yayın yılı |
| `first_author_department` | `disiplin` | Hayır | Disiplin filtresi ve ısı haritası |
| `first_author_university` | `universite` | Hayır | Üniversite filtresi ve ısı haritası |
| `id` | `tez_id` | Hayır | Kayıt kimliği |

\* Panelde eksik metin sütunları boş değerle, eksik yıl 2020 ile doldurulur. `main.py` bu eksikleri tamamlamaz.

**Örnek veri:** `data/akademik_tezler.csv` gerçek tez kayıtları değildir. `sample_data_generator.py`; 6 konu, 7 üniversite, 6 disiplin ve 2014–2025 yılları için konu ağırlıklarını yıllara göre değiştirerek 600 sentetik kayıt üretir. Bu veride bulunan eğilimler üreticinin tasarımından gelir.

**Geliştirmede kullanılan veri:** Ekran görüntülerindeki analizler, `articles` tablosunda 35.742 makale kaydı bulunan bir `default.db` dosyasıyla yapılmıştır. Bu dosya boyutu nedeniyle depoya eklenmemiştir.

## Yöntemler

### Konu modelleme

| Model | Vektörleştirme | Ayarlar |
|---|---|---|
| LDA | `CountVectorizer(max_features=1000, min_df=2)` | `learning_method="online"`, `max_iter=10`, `batch_size=256`, `random_state=42` |
| NMF | `TfidfVectorizer(max_features=1000)` | `init="nndsvd"`, `max_iter=200`, `random_state=42` |
| BERTopic | Kütüphanenin varsayılanları | `nr_topics` = seçilen konu sayısı |

Her kayda, en yüksek olasılığa sahip konu atanır. Karşılaştırma tablosunda şu ölçütler yer alır:

- **Model Skoru:** LDA ve NMF için kayıtların baskın konu olasılıklarının ortalaması. BERTopic için sabit 0,58 değeri döner. Bu değer bir coherence (C_v) ölçümü değildir.
- **Konu Çeşitliliği:** Konuların ilk 10 kelimesi içinde benzersiz kelimelerin oranı.
- **Ortalama Güven Oranı:** Baskın konu olasılıklarının ortalaması.

### Kırılma noktası tespiti

Her konunun yıllık oran serisine `ruptures` kütüphanesinin PELT algoritması uygulanır (`model="l2"`, `min_size=2`). Ceza değeri panelde 1,8, komut satırında 2,0'dır. Dört yıldan kısa serilerde tespit yapılmaz. Algoritma hata verirse en büyük yıllık değişimin olduğu yıl döndürülür.

### Trend tahmini

Üç yıllık tahmin için `ARIMA(1,1,0)` kullanılır ve %80 güven aralığı hesaplanır. Değerler 0–100 aralığına sınırlanır.

- ARIMA hata verirse Holt yöntemi kullanılır; aralık, serinin standart sapmasının yarısı kadar alınır.
- Dört yıldan kısa serilerde son değer sabit tutulur ve ±%20 aralık verilir.

### Yükselen / düşen sınıflandırması

Son üç yıldaki yüzde değişim ve doğrusal eğim hesaplanır:

| Durum | Koşul |
|---|---|
| Yükselen | Eğim > 0,5 ve değişim ≥ %10 |
| Düşen | Eğim < −0,5 ve değişim ≤ −%10 |
| Kararlı | Diğer durumlar |

## Ekran Görüntüleri

### Başlangıç ekranı

Kenar çubuğunda veri yükleme, konu sayısı ve model seçimi; ana alanda analizi başlatma uyarısı.

![Panel başlangıç ekranı](docs/panel-ana-ekran.jpg)

### Zamansal analiz

Seçilen yıl aralığında konuların yıllık payları. Konu etiketlerinde görülen `this, that, was` ve `üü, nin` gibi kelimeler, ön işlemenin gerçek veride yetersiz kaldığı noktaları gösterir (bkz. [Bilinen Sınırlamalar](#bilinen-sınırlamalar)).

![Zamansal analiz](docs/zamansal-analiz.jpg)

### Karşılaştırmalı analiz

Üniversitelere ve disiplinlere göre konu dağılımı ısı haritaları.

![Karşılaştırmalı analiz](docs/karsilastirmali-analiz.jpg)

### Veri kaynağı

Geliştirme sırasında kullanılan `default.db` dosyasındaki `articles` tablosu.

![default.db articles tablosu](docs/veri-kaynagi.jpg)

## Bilinen Sınırlamalar

- **Model adı:** Paneldeki seçenek "Klasik LDA (Gensim)" olarak yazılıdır, ancak LDA scikit-learn ile eğitilir.
- **Model skoru:** Gerçek bir coherence ölçümü değildir; BERTopic için sabit 0,58 değeri döner.
- **Kelime grafiği:** "Konulara Göre Kelime Ağırlıkları" grafiği gerçek kelime ağırlıklarını değil, kelimelerin sırasını gösterir.
- **Ön işleme:** Kök bulma (stemming) yapılmaz ve durak sözcük listesi sınırlıdır. Gerçek veride `this`, `that`, `was` gibi İngilizce kelimeler ve `nin`, `üü` gibi Türkçe ek parçaları konu kelimeleri arasına karışabiliyor.
- **Komut satırı:** `main.py` yalnızca `articles` tablosunu okur. Örnek veri üreticisinin oluşturduğu `tezler` tablosuyla çalışmaz ve konu sayısı 5'e sabittir.
- **Bağımlılıklar:** `requirements.txt` içinde kodda kullanılmayan `gensim`, `nltk`, `matplotlib` ve `seaborn` paketleri vardır; BERTopic ise listede yoktur.
- **Sabit eşikler:** Yükselen/düşen sınıflandırması ve kırılma noktası ceza değerleri kod içinde sabittir.
- **Veri:** Geliştirmede kullanılan gerçek veri depoda yoktur; depodaki örnek veri sentetiktir.
- **Test yok:** Projede otomatik test bulunmamaktadır.

## Gelecekteki Geliştirmeler

Aşağıdakiler henüz projede **bulunmayan**, eklenmesi planlanabilecek özelliklerdir:

- Gerçek bir konu tutarlılığı ölçütünün (ör. C_v coherence) hesaplanması
- Türkçe için kök bulma ve genişletilmiş durak sözcük listesi
- Kelime grafiğinde gerçek konu–kelime ağırlıklarının kullanılması
- `main.py` için komut satırı argümanları (veri dosyası, tablo adı, konu sayısı)
- Analiz sonuçlarının CSV / Excel olarak dışa aktarılması
- `requirements.txt` dosyasının kullanılan paketlere göre sadeleştirilmesi
- Ön işleme ve analiz fonksiyonları için otomatik testler

## Katkıda Bulunma

Katkılara açığım. Bir hata bulursanız veya öneriniz varsa [Issues](../../issues) bölümünden bildirebilirsiniz.

1. Depoyu fork'layın.
2. Yeni bir dal oluşturun: `git checkout -b ozellik/yeni-ozellik`
3. Değişikliklerinizi açıklayıcı mesajlarla commit'leyin.
4. Dalınızı gönderip bir Pull Request açın.

## Lisans

Bu depoda henüz bir lisans dosyası bulunmamaktadır. Lisans eklenene kadar tüm hakları saklıdır.
