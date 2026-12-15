import re
import string
import pandas as pd
from typing import Optional, Tuple

TURKISH_STOPWORDS = {
    "ve", "veya", "ile", "bir", "bu", "şu", "o", "de", "da", "ki", "en", "daha",
    "gibi", "için", "göre", "kadar", "olan", "olarak", "tarafından", "üzerine",
    "üzerinde", "üzerinden", "her", "bazı", "tüm", "bütün", "göre", "nedeniyle",
    "sonucu", "ama", "fakat", "lakin", "ancak", "ise", "çünkü", "ya", "hem", "ne",
    "elde", "edilen", "edildiği", "yapılmıştır", "incelenmiştir", "sunulmaktadır",
    "amaçlanmıştır", "tezde", "çalışmada", "araştırmada", "sonuçlar", "veriler",
    "yöntemler", "modeller", "uygulamalar", "çözümler", "bölüm", "sistemleri"
}

ENGLISH_STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "with",
    "by", "about", "against", "between", "into", "through", "during", "before",
    "after", "above", "below", "from", "up", "down", "in", "out", "on", "off",
    "over", "under", "again", "further", "then", "once", "here", "there", "when",
    "where", "why", "how", "all", "any", "both", "each", "few", "more", "most",
    "other", "some", "such", "no", "nor", "not", "only", "own", "same", "so",
    "than", "too", "very", "s", "t", "can", "will", "just", "don", "should", "now"
}

ALL_STOPWORDS = TURKISH_STOPWORDS.union(ENGLISH_STOPWORDS)

_RE_DIGITS = re.compile(r'\d+')
_RE_PUNCT = re.compile(r'[' + re.escape(string.punctuation) + ']')
_STOPWORD_PATTERN = re.compile(
    r'\b(?:' + '|'.join(re.escape(w) for w in ALL_STOPWORDS) + r')\b'
)


def _vectorized_clean(series: pd.Series) -> pd.Series:
    s = series.fillna("").str.lower()
    s = s.str.replace(_RE_DIGITS, ' ', regex=True)
    s = s.str.replace(_RE_PUNCT, ' ', regex=True)
    s = s.str.replace(_STOPWORD_PATTERN, '', regex=True)
    s = s.str.replace(r'\b\w{1,2}\b', '', regex=True)
    s = s.str.replace(r'\s+', ' ', regex=True).str.strip()
    return s


def prepare_academic_dataset(
    df: pd.DataFrame,
    title_col: str = "baslik",
    abstract_col: str = "ozet",
    keywords_col: str = "anahtar_kelimeler"
) -> pd.DataFrame:
    df = df.copy()

    df["full_text"] = (
        df[title_col].fillna("").astype(str) + " " +
        df[abstract_col].fillna("").astype(str) + " " +
        df[keywords_col].fillna("").astype(str)
    )

    df["cleaned_text"] = _vectorized_clean(df["full_text"])

    if "yil" in df.columns:
        df["yil"] = pd.to_numeric(df["yil"], errors="coerce")

    return df


def filter_dataset(
    df: pd.DataFrame,
    discipline: Optional[str] = None,
    university: Optional[str] = None,
    year_range: Optional[Tuple[int, int]] = None
) -> pd.DataFrame:
    mask = pd.Series(True, index=df.index)

    if discipline and discipline != "Tümü" and "disiplin" in df.columns:
        mask &= df["disiplin"] == discipline

    if university and university != "Tümü" and "universite" in df.columns:
        mask &= df["universite"] == university

    if year_range and "yil" in df.columns:
        start_yr, end_yr = year_range
        mask &= (df["yil"] >= start_yr) & (df["yil"] <= end_yr)

    return df.loc[mask]
