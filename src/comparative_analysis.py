import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Any

def analyze_university_topic_focus(
    df: pd.DataFrame,
    topic_col: str = "konu_id",
    uni_col: str = "universite"
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Computes cross-tabulation count matrix and percentage share matrix
    of research topics across different universities.
    """
    if uni_col not in df.columns or topic_col not in df.columns:
        empty_df = pd.DataFrame()
        return empty_df, empty_df

    counts_matrix = pd.crosstab(df[uni_col], df[topic_col])
    # Compute row-wise percentage distribution
    percent_matrix = counts_matrix.div(counts_matrix.sum(axis=1), axis=0) * 100.0
    
    return counts_matrix, percent_matrix.round(2)

def analyze_discipline_topic_focus(
    df: pd.DataFrame,
    topic_col: str = "konu_id",
    disc_col: str = "disiplin"
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Computes cross-tabulation count matrix and percentage share matrix
    of research topics across different academic disciplines.
    """
    if disc_col not in df.columns or topic_col not in df.columns:
        empty_df = pd.DataFrame()
        return empty_df, empty_df

    counts_matrix = pd.crosstab(df[disc_col], df[topic_col])
    percent_matrix = counts_matrix.div(counts_matrix.sum(axis=1), axis=0) * 100.0
    
    return counts_matrix, percent_matrix.round(2)

def classify_rising_falling_topics(
    ratios_df: pd.DataFrame,
    recent_years: int = 3
) -> pd.DataFrame:
    """
    Automated classification of Rising (Yükselen) and Falling (Düşen) topics
    based on compound growth rate and linear trend slope in recent years.
    """
    if len(ratios_df) < 2:
        return pd.DataFrame()
        
    recent_df = ratios_df.tail(recent_years)
    years = recent_df.index.values.astype(float)
    
    report_rows = []
    
    for topic_col in recent_df.columns:
        vals = recent_df[topic_col].values.astype(float)
        
        # Calculate recent change
        start_val = vals[0]
        end_val = vals[-1]
        abs_change = end_val - start_val
        
        pct_change = ((end_val - start_val) / max(start_val, 0.1)) * 100.0
        
        # Linear slope calculation
        if len(years) > 1 and np.std(years) > 0:
            slope = np.polyfit(years - years[0], vals, 1)[0]
        else:
            slope = 0.0
            
        # Categorize
        if slope > 0.5 and pct_change >= 10.0:
            status = "[YUKSELEN] Yukselen Trend"
            recommendation = "Oncelikli Arastirma & Fonlama Alani"
        elif slope < -0.5 and pct_change <= -10.0:
            status = "[DUSEN] Dusen Trend"
            recommendation = "Doygunluga Ulasmis / Azalan Ilgi"
        else:
            status = "[KARARLI] Kararli / Dengeli"
            recommendation = "Mevcut Seviyesini Koruyor"
            
        report_rows.append({
            "Konu": topic_col,
            "Son Değer (%)": round(end_val, 2),
            "Son 3 Yıl Değişimi (%)": round(pct_change, 2),
            "Eğim (Slope)": round(slope, 3),
            "Trend Durumu": status,
            "Stratejik Öneri": recommendation
        })
        
    result_df = pd.DataFrame(report_rows).sort_values(by="Son 3 Yıl Değişimi (%)", ascending=False)
    return result_df
