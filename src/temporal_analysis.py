import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Any, Optional

# Ruptures for Statistical Changepoint Detection
import ruptures as rpt

# Statsmodels for ARIMA & Exponential Smoothing Time-Series Forecasting
from statsmodels.tsa.api import SimpleExpSmoothing, Holt
from statsmodels.tsa.arima.model import ARIMA

def build_topic_popularity_time_series(
    df: pd.DataFrame,
    topic_col: str = "konu_id",
    year_col: str = "yil"
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Generates yearly document counts and yearly document percentage proportions per topic.
    Returns: (counts_df, ratios_df)
    """
    df_clean = df.dropna(subset=[topic_col, year_col]).copy()
    df_clean[year_col] = df_clean[year_col].astype(int)
    
    # Yearly counts table
    counts_df = df_clean.groupby([year_col, topic_col]).size().unstack(fill_value=0)
    
    # Yearly percentage proportions table
    total_per_year = counts_df.sum(axis=1)
    ratios_df = counts_df.div(total_per_year, axis=0) * 100.0
    
    return counts_df, ratios_df

def detect_changepoints_ruptures(
    series: pd.Series,
    model: str = "l2",
    pen: float = 2.0
) -> List[int]:
    """
    Detects statistical changepoints in topic popularity time series using Ruptures library.
    Returns years where significant trend shifts occurred.
    """
    values = series.values
    if len(values) < 4:
        return []
    
    try:
        # Use Ruptures Pelt (Pruned Exact Linear Time) algorithm
        algo = rpt.Pelt(model=model, min_size=2).fit(values)
        cp_indices = algo.predict(pen=pen)
        
        # Convert index break points to corresponding years
        changepoint_years = []
        years = series.index.tolist()
        for idx in cp_indices:
            if 0 < idx < len(years):
                changepoint_years.append(years[idx - 1])
                
        return changepoint_years
    except Exception as e:
        # Fallback manual peak/shift detector
        diffs = np.diff(values)
        if len(diffs) > 0:
            max_idx = np.argmax(np.abs(diffs)) + 1
            if max_idx < len(series):
                return [series.index[max_idx]]
        return []

def forecast_topic_trend(
    series: pd.Series,
    forecast_years: int = 3
) -> pd.DataFrame:
    """
    Forecasts topic popularity for the next 2-3 years using ARIMA/Holt models,
    including upper and lower confidence intervals.
    """
    series_clean = series.astype(float).sort_index()
    last_year = series_clean.index[-1]
    future_years = [last_year + i for i in range(1, forecast_years + 1)]
    
    # Default outputs if series is too short
    if len(series_clean) < 4:
        last_val = series_clean.iloc[-1] if len(series_clean) > 0 else 10.0
        return pd.DataFrame({
            "Tahmin": [last_val] * forecast_years,
            "Alt_Sınır": [max(0.0, last_val * 0.8)] * forecast_years,
            "Üst_Sınır": [last_val * 1.2] * forecast_years
        }, index=future_years)

    try:
        # Fit ARIMA (1,1,0) or (1,0,0) model
        model = ARIMA(series_clean.values, order=(1, 1, 0))
        model_fit = model.fit()
        
        forecast_res = model_fit.get_forecast(steps=forecast_years)
        predicted_mean = forecast_res.predicted_mean
        conf_int = forecast_res.conf_int(alpha=0.20)  # 80% confidence interval
        
        pred_df = pd.DataFrame({
            "Tahmin": np.clip(predicted_mean, 0.0, 100.0),
            "Alt_Sınır": np.clip(conf_int[:, 0], 0.0, 100.0),
            "Üst_Sınır": np.clip(conf_int[:, 1], 0.0, 100.0)
        }, index=future_years)
        
        return pred_df
        
    except Exception:
        # Exponential Smoothing fallback
        try:
            model = Holt(series_clean.values, exponential=False).fit()
            preds = model.forecast(forecast_years)
            std = np.std(series_clean.values) * 0.5
            
            return pd.DataFrame({
                "Tahmin": np.clip(preds, 0.0, 100.0),
                "Alt_Sınır": np.clip(preds - std, 0.0, 100.0),
                "Üst_Sınır": np.clip(preds + std, 0.0, 100.0)
            }, index=future_years)
        except Exception:
            last_val = series_clean.iloc[-1]
            return pd.DataFrame({
                "Tahmin": [last_val] * forecast_years,
                "Alt_Sınır": [max(0.0, last_val - 2.0)] * forecast_years,
                "Üst_Sınır": [last_val + 2.0] * forecast_years
            }, index=future_years)
