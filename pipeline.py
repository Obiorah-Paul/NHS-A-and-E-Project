# ── pipeline.py ──
# NHS A&E Forecasting System — CNN-LSTM Hybrid Pipeline
# Paul Obiorah | B01802930 | MSc IT with Data Analytics | University of the West of Scotland | March 2026

"""
Core ML + Deep Learning module for Hybrid CNN-LSTM forecasting of:
  - daily_arrivals         (ED arrival volume proxy)
  - mean_ed_wait_minutes   (ED registration-to-departure proxy)
  - icu_handover_delay_minutes (ICU handover delay proxy)
"""

import os
import io
import glob
import json
import time
import zipfile
import warnings
import logging
from pathlib import Path
from typing import Union, List, Dict, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit, ParameterGrid
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import xgboost as xgb

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

np.random.seed(42)

# ── Module-level constants ─────────────────────────────────────────────────────

TARGET_COLS = ["daily_arrivals", "mean_ed_wait_minutes", "icu_handover_delay_minutes"]

FEATURE_COLS: List[str] = []   # populated after feature engineering

COLUMN_SYNONYMS: Dict[str, List[str]] = {
    "subject_id":   ["patient_id","patientid","pid","subject","subj_id","person_id"],
    "hadm_id":      ["admission_id","admissionid","hadmid","adm_id","hospital_admission_id"],
    "admittime":    ["admit_time","admission_time","admissiontime","admit_datetime","intime_adm"],
    "dischtime":    ["discharge_time","dischargetime","disch_time","discharge_datetime"],
    "edregtime":    ["ed_reg_time","ed_registration_time","ed_arrival","triage_time"],
    "edouttime":    ["ed_out_time","ed_departure_time","ed_discharge_time"],
    "admission_type":["admtype","adm_type","admit_type","type"],
    "admission_location":["admission_source","admit_source","adm_source","admitloc"],
    "discharge_location":["disch_loc","discharge_dest","discharge_destination"],
    "gender":       ["sex","patient_sex","patient_gender"],
    "anchor_age":   ["age","patient_age","age_at_admission"],
    "anchor_year":  ["admission_year","year"],
    "first_careunit":["care_unit","careunit","ward","unit_type"],
    "los":          ["length_of_stay","los_days","stay_duration"],
    "intime":       ["transfer_in","icu_admit","icu_intime"],
    "outtime":      ["transfer_out","icu_discharge","icu_outtime"],
}

# ── Utility helpers ────────────────────────────────────────────────────────────

def _fuzzy_rename(df: pd.DataFrame) -> pd.DataFrame:
    """Rename columns using synonym mapping (case-insensitive)."""
    rename_map = {}
    cols_lower = {c: c.lower().replace(" ", "_") for c in df.columns}
    for canon, synonyms in COLUMN_SYNONYMS.items():
        for col, col_l in cols_lower.items():
            if col_l == canon or col_l in synonyms:
                if col not in rename_map and col != canon:
                    rename_map[col] = canon
    return df.rename(columns=rename_map)


def _safe_datetime(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, errors="coerce")


def _mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    mask = y_true != 0
    if mask.sum() == 0:
        return np.nan
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = _mape(y_true, y_pred)
    r2   = r2_score(y_true, y_pred)
    return {"MAE": round(mae, 4), "RMSE": round(rmse, 4),
            "MAPE": round(mape, 4), "R2": round(r2, 4)}


def _bootstrap_ci(y_true, y_pred, n_iter=1000, ci=0.95) -> Dict[str, Tuple[float, float]]:
    rng = np.random.default_rng(42)
    n = len(y_true)
    mae_boots, rmse_boots = [], []
    for _ in range(n_iter):
        idx = rng.integers(0, n, n)
        mae_boots.append(mean_absolute_error(y_true[idx], y_pred[idx]))
        rmse_boots.append(np.sqrt(mean_squared_error(y_true[idx], y_pred[idx])))
    lo = (1 - ci) / 2
    hi = 1 - lo
    return {
        "MAE_CI": (round(float(np.quantile(mae_boots, lo)), 4),
                   round(float(np.quantile(mae_boots, hi)), 4)),
        "RMSE_CI": (round(float(np.quantile(rmse_boots, lo)), 4),
                    round(float(np.quantile(rmse_boots, hi)), 4)),
    }

# ── DataLoader ────────────────────────────────────────────────────────────────

class DataLoader:
    """
    Universal loader for MIMIC-IV and supplementary datasets.
    Accepts: .csv, .xlsx, .xls, .json, .zip, folder path, or list of mixed paths.
    """

    def __init__(self, max_rows: int = 1_000_000):
        self.max_rows = max_rows
        self.raw_tables: Dict[str, pd.DataFrame] = {}
        self.master: Optional[pd.DataFrame] = None
        self.report: Dict = {}

    # ── public API ────────────────────────────────────────────────────────────

    def load(self, source: Union[str, Path, List]) -> pd.DataFrame:
        """Entry point — accepts any supported source."""
        paths = self._resolve_paths(source)
        logger.info(f"DataLoader: found {len(paths)} file(s) to process")
        self._read_files(paths)
        self._derive_targets()
        self._build_master()
        self._compile_report()
        return self.master

    # ── path resolution ───────────────────────────────────────────────────────

    def _resolve_paths(self, source) -> List[Path]:
        if isinstance(source, (list, tuple)):
            paths = []
            for s in source:
                paths.extend(self._resolve_paths(s))
            return paths
        source = Path(source)
        if source.is_dir():
            return list(source.rglob("*.csv")) + list(source.rglob("*.xlsx")) + \
                   list(source.rglob("*.xls"))  + list(source.rglob("*.json"))
        if source.suffix.lower() == ".zip":
            return self._extract_zip(source)
        return [source]

    def _extract_zip(self, zip_path: Path) -> List[Path]:
        tmp_dir = Path("/tmp/mimic_extracted")
        tmp_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(tmp_dir)
        return list(tmp_dir.rglob("*.csv"))

    # ── file reading ──────────────────────────────────────────────────────────

    def _read_files(self, paths: List[Path]):
        for p in paths:
            tname = self._table_name(p)
            try:
                if p.suffix.lower() == ".csv":
                    df = pd.read_csv(p, low_memory=False)
                elif p.suffix.lower() in (".xlsx", ".xls"):
                    df = pd.read_excel(p)
                elif p.suffix.lower() == ".json":
                    df = pd.read_json(p)
                else:
                    continue
                df = _fuzzy_rename(df)
                df["source_schema"] = tname
                self.raw_tables[tname] = df
                logger.info(f"  Loaded '{tname}': {df.shape[0]:,} rows × {df.shape[1]} cols")
            except Exception as e:
                logger.warning(f"  Could not load {p.name}: {e}")

    def _table_name(self, p: Path) -> str:
        stem = p.stem.lower()
        priority = ["admissions", "transfers", "patients", "icustays",
                    "chartevents", "labevents"]
        for pri in priority:
            if pri in stem:
                return pri
        return stem

    # ── target derivation ─────────────────────────────────────────────────────

    def _derive_targets(self):
        adm = self.raw_tables.get("admissions")
        icu = self.raw_tables.get("icustays")
        pts = self.raw_tables.get("patients")

        if adm is None:
            logger.warning("admissions table not found — cannot derive targets")
            return

        adm = adm.copy()
        adm["admittime"]   = _safe_datetime(adm.get("admittime"))
        adm["dischtime"]   = _safe_datetime(adm.get("dischtime"))
        adm["edregtime"]   = _safe_datetime(adm.get("edregtime"))
        adm["edouttime"]   = _safe_datetime(adm.get("edouttime"))

        # ED wait minutes (registration → departure)
        adm["ed_wait_minutes"] = (
            (adm["edouttime"] - adm["edregtime"]).dt.total_seconds() / 60
        ).clip(lower=0)

        # LOS hours
        adm["los_hours"] = (
            (adm["dischtime"] - adm["admittime"]).dt.total_seconds() / 3600
        ).clip(lower=0)

        # ICU handover delay
        if icu is not None:
            icu = icu.copy()
            icu["intime"] = _safe_datetime(icu.get("intime"))
            icu_first = icu.sort_values("intime").groupby("hadm_id")["intime"].first().reset_index()
            icu_first.columns = ["hadm_id", "icu_intime"]
            adm = adm.merge(icu_first, on="hadm_id", how="left")
            adm["icu_handover_delay_minutes"] = (
                (adm["icu_intime"] - adm["admittime"]).dt.total_seconds() / 60
            ).clip(lower=0)
        else:
            adm["icu_handover_delay_minutes"] = np.nan

        # Daily aggregates
        adm["admit_date"] = adm["admittime"].dt.date
        daily = (
            adm.groupby("admit_date")
               .agg(
                   daily_arrivals=("hadm_id", "count"),
                   mean_ed_wait_minutes=("ed_wait_minutes", "mean"),
                   icu_handover_delay_minutes=("icu_handover_delay_minutes", "mean"),
               )
               .reset_index()
        )
        daily["admit_date"] = pd.to_datetime(daily["admit_date"])
        daily = daily.sort_values("admit_date").reset_index(drop=True)

        # Merge patients
        if pts is not None:
            pts = pts.copy()
            adm_pts = adm[["subject_id","hadm_id","admit_date"]].merge(
                pts[["subject_id","gender","anchor_age"]], on="subject_id", how="left"
            )
            daily_pts = (
                adm_pts.groupby("admit_date")
                       .agg(mean_age=("anchor_age","mean"),
                            pct_male=("gender", lambda x: (x=="M").mean()))
                       .reset_index()
            )
            daily_pts["admit_date"] = pd.to_datetime(daily_pts["admit_date"])
            daily = daily.merge(daily_pts, on="admit_date", how="left")

        self.raw_tables["admissions"] = adm
        self.raw_tables["daily_agg"]  = daily
        logger.info(f"Derived daily aggregates: {daily.shape[0]} days")

    # ── master DataFrame ──────────────────────────────────────────────────────

    def _build_master(self):
        daily = self.raw_tables.get("daily_agg")
        if daily is None:
            # fallback: return whatever we have
            frames = [df for df in self.raw_tables.values() if len(df) < 50_000]
            self.master = frames[0] if frames else pd.DataFrame()
            return
        self.master = daily.copy()
        if len(self.master) > self.max_rows:
            self.master = self.master.iloc[:self.max_rows]

    # ── load report ───────────────────────────────────────────────────────────

    def _compile_report(self):
        self.report = {
            "files_found":   list(self.raw_tables.keys()),
            "rows_per_table": {k: len(v) for k, v in self.raw_tables.items()},
            "master_shape":  list(self.master.shape) if self.master is not None else [],
            "null_pct": (
                (self.master.isnull().mean() * 100).round(2).to_dict()
                if self.master is not None else {}
            ),
            "derived_target_stats": {
                t: {
                    "min":  round(float(self.master[t].min()),  3) if t in self.master.columns else None,
                    "mean": round(float(self.master[t].mean()), 3) if t in self.master.columns else None,
                    "max":  round(float(self.master[t].max()),  3) if t in self.master.columns else None,
                }
                for t in TARGET_COLS
            },
        }

# ── FeatureEngineer ───────────────────────────────────────────────────────────

class FeatureEngineer:
    """
    Constructs multivariate feature matrix from the daily aggregates DataFrame.
    Outputs sliding-window 3-D arrays ready for CNN-LSTM input.
    """

    UK_BANK_HOLIDAYS_2020_2026 = [
        "2020-01-01","2020-04-10","2020-04-13","2020-05-08","2020-05-25",
        "2020-08-31","2020-12-25","2020-12-26","2021-01-01","2021-04-02",
        "2021-04-05","2021-05-03","2021-05-31","2021-08-30","2021-12-27",
        "2021-12-28","2022-01-03","2022-04-15","2022-04-18","2022-05-02",
        "2022-06-02","2022-06-03","2022-08-29","2022-09-19","2022-12-26",
        "2022-12-27","2023-01-02","2023-04-07","2023-04-10","2023-05-01",
        "2023-05-08","2023-05-29","2023-08-28","2023-12-25","2023-12-26",
        "2024-01-01","2024-03-29","2024-04-01","2024-05-06","2024-05-27",
        "2024-08-26","2024-12-25","2024-12-26",
    ]

    def __init__(self, lookback_days: int = 14):
        self.lookback = lookback_days
        self.scaler   = StandardScaler()
        self._fitted  = False

    def engineer(self, df: pd.DataFrame,
                 include_temporal=True, include_lag=True,
                 include_rolling=True, include_capacity=True,
                 include_weather=True, include_traffic=True) -> pd.DataFrame:
        """Full feature engineering pipeline. Returns enriched DataFrame."""
        df = df.copy()
        date_col = self._detect_date_col(df)

        if date_col:
            df[date_col] = pd.to_datetime(df[date_col])
            df = df.sort_values(date_col).reset_index(drop=True)
            if include_temporal:
                df = self._temporal_features(df, date_col)
            if include_lag:
                df = self._lag_features(df)
            if include_rolling:
                df = self._rolling_features(df)
        if include_capacity:
            df = self._capacity_features(df)
        if include_weather:
            df = self._weather_placeholders(df)
        if include_traffic:
            df = self._traffic_placeholders(df)

        global FEATURE_COLS
        FEATURE_COLS = [c for c in df.columns if c not in TARGET_COLS
                        and "date" not in c.lower() and "time" not in c.lower()
                        and c not in ("admit_date","source_schema")]
        return df

    def build_sequences(self, df: pd.DataFrame,
                        lookback: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Build (X, y) 3-D arrays for CNN-LSTM.
        X shape: (samples, timesteps, features)
        y shape: (samples, n_targets)
        """
        if lookback is None:
            lookback = self.lookback
        feat_cols = [c for c in FEATURE_COLS if c in df.columns]
        tgt_cols  = [c for c in TARGET_COLS if c in df.columns]

        data  = df[feat_cols].fillna(0).values.astype(np.float32)
        tgts  = df[tgt_cols].fillna(0).values.astype(np.float32)

        if not self._fitted:
            data = self.scaler.fit_transform(data)
            self._fitted = True
        else:
            data = self.scaler.transform(data)

        X, y = [], []
        for i in range(lookback, len(data)):
            X.append(data[i - lookback:i])
            y.append(tgts[i])
        return np.array(X), np.array(y)

    # ── feature builders ──────────────────────────────────────────────────────

    def _detect_date_col(self, df):
        for c in ["admit_date","date","admittime","admit_time","Date"]:
            if c in df.columns:
                return c
        for c in df.columns:
            if "date" in c.lower():
                return c
        return None

    def _temporal_features(self, df, date_col):
        dt = pd.to_datetime(df[date_col])
        holidays = pd.to_datetime(self.UK_BANK_HOLIDAYS_2020_2026)
        # hour_of_day intentionally excluded: this dataset is daily aggregates
        # so every row is midnight (hour=0, std=0). A zero-variance column gives
        # the scaler std=0 and the model learns weights of ~0 for it.
        # is_night_shift is also excluded for the same reason (always 0).
        df["day_of_week"]     = dt.dt.dayofweek
        df["month"]           = dt.dt.month
        df["is_weekend"]      = (dt.dt.dayofweek >= 5).astype(int)
        df["is_bank_holiday"] = dt.isin(holidays).astype(int)
        df["season"]          = (dt.dt.month % 12 // 3).astype(int)  # 0=winter…3=autumn
        # Cyclical encodings for day_of_week and month only
        for col, max_val in [("day_of_week", 7), ("month", 12)]:
            df[f"{col}_sin"] = np.sin(2 * np.pi * df[col] / max_val)
            df[f"{col}_cos"] = np.cos(2 * np.pi * df[col] / max_val)
        return df

    def _lag_features(self, df):
        for tgt in TARGET_COLS:
            if tgt not in df.columns:
                continue
            for lag in [1, 7, 14]:
                df[f"{tgt}_lag{lag}"] = df[tgt].shift(lag)
        return df

    def _rolling_features(self, df):
        for tgt in TARGET_COLS:
            if tgt not in df.columns:
                continue
            for w in [7, 14, 28]:
                df[f"{tgt}_roll{w}mean"] = df[tgt].rolling(w, min_periods=1).mean()
                df[f"{tgt}_roll{w}std"]  = df[tgt].rolling(w, min_periods=1).std().fillna(0)
        return df

    def _capacity_features(self, df):
        rng = np.random.default_rng(44)
        n   = len(df)
        if "los_hours" not in df.columns:
            # avg_los_hours is genuinely absent from this dataset (no patients table).
            # Use a realistic UK A&E distribution so the scaler gets a proper std.
            df["avg_los_hours"] = np.abs(rng.normal(4.0, 2.0, n))
        if "daily_arrivals" in df.columns:
            df["transfer_flow_rate"] = df["daily_arrivals"] / 24  # proxy per hour
        if "mean_age" not in df.columns:
            # Genuinely absent — no patients table joined.
            df["mean_age"] = np.clip(rng.normal(45.0, 18.0, n), 0, 110)
        if "pct_male" not in df.columns:
            # Genuinely absent — no patients table joined.
            df["pct_male"] = np.clip(rng.normal(0.52, 0.08, n), 0.0, 1.0)
        return df

    def _weather_placeholders(self, df):
        # Your dataset already contains real weather values with proper distributions.
        # This only fills in columns that are genuinely absent.
        for col in ["temperature","precipitation","wind_speed","heat_index","wind_chill"]:
            if col not in df.columns:
                df[col] = 0.0
        return df

    def _traffic_placeholders(self, df):
        # Your dataset already contains real traffic values with proper distributions.
        # This only fills in columns that are genuinely absent.
        for col in ["traffic_flow_index","journey_time_index"]:
            if col not in df.columns:
                df[col] = 0.0
        return df

# ── BaselineModelManager ──────────────────────────────────────────────────────

class BaselineModelManager:
    """
    Trains ARIMA, Random Forest, and XGBoost baselines on the daily aggregates.
    Uses chronological 70/15/15 split — no random shuffling.
    """

    def __init__(self):
        self.models:  Dict = {}
        self.results: Dict = {}

    def fit_all(self, df: pd.DataFrame, feature_cols: List[str] = None) -> Dict:
        tgt_cols = [c for c in TARGET_COLS if c in df.columns]
        if feature_cols is None:
            feature_cols = [c for c in FEATURE_COLS if c in df.columns]

        n = len(df)
        n_train = int(n * 0.70)
        n_val   = int(n * 0.15)
        train_df = df.iloc[:n_train]
        test_df  = df.iloc[n_train + n_val:]

        X_train = train_df[feature_cols].fillna(0).values
        X_test  = test_df[feature_cols].fillna(0).values

        for tgt in tgt_cols:
            y_train = train_df[tgt].fillna(0).values
            y_test  = test_df[tgt].fillna(0).values
            self.results[tgt] = {}
            self._fit_arima(tgt, train_df[tgt], test_df[tgt])
            self._fit_rf(tgt, X_train, y_train, X_test, y_test, feature_cols)
            self._fit_xgb(tgt, X_train, y_train, X_test, y_test)
        return self.results

    def _fit_arima(self, tgt, train_series, test_series):
        try:
            from statsmodels.tsa.arima.model import ARIMA
            best_aic, best_order, best_model = np.inf, (1,1,1), None
            for p in range(3):
                for d in range(2):
                    for q in range(3):
                        try:
                            m = ARIMA(train_series.fillna(0), order=(p,d,q)).fit()
                            if m.aic < best_aic:
                                best_aic, best_order, best_model = m.aic, (p,d,q), m
                        except Exception:
                            pass
            if best_model is None:
                return
            fc = best_model.forecast(len(test_series))
            m  = _metrics(test_series.fillna(0).values, fc.values)
            m["order"] = best_order
            m["AIC"]   = round(best_aic, 2)
            self.results[tgt]["ARIMA"] = m
            self.models[f"ARIMA_{tgt}"] = best_model
            logger.info(f"ARIMA({best_order}) for {tgt}: MAE={m['MAE']}")
        except ImportError:
            logger.warning("statsmodels not available — skipping ARIMA")
        except Exception as e:
            logger.warning(f"ARIMA failed for {tgt}: {e}")

    def _fit_rf(self, tgt, X_tr, y_tr, X_te, y_te, feat_cols):
        param_grid = {"n_estimators":[100,200], "max_depth":[5,10,None],
                      "min_samples_split":[2,5]}
        best_mae, best_params, best_mdl = np.inf, None, None
        tscv = TimeSeriesSplit(n_splits=5)
        for params in ParameterGrid(param_grid):
            maes = []
            for tr_idx, va_idx in tscv.split(X_tr):
                rf = RandomForestRegressor(random_state=42, n_jobs=-1, **params)
                rf.fit(X_tr[tr_idx], y_tr[tr_idx])
                maes.append(mean_absolute_error(y_tr[va_idx], rf.predict(X_tr[va_idx])))
            avg = np.mean(maes)
            if avg < best_mae:
                best_mae, best_params = avg, params
                rf_final = RandomForestRegressor(random_state=42, n_jobs=-1, **params)
                rf_final.fit(X_tr, y_tr)
                best_mdl = rf_final
        m = _metrics(y_te, best_mdl.predict(X_te))
        m["best_params"] = best_params
        m["feature_importances"] = dict(zip(feat_cols,
                                            best_mdl.feature_importances_.tolist()))
        self.results[tgt]["RandomForest"] = m
        self.models[f"RF_{tgt}"] = best_mdl
        logger.info(f"RandomForest for {tgt}: MAE={m['MAE']}")

    def _fit_xgb(self, tgt, X_tr, y_tr, X_te, y_te):
        param_grid = {"learning_rate":[0.05,0.1], "max_depth":[4,6],
                      "subsample":[0.8,1.0], "reg_alpha":[0,0.1], "reg_lambda":[1,2]}
        best_mae, best_params, best_mdl = np.inf, None, None
        tscv = TimeSeriesSplit(n_splits=5)
        for params in list(ParameterGrid(param_grid))[:16]:   # cap grid for speed
            maes = []
            for tr_idx, va_idx in tscv.split(X_tr):
                xm = xgb.XGBRegressor(random_state=42, n_estimators=200,
                                      verbosity=0, **params)
                xm.fit(X_tr[tr_idx], y_tr[tr_idx])
                maes.append(mean_absolute_error(y_tr[va_idx], xm.predict(X_tr[va_idx])))
            avg = np.mean(maes)
            if avg < best_mae:
                best_mae, best_params = avg, params
                xm_final = xgb.XGBRegressor(random_state=42, n_estimators=200,
                                             verbosity=0, **params)
                xm_final.fit(X_tr, y_tr)
                best_mdl = xm_final
        m = _metrics(y_te, best_mdl.predict(X_te))
        m["best_params"] = best_params
        self.results[tgt]["XGBoost"] = m
        self.models[f"XGB_{tgt}"] = best_mdl
        logger.info(f"XGBoost for {tgt}: MAE={m['MAE']}")

# ── HybridCNNLSTM ─────────────────────────────────────────────────────────────

USE_PYTORCH = False   # flip to True for PyTorch backend

class HybridCNNLSTM:
    """
    4-stage Hybrid CNN-LSTM model for multi-output time-series regression.

    Ablation configs:
        CNN_ONLY        — only convolutional branches
        LSTM_ONLY       — only stacked LSTM layers
        CNN_LSTM        — full hybrid (no attention)
        CNN_LSTM_ATTENTION — full hybrid with additive attention
    """

    ABLATION_CONFIGS = ["CNN_ONLY", "LSTM_ONLY", "CNN_LSTM", "CNN_LSTM_ATTENTION"]

    def __init__(self, config: str = "CNN_LSTM",
                 bidirectional: bool = False,
                 use_attention: bool = False,
                 epochs: int = 100,
                 batch_size: int = 32,
                 n_targets: int = 3):
        assert config in self.ABLATION_CONFIGS, f"config must be one of {self.ABLATION_CONFIGS}"
        self.config       = config
        self.bidirectional = bidirectional
        self.use_attention = (config == "CNN_LSTM_ATTENTION")
        self.epochs       = epochs
        self.batch_size   = batch_size
        self.n_targets    = n_targets
        self.model        = None
        self.history      = None
        self._n_features  = None
        self._timesteps   = None

    # ── build ─────────────────────────────────────────────────────────────────

    def _build(self, timesteps: int, n_features: int):
        import tensorflow as tf
        tf.random.set_seed(42)
        from tensorflow.keras import layers, Model, Input

        inp = Input(shape=(timesteps, n_features), name="sequence_input")

        if self.config == "LSTM_ONLY":
            x = inp
            x = self._lstm_block(x)
        elif self.config == "CNN_ONLY":
            x = self._cnn_block(inp)
            x = layers.Flatten()(x)
        else:
            # CNN stage
            cnn_out = self._cnn_block(inp)
            # Optional attention between CNN and LSTM
            if self.use_attention:
                cnn_out = self._attention_block(cnn_out)
            # LSTM stage
            x = self._lstm_block(cnn_out)

        # Dense output
        x = layers.Dense(64, activation="relu")(x)
        x = layers.Dense(32, activation="relu")(x)
        out = layers.Dense(self.n_targets, activation="linear", name="output")(x)

        self.model = Model(inputs=inp, outputs=out, name=f"HybridCNNLSTM_{self.config}")
        self.model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
            loss="mse",
            metrics=["mae"]
        )
        self._timesteps = timesteps
        self._n_features = n_features

    def _cnn_block(self, inp):
        from tensorflow.keras import layers
        # Two parallel branches — kernel sizes 3 and 7 (multi-scale)
        b3 = layers.Conv1D(64, 3, padding="same", activation="relu")(inp)
        b3 = layers.BatchNormalization()(b3)
        b3 = layers.MaxPooling1D(2, padding="same")(b3)
        b7 = layers.Conv1D(64, 7, padding="same", activation="relu")(inp)
        b7 = layers.BatchNormalization()(b7)
        b7 = layers.MaxPooling1D(2, padding="same")(b7)
        return layers.Concatenate(axis=-1)([b3, b7])

    def _lstm_block(self, x):
        from tensorflow.keras import layers
        lstm_cls = layers.Bidirectional if self.bidirectional else lambda l: l
        x = lstm_cls(layers.LSTM(128, return_sequences=True))(x)
        x = layers.Dropout(0.2)(x)
        x = lstm_cls(layers.LSTM(64, return_sequences=False))(x)
        return x

    def _attention_block(self, x):
        """
        Lightweight additive attention (NOT full multi-head self-attention).
        Uses a subclassed Layer instead of Lambda to avoid Keras shape-inference errors
        (AttributeError: NoneType / NotImplementedError: output_shape).
        """
        import tensorflow as tf
        from tensorflow.keras import layers

        class _WeightedSum(layers.Layer):
            """Weighted sum over the time axis: (B, T, C) -> (B, C)."""
            def call(self, inputs):
                ctx, alpha = inputs                          # alpha: (B, T, 1)
                return tf.reduce_sum(ctx * alpha, axis=1)   # (B, C)

            def compute_output_shape(self, input_shape):
                # input_shape = [(B, T, C), (B, T, 1)]
                return (input_shape[0][0], input_shape[0][2])

        score = layers.Dense(1, activation="tanh")(x)      # (batch, T, 1)
        alpha = layers.Softmax(axis=1)(score)               # (batch, T, 1)
        ctx   = _WeightedSum()([x, alpha])                  # (batch, C)
        # Re-expand to (batch, 1, C) so the downstream LSTM block
        # receives a valid 3-D sequence (ndim=3 is required by LSTM).
        ctx   = layers.Reshape((1, ctx.shape[-1]))(ctx)     # (batch, 1, C)
        return ctx

    # ── fit / predict / evaluate ──────────────────────────────────────────────

    def fit(self, X_train: np.ndarray, y_train: np.ndarray,
            X_val: np.ndarray = None, y_val: np.ndarray = None):
        import tensorflow as tf
        _, timesteps, n_features = X_train.shape
        self._build(timesteps, n_features)

        cbs = [
            tf.keras.callbacks.EarlyStopping(
                patience=15, restore_best_weights=True, monitor="val_loss"),
            tf.keras.callbacks.ReduceLROnPlateau(
                patience=5, factor=0.5, monitor="val_loss", verbose=0),
        ]
        val_data = (X_val, y_val) if X_val is not None else None
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=val_data,
            epochs=self.epochs, batch_size=self.batch_size,
            callbacks=cbs, verbose=0   # verbose=0: avoids sys.stdout=None crash in daemon threads
        )
        return self.history

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.model is not None, "Model not trained yet"
        return self.model.predict(X, verbose=0)

    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, Dict]:
        preds  = self.predict(X_test)
        tgt_names = TARGET_COLS[:self.n_targets]
        results = {}
        for i, tgt in enumerate(tgt_names):
            m  = _metrics(y_test[:, i], preds[:, i])
            ci = _bootstrap_ci(y_test[:, i], preds[:, i])
            m.update(ci)
            results[tgt] = m
        return results

    def save(self, path: str):
        assert self.model is not None
        self.model.save(path)
        logger.info(f"Model saved → {path}")

    def load(self, path: str):
        import tensorflow as tf
        self.model = tf.keras.models.load_model(path)
        logger.info(f"Model loaded ← {path}")

    def cross_validate(self, X: np.ndarray, y: np.ndarray,
                       n_splits: int = 5, mode: str = "expanding") -> Dict:
        """Time-series cross-validation. mode = 'expanding' or 'sliding'."""
        n = len(X)
        fold_size = n // (n_splits + 1)
        fold_results = {tgt: {"MAE":[], "RMSE":[], "MAPE":[], "R2":[]}
                        for tgt in TARGET_COLS[:self.n_targets]}
        for k in range(n_splits):
            if mode == "expanding":
                tr_end = fold_size * (k + 1)
                te_end = tr_end + fold_size
            else:
                tr_start = fold_size * k
                tr_end   = tr_start + fold_size * 2
                te_end   = tr_end + fold_size
                if te_end > n:
                    break
                X, y = X, y   # silence lint
            tr_end = min(tr_end, n - 1)
            te_end = min(te_end, n)
            if mode == "expanding":
                X_tr, y_tr = X[:tr_end], y[:tr_end]
            else:
                X_tr, y_tr = X[tr_start:tr_end], y[tr_start:tr_end]
            X_te, y_te = X[tr_end:te_end], y[tr_end:te_end]
            if len(X_tr) < 10 or len(X_te) < 2:
                continue
            import tensorflow as tf
            tf.random.set_seed(42)
            self._build(X_tr.shape[1], X_tr.shape[2])
            self.model.fit(X_tr, y_tr, epochs=min(self.epochs, 30),
                           batch_size=self.batch_size, verbose=0)
            ev = self.evaluate(X_te, y_te)
            for tgt, ms in ev.items():
                for metric in ["MAE","RMSE","MAPE","R2"]:
                    fold_results[tgt][metric].append(ms[metric])
        summary = {}
        for tgt, ms in fold_results.items():
            summary[tgt] = {
                m: f"{np.mean(v):.4f} ± {np.std(v):.4f}"
                for m, v in ms.items() if v
            }
        return summary

# ── ModelEvaluator ────────────────────────────────────────────────────────────

class ModelEvaluator:
    """
    Comparative evaluation of all trained models on the held-out test set.
    Includes statistical tests, bootstrapped CIs, and directional bias detection.
    """

    def __init__(self):
        self.results_df: Optional[pd.DataFrame] = None
        self.model_comparison_dict: Dict = {}

    def evaluate_all(self, predictions: Dict[str, np.ndarray],
                     y_test: np.ndarray,
                     tgt_names: List[str] = None) -> pd.DataFrame:
        if tgt_names is None:
            tgt_names = TARGET_COLS[:y_test.shape[1]]

        rows = []
        for model_name, preds in predictions.items():
            for i, tgt in enumerate(tgt_names):
                yt = y_test[:, i]
                yp = preds[:, i] if preds.ndim > 1 else preds
                m  = _metrics(yt, yp)
                ci = _bootstrap_ci(yt, yp)
                bias = self._directional_bias(yt, yp)
                row = {"model": model_name, "target": tgt, **m, **ci, **bias}
                rows.append(row)

        self.results_df = pd.DataFrame(rows)

        # Statistical tests: CNN-LSTM vs each baseline
        stat_tests = {}
        if "CNN_LSTM" in predictions:
            cnn_preds = predictions["CNN_LSTM"]
            for model_name, preds in predictions.items():
                if model_name == "CNN_LSTM":
                    continue
                for i, tgt in enumerate(tgt_names):
                    yt = y_test[:, i]
                    cnn_err  = np.abs(yt - cnn_preds[:,i])
                    base_err = np.abs(yt - (preds[:,i] if preds.ndim>1 else preds))
                    n = min(len(cnn_err), len(base_err))
                    t_stat, t_p = stats.ttest_rel(cnn_err[:n], base_err[:n])
                    w_stat, w_p = stats.wilcoxon(cnn_err[:n], base_err[:n],
                                                  zero_method="wilcox",
                                                  alternative="two-sided")
                    stat_tests[f"CNN_LSTM_vs_{model_name}_{tgt}"] = {
                        "t_stat": round(float(t_stat),4), "t_pvalue": round(float(t_p),4),
                        "wilcoxon_stat": round(float(w_stat),4),
                        "wilcoxon_pvalue": round(float(w_p),4),
                    }

        self.model_comparison_dict = {
            "metrics": self.results_df.to_dict(orient="records"),
            "statistical_tests": stat_tests,
        }
        return self.results_df

    def _directional_bias(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict:
        """Flag systematic under-prediction during high-demand periods (top decile)."""
        threshold = np.percentile(y_true, 90)
        mask_high = y_true >= threshold
        if mask_high.sum() < 2:
            return {"high_demand_bias": None, "underpredicts_high_demand": None}
        residuals_high = y_pred[mask_high] - y_true[mask_high]
        mean_bias = float(np.mean(residuals_high))
        return {
            "high_demand_bias": round(mean_bias, 4),
            "underpredicts_high_demand": bool(mean_bias < 0),
        }

# ── ScalabilityBenchmark ──────────────────────────────────────────────────────

def ScalabilityBenchmark(df: pd.DataFrame,
                         fe: FeatureEngineer,
                         model: HybridCNNLSTM) -> List[Dict]:
    """
    Benchmark CNN-LSTM inference across dataset scales.
    Returns list of dicts: {scale_pct, n_rows, feature_time_sec,
                             inference_time_sec, throughput_rows_per_sec}
    """
    results = []
    for pct in [10, 25, 50, 75, 100]:
        n = max(int(len(df) * pct / 100), model.lookback + 5 if hasattr(model, 'lookback') else 20)
        n = min(n, len(df))
        sub = df.iloc[:n].copy()

        t0 = time.perf_counter()
        enriched = fe.engineer(sub)
        X, y = fe.build_sequences(enriched)
        feat_time = time.perf_counter() - t0

        if len(X) < 2:
            continue

        t1 = time.perf_counter()
        if model.model is not None:
            _ = model.predict(X)
        inf_time = time.perf_counter() - t1
        if inf_time == 0:
            inf_time = 1e-6

        results.append({
            "scale_pct":             pct,
            "n_rows":                n,
            "feature_time_sec":      round(feat_time, 4),
            "inference_time_sec":    round(inf_time, 4),
            "throughput_rows_per_sec": round(n / inf_time, 1),
        })
        logger.info(f"Benchmark {pct}%: {n} rows, feat={feat_time:.2f}s, inf={inf_time:.2f}s")
    return results


# ── CLI self-test ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Running DataLoader self-test on MIMIC-IV zip…")
    loader = DataLoader()
    df = loader.load("/mnt/user-data/uploads/mimic-iv-clinical-database.zip")
    print(f"Master shape: {df.shape}")
    print(loader.report)

    print("\nRunning FeatureEngineer…")
    fe = FeatureEngineer(lookback_days=14)
    df_feat = fe.engineer(df)
    print(f"Feature matrix: {df_feat.shape} | Features: {len(FEATURE_COLS)}")

    X, y = fe.build_sequences(df_feat)
    print(f"Sequences: X={X.shape}, y={y.shape}")
    print("pipeline.py self-test PASSED ✅")
