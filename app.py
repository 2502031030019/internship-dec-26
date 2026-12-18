"""
King County House Price Prediction System
=========================================
Single-file Streamlit application for exploring the King County housing dataset,
training and comparing regression models, predicting home prices with comparable
sales lookup, and running batch CSV valuations.

Run locally:
    pip install streamlit pandas numpy scikit-learn altair
    streamlit run app.py
"""

from __future__ import annotations

import inspect
import time
from pathlib import Path
from typing import Any

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ---------------------------------------------------------------------------
# Configuration & Constants
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="House Price Prediction System",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

DEFAULT_DATA_PATHS = [
    Path(__file__).resolve().parent / "kc_house_data.csv",
    Path.cwd() / "kc_house_data.csv",
    Path(r"c:\Users\Saumya\AppData\Local\Temp\kc_house_data.csv"),
]

REQUIRED_FEATURE_COLUMNS = [
    "bedrooms",
    "bathrooms",
    "sqft_living",
    "sqft_lot",
    "floors",
    "waterfront",
    "view",
    "condition",
    "grade",
    "sqft_above",
    "sqft_basement",
    "yr_built",
    "yr_renovated",
    "zipcode",
    "lat",
    "long",
    "sqft_living15",
    "sqft_lot15",
]

ENGINEERED_NUMERIC_FEATURES = [
    "bedrooms",
    "bathrooms",
    "sqft_living",
    "sqft_lot",
    "floors",
    "waterfront",
    "view",
    "condition",
    "grade",
    "sqft_above",
    "sqft_basement",
    "yr_built",
    "yr_renovated",
    "lat",
    "long",
    "sqft_living15",
    "sqft_lot15",
    "sale_year",
    "sale_month",
    "house_age",
    "is_renovated",
    "years_since_renovation",
    "basement_ratio",
    "living_vs_neighbors",
    "lot_vs_neighbors",
    "bath_per_bed",
]

CATEGORICAL_FEATURES = ["zipcode"]

GRADE_DESCRIPTIONS = {
    1: "1 - Cabin / Substandard",
    2: "2 - Substandard",
    3: "3 - Poor",
    4: "4 - Low",
    5: "5 - Fair",
    6: "6 - Low Average",
    7: "7 - Average",
    8: "8 - Good",
    9: "9 - Better",
    10: "10 - Very Good",
    11: "11 - Excellent",
    12: "12 - Luxury",
    13: "13 - Mansion",
}

CONDITION_DESCRIPTIONS = {
    1: "1 - Poor",
    2: "2 - Fair",
    3: "3 - Average",
    4: "4 - Good",
    5: "5 - Very Good",
}

VIEW_DESCRIPTIONS = {
    0: "0 - No View",
    1: "1 - Fair",
    2: "2 - Average",
    3: "3 - Good",
    4: "4 - Excellent",
}

PROPERTY_PRESETS = {
    "Starter Home (South Seattle 98118)": {
        "bedrooms": 3,
        "bathrooms": 1.75,
        "sqft_living": 1420,
        "sqft_lot": 5200,
        "floors": 1.0,
        "waterfront": 0,
        "view": 0,
        "condition": 3,
        "grade": 7,
        "sqft_basement": 220,
        "yr_built": 1954,
        "yr_renovated": 0,
        "zipcode": "98118",
        "lat": 47.5430,
        "long": -122.2730,
        "sqft_living15": 1480,
        "sqft_lot15": 5200,
    },
    "Family Home (Bellevue 98006)": {
        "bedrooms": 4,
        "bathrooms": 2.5,
        "sqft_living": 2650,
        "sqft_lot": 9600,
        "floors": 2.0,
        "waterfront": 0,
        "view": 1,
        "condition": 4,
        "grade": 9,
        "sqft_basement": 450,
        "yr_built": 1988,
        "yr_renovated": 0,
        "zipcode": "98006",
        "lat": 47.5580,
        "long": -122.1500,
        "sqft_living15": 2520,
        "sqft_lot15": 9500,
    },
    "Waterfront Estate (Medina 98039)": {
        "bedrooms": 5,
        "bathrooms": 4.5,
        "sqft_living": 5200,
        "sqft_lot": 22000,
        "floors": 2.0,
        "waterfront": 1,
        "view": 4,
        "condition": 4,
        "grade": 12,
        "sqft_basement": 1200,
        "yr_built": 2004,
        "yr_renovated": 0,
        "zipcode": "98039",
        "lat": 47.6240,
        "long": -122.2350,
        "sqft_living15": 3950,
        "sqft_lot15": 18500,
    },
}


# ---------------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------------

st.markdown(
    """
    <style>
    .hero-card {
        padding: 1.25rem 1.5rem;
        border-radius: 14px;
        background: linear-gradient(135deg, rgba(37, 99, 235, 0.14), rgba(16, 185, 129, 0.12));
        border: 1px solid rgba(128, 128, 128, 0.25);
        margin-bottom: 1rem;
    }
    .pred-banner {
        padding: 1.4rem 1.6rem;
        border-radius: 14px;
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.16), rgba(59, 130, 246, 0.14));
        border: 1px solid rgba(16, 185, 129, 0.4);
        margin: 0.5rem 0 1rem 0;
    }
    .pred-label {
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        opacity: 0.8;
        margin-bottom: 0.2rem;
    }
    .pred-value {
        font-size: 2.35rem;
        font-weight: 700;
        line-height: 1.15;
    }
    .pred-sub {
        font-size: 0.95rem;
        opacity: 0.88;
        margin-top: 0.4rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Data Loading & Feature Engineering
# ---------------------------------------------------------------------------

def resolve_default_csv() -> Path | None:
    """Return the first existing default dataset path, if any."""
    for path in DEFAULT_DATA_PATHS:
        if path.exists() and path.is_file():
            return path
    return None


def clean_housing_dataframe(raw_df: pd.DataFrame, require_price: bool = True) -> pd.DataFrame:
    """Parse raw King County CSV columns into clean numeric/string types."""
    df = raw_df.copy()
    df["_orig_pos"] = np.arange(len(df))
    df.columns = [str(col).strip() for col in df.columns]

    missing_cols = [c for c in REQUIRED_FEATURE_COLUMNS if c not in df.columns]
    if require_price and "price" not in df.columns:
        missing_cols.insert(0, "price")
    if missing_cols:
        raise ValueError(f"Dataset is missing required columns: {', '.join(missing_cols)}")

    if "date" in df.columns:
        parsed_dates = pd.to_datetime(df["date"].astype(str).str.strip(), format="%Y%m%dT%H%M%S", errors="coerce")
        if parsed_dates.isna().all():
            parsed_dates = pd.to_datetime(df["date"], errors="coerce")
        df["sale_date"] = parsed_dates
        df["sale_year"] = parsed_dates.dt.year.fillna(2015).astype(int)
        df["sale_month"] = parsed_dates.dt.month.fillna(5).astype(int)
    else:
        df["sale_date"] = pd.Timestamp("2015-05-01")
        df["sale_year"] = 2015
        df["sale_month"] = 5

    numeric_cols = [c for c in REQUIRED_FEATURE_COLUMNS if c != "zipcode"]
    if "price" in df.columns:
        numeric_cols = ["price"] + numeric_cols

    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["zipcode"] = df["zipcode"].astype(str).str.strip().str.replace('"', "", regex=False).str.zfill(5)
    df = df.dropna(subset=numeric_cols + ["zipcode"]).reset_index(drop=True)

    if require_price:
        df = df[df["price"] > 0].reset_index(drop=True)

    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create consistent model features for both training and inference."""
    feat = pd.DataFrame(index=df.index)
    for col in REQUIRED_FEATURE_COLUMNS:
        feat[col] = df[col]

    sale_year = df["sale_year"] if "sale_year" in df.columns else pd.Series(2015, index=df.index)
    sale_month = df["sale_month"] if "sale_month" in df.columns else pd.Series(5, index=df.index)

    feat["sale_year"] = sale_year.astype(int)
    feat["sale_month"] = sale_month.astype(int)
    feat["house_age"] = np.maximum(0, feat["sale_year"] - feat["yr_built"])
    feat["is_renovated"] = (feat["yr_renovated"] > 0).astype(int)
    feat["years_since_renovation"] = np.where(
        feat["yr_renovated"] > 0,
        np.maximum(0, feat["sale_year"] - feat["yr_renovated"]),
        feat["house_age"],
    )
    feat["basement_ratio"] = feat["sqft_basement"] / np.maximum(feat["sqft_living"], 1.0)
    feat["living_vs_neighbors"] = feat["sqft_living"] / np.maximum(feat["sqft_living15"], 1.0)
    feat["lot_vs_neighbors"] = feat["sqft_lot"] / np.maximum(feat["sqft_lot15"], 1.0)
    feat["bath_per_bed"] = feat["bathrooms"] / np.maximum(feat["bedrooms"], 1.0)
    feat["zipcode"] = feat["zipcode"].astype(str)
    return feat[ENGINEERED_NUMERIC_FEATURES + CATEGORICAL_FEATURES]


@st.cache_data(show_spinner=False)
def load_dataset_from_path(path_str: str) -> pd.DataFrame:
    raw_df = pd.read_csv(path_str)
    return clean_housing_dataframe(raw_df, require_price=True)


@st.cache_data(show_spinner=False)
def load_dataset_from_bytes(file_bytes: bytes) -> pd.DataFrame:
    from io import BytesIO

    raw_df = pd.read_csv(BytesIO(file_bytes))
    return clean_housing_dataframe(raw_df, require_price=True)


# ---------------------------------------------------------------------------
# Modeling Helpers
# ---------------------------------------------------------------------------

def _make_ohe() -> OneHotEncoder:
    """Create a dense OneHotEncoder compatible across scikit-learn versions."""
    params = inspect.signature(OneHotEncoder).parameters
    if "sparse_output" in params:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    return OneHotEncoder(handle_unknown="ignore", sparse=False)


def build_model_pipeline(model_name: str, use_log_target: bool = True) -> Any:
    """Build a preprocessing + regression pipeline for the selected model."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), ENGINEERED_NUMERIC_FEATURES),
            ("cat", _make_ohe(), CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )

    if model_name == "HistGradientBoosting":
        estimator = HistGradientBoostingRegressor(
            max_iter=350,
            learning_rate=0.06,
            max_leaf_nodes=45,
            min_samples_leaf=20,
            l2_regularization=1.0,
            random_state=42,
        )
    elif model_name == "RandomForest":
        estimator = RandomForestRegressor(
            n_estimators=160,
            max_depth=20,
            min_samples_leaf=2,
            n_jobs=-1,
            random_state=42,
        )
    elif model_name == "Ridge Regression":
        estimator = Ridge(alpha=5.0)
    else:
        raise ValueError(f"Unsupported model: {model_name}")

    pipe = Pipeline([("prep", preprocessor), ("model", estimator)])
    if use_log_target:
        return TransformedTargetRegressor(
            regressor=pipe,
            func=np.log1p,
            inverse_func=np.expm1,
        )
    return pipe


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute standard regression metrics."""
    y_pred_clean = np.maximum(0.0, y_pred)
    return {
        "r2": float(r2_score(y_true, y_pred_clean)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred_clean))),
        "mae": float(mean_absolute_error(y_true, y_pred_clean)),
        "mape": float(mean_absolute_percentage_error(y_true, y_pred_clean) * 100.0),
    }


@st.cache_resource(show_spinner=False)
def train_selected_model(
    data_signature: tuple[int, float],
    _df: pd.DataFrame,
    model_name: str,
    use_log_target: bool,
) -> dict[str, Any]:
    """Train the active model on an 80/20 split and gather diagnostics."""
    del data_signature  # used only for cache invalidation
    X = engineer_features(_df)
    y = _df["price"].to_numpy(dtype=float)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    pipeline = build_model_pipeline(model_name, use_log_target=use_log_target)
    t0 = time.perf_counter()
    pipeline.fit(X_train, y_train)
    train_seconds = time.perf_counter() - t0

    y_pred = np.maximum(0.0, pipeline.predict(X_test))
    metrics = compute_metrics(y_test, y_pred)

    # Estimate typical percentage error band from test residuals
    rel_errors = np.abs(y_test - y_pred) / np.maximum(y_test, 1.0)
    median_rel_err = float(np.median(rel_errors))

    # Permutation importance on a subsample of test set for speed
    sample_n = min(1200, len(X_test))
    X_imp = X_test.iloc[:sample_n]
    y_imp = y_test[:sample_n]
    perm = permutation_importance(
        pipeline,
        X_imp,
        y_imp,
        n_repeats=4,
        random_state=42,
        scoring="r2",
    )
    importance_df = (
        pd.DataFrame(
            {
                "feature": X.columns,
                "importance": perm.importances_mean,
            }
        )
        .sort_values("importance", ascending=False)
        .head(12)
        .reset_index(drop=True)
    )

    eval_df = pd.DataFrame(
        {
            "actual": y_test,
            "predicted": y_pred,
            "residual": y_test - y_pred,
        }
    )

    return {
        "model_name": model_name,
        "use_log_target": use_log_target,
        "pipeline": pipeline,
        "metrics": metrics,
        "train_seconds": train_seconds,
        "median_rel_err": median_rel_err,
        "importance_df": importance_df,
        "eval_df": eval_df,
    }


@st.cache_resource(show_spinner=False)
def benchmark_all_models(
    data_signature: tuple[int, float],
    _df: pd.DataFrame,
    use_log_target: bool,
) -> pd.DataFrame:
    """Train and compare all three built-in models on the same split."""
    del data_signature
    X = engineer_features(_df)
    y = _df["price"].to_numpy(dtype=float)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    rows = []
    for name in ["HistGradientBoosting", "RandomForest", "Ridge Regression"]:
        pipe = build_model_pipeline(name, use_log_target=use_log_target)
        t0 = time.perf_counter()
        pipe.fit(X_train, y_train)
        elapsed = time.perf_counter() - t0
        preds = np.maximum(0.0, pipe.predict(X_test))
        m = compute_metrics(y_test, preds)
        rows.append(
            {
                "Model": name,
                "R2 Score": m["r2"],
                "RMSE ($)": m["rmse"],
                "MAE ($)": m["mae"],
                "MAPE (%)": m["mape"],
                "Train Time (s)": elapsed,
            }
        )
    return pd.DataFrame(rows).sort_values("R2 Score", ascending=False).reset_index(drop=True)


@st.cache_resource(show_spinner=False)
def build_comp_index(data_signature: tuple[int, float], _df: pd.DataFrame) -> tuple[NearestNeighbors, StandardScaler]:
    """Fit a nearest-neighbor index on key location/size/quality attributes."""
    del data_signature
    comp_cols = ["lat", "long", "sqft_living", "grade", "bedrooms", "bathrooms", "waterfront"]
    scaler = StandardScaler()
    scaled = scaler.fit_transform(_df[comp_cols].to_numpy(dtype=float))
    # Weight location & living space slightly higher for realistic comps
    weights = np.array([2.2, 2.2, 1.8, 1.4, 0.8, 0.8, 2.0])
    nn = NearestNeighbors(n_neighbors=5, metric="euclidean")
    nn.fit(scaled * weights)
    return nn, scaler


def find_comparable_homes(
    df: pd.DataFrame,
    nn: NearestNeighbors,
    scaler: StandardScaler,
    query_row: pd.DataFrame,
) -> pd.DataFrame:
    """Return the 5 most similar actual sales from the dataset."""
    comp_cols = ["lat", "long", "sqft_living", "grade", "bedrooms", "bathrooms", "waterfront"]
    weights = np.array([2.2, 2.2, 1.8, 1.4, 0.8, 0.8, 2.0])
    q_scaled = scaler.transform(query_row[comp_cols].to_numpy(dtype=float)) * weights
    distances, indices = nn.kneighbors(q_scaled)
    comps = df.iloc[indices[0]].copy()
    comps["similarity_distance"] = distances[0]
    display_cols = [
        "price",
        "bedrooms",
        "bathrooms",
        "sqft_living",
        "sqft_lot",
        "floors",
        "grade",
        "yr_built",
        "zipcode",
        "waterfront",
        "lat",
        "long",
    ]
    return comps[display_cols].reset_index(drop=True)


def compute_local_sensitivity(
    pipeline: Any,
    input_df: pd.DataFrame,
    base_pred: float,
    df_ref: pd.DataFrame,
) -> pd.DataFrame:
    """Compare the property prediction against median-baseline perturbations."""
    baselines = {
        "sqft_living": ("Living Area", float(df_ref["sqft_living"].median())),
        "grade": ("Build Grade", float(df_ref["grade"].median())),
        "lat": ("Latitude (N-S Location)", float(df_ref["lat"].median())),
        "long": ("Longitude (E-W Location)", float(df_ref["long"].median())),
        "waterfront": ("Waterfront", 0),
        "view": ("View Score", 0),
        "bathrooms": ("Bathrooms", float(df_ref["bathrooms"].median())),
        "yr_built": ("Year Built", float(df_ref["yr_built"].median())),
        "sqft_living15": ("Neighbors' Living SqFt", float(df_ref["sqft_living15"].median())),
    }
    impacts = []
    for col, (label, med_val) in baselines.items():
        perturbed = input_df.copy()
        perturbed[col] = med_val
        if col == "sqft_living":
            perturbed["sqft_above"] = max(0.0, float(med_val) - float(perturbed["sqft_basement"].iloc[0]))
        alt_pred = max(0.0, float(pipeline.predict(engineer_features(perturbed))[0]))
        impacts.append({"Factor": label, "Price Impact ($)": base_pred - alt_pred})

    imp_df = pd.DataFrame(impacts)
    imp_df["abs_impact"] = imp_df["Price Impact ($)"].abs()
    return imp_df.sort_values("abs_impact", ascending=False).drop(columns=["abs_impact"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Session State Helpers for Predictor Inputs
# ---------------------------------------------------------------------------

def init_predictor_state(df: pd.DataFrame, zip_centroids: pd.DataFrame) -> None:
    """Initialize predictor form state once using dataset medians."""
    if "pred_initialized" in st.session_state:
        return
    default_zip = "98115" if "98115" in zip_centroids.index else str(zip_centroids.index[0])
    st.session_state["inp_bedrooms"] = int(round(df["bedrooms"].median()))
    st.session_state["inp_bathrooms"] = float(round(df["bathrooms"].median() * 4) / 4)
    st.session_state["inp_sqft_living"] = int(round(df["sqft_living"].median()))
    st.session_state["inp_sqft_lot"] = int(round(df["sqft_lot"].median()))
    st.session_state["inp_floors"] = float(round(df["floors"].median() * 2) / 2)
    st.session_state["inp_waterfront"] = False
    st.session_state["inp_view"] = 0
    st.session_state["inp_condition"] = int(round(df["condition"].median()))
    st.session_state["inp_grade"] = int(round(df["grade"].median()))
    st.session_state["inp_sqft_basement"] = int(round(df["sqft_basement"].median()))
    st.session_state["inp_yr_built"] = int(round(df["yr_built"].median()))
    st.session_state["inp_yr_renovated"] = 0
    st.session_state["inp_zipcode"] = default_zip
    st.session_state["inp_lat"] = float(zip_centroids.loc[default_zip, "lat"])
    st.session_state["inp_long"] = float(zip_centroids.loc[default_zip, "long"])
    st.session_state["inp_sqft_living15"] = int(round(df["sqft_living15"].median()))
    st.session_state["inp_sqft_lot15"] = int(round(df["sqft_lot15"].median()))
    st.session_state["pred_initialized"] = True


def apply_preset(preset_name: str, zip_centroids: pd.DataFrame) -> None:
    """Apply a property preset into session state."""
    preset = PROPERTY_PRESETS[preset_name]
    st.session_state["inp_bedrooms"] = preset["bedrooms"]
    st.session_state["inp_bathrooms"] = preset["bathrooms"]
    st.session_state["inp_sqft_living"] = preset["sqft_living"]
    st.session_state["inp_sqft_lot"] = preset["sqft_lot"]
    st.session_state["inp_floors"] = preset["floors"]
    st.session_state["inp_waterfront"] = bool(preset["waterfront"])
    st.session_state["inp_view"] = preset["view"]
    st.session_state["inp_condition"] = preset["condition"]
    st.session_state["inp_grade"] = preset["grade"]
    st.session_state["inp_sqft_basement"] = preset["sqft_basement"]
    st.session_state["inp_yr_built"] = preset["yr_built"]
    st.session_state["inp_yr_renovated"] = preset["yr_renovated"]
    z = preset["zipcode"] if preset["zipcode"] in zip_centroids.index else str(zip_centroids.index[0])
    st.session_state["inp_zipcode"] = z
    st.session_state["inp_lat"] = float(preset["lat"])
    st.session_state["inp_long"] = float(preset["long"])
    st.session_state["inp_sqft_living15"] = preset["sqft_living15"]
    st.session_state["inp_sqft_lot15"] = preset["sqft_lot15"]


def on_zipcode_change(zip_centroids: pd.DataFrame) -> None:
    """Snap latitude and longitude to the chosen zipcode's centroid."""
    z = st.session_state.get("inp_zipcode")
    if z in zip_centroids.index:
        st.session_state["inp_lat"] = float(zip_centroids.loc[z, "lat"])
        st.session_state["inp_long"] = float(zip_centroids.loc[z, "long"])


# ---------------------------------------------------------------------------
# Main Application
# ---------------------------------------------------------------------------

def main() -> None:
    st.markdown(
        """
        <div class="hero-card">
            <h2 style="margin:0;">🏠 House Price Prediction System</h2>
            <p style="margin:0.35rem 0 0 0; opacity:0.88;">
                Interactive valuation, King County market analytics, model benchmarking,
                comparable sales lookup, and batch CSV scoring — all in one file.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Sidebar: Dataset & Model Controls
    with st.sidebar:
        st.header("⚙️ Configuration")
        uploaded_file = st.file_uploader(
            "Upload custom housing CSV (optional)",
            type=["csv"],
            help="Defaults to kc_house_data.csv when present.",
        )

        default_csv = resolve_default_csv()
        try:
            if uploaded_file is not None:
                df = load_dataset_from_bytes(uploaded_file.getvalue())
                data_source_label = f"Uploaded: {uploaded_file.name}"
            elif default_csv is not None:
                df = load_dataset_from_path(str(default_csv))
                data_source_label = f"Local: {default_csv.name}"
            else:
                st.error(
                    "Could not find `kc_house_data.csv`. Place it next to `app.py` "
                    "or upload it above."
                )
                st.stop()
        except Exception as exc:
            st.error(f"Failed to load dataset: {exc}")
            st.stop()

        st.caption(f"📄 **{data_source_label}** · {len(df):,} sales · {df['zipcode'].nunique()} zipcodes")

        st.divider()
        st.subheader("🤖 Model Settings")
        model_name = st.selectbox(
            "Regression Algorithm",
            options=["HistGradientBoosting", "RandomForest", "Ridge Regression"],
            index=0,
            help="HistGradientBoosting offers the best accuracy/speed balance on King County data.",
        )
        use_log_target = st.checkbox(
            "Use log-price target transform",
            value=True,
            help="Trains on log(1 + price) to handle luxury-home skew and guarantee positive prices.",
        )

        data_sig = (len(df), float(df["price"].sum()))
        with st.spinner(f"Training {model_name} on {len(df):,} records..."):
            bundle = train_selected_model(data_sig, df, model_name, use_log_target)

        m = bundle["metrics"]
        c1, c2 = st.columns(2)
        c1.metric("Test R²", f"{m['r2']:.3f}")
        c2.metric("Test MAPE", f"{m['mape']:.1f}%")
        c3, c4 = st.columns(2)
        c3.metric("Test MAE", f"${m['mae']:,.0f}")
        c4.metric("Train Time", f"{bundle['train_seconds']:.2f}s")

        st.divider()
        st.subheader("🏡 Quick Presets")
        for preset_name in PROPERTY_PRESETS:
            st.button(
                preset_name,
                on_click=apply_preset,
                args=(preset_name, df.groupby("zipcode")[["lat", "long"]].median()),
                use_container_width=True,
            )

    zip_stats = (
        df.groupby("zipcode")
        .agg(
            median_price=("price", "median"),
            sales_count=("price", "count"),
            lat=("lat", "median"),
            long=("long", "median"),
        )
        .sort_index()
    )
    init_predictor_state(df, zip_stats)
    nn_index, nn_scaler = build_comp_index(data_sig, df)

    tab_predict, tab_explore, tab_model, tab_batch = st.tabs(
        [
            "🎯 Price Predictor",
            "📊 Market Explorer",
            "🧠 Model Performance",
            "📁 Batch Prediction",
        ]
    )

    # -----------------------------------------------------------------------
    # TAB 1: PRICE PREDICTOR
    # -----------------------------------------------------------------------
    with tab_predict:
        col_loc, col_struct, col_qual = st.columns(3, gap="large")

        with col_loc:
            st.subheader("📍 Location & Lot")
            zip_options = list(zip_stats.index)
            selected_zip = st.selectbox(
                "Zipcode",
                options=zip_options,
                key="inp_zipcode",
                on_change=on_zipcode_change,
                args=(zip_stats,),
                format_func=lambda z: f"{z}  (med: ${zip_stats.loc[z, 'median_price']:,.0f})",
            )
            lat_val = st.number_input(
                "Latitude",
                min_value=float(df["lat"].min() - 0.05),
                max_value=float(df["lat"].max() + 0.05),
                step=0.002,
                format="%.4f",
                key="inp_lat",
            )
            long_val = st.number_input(
                "Longitude",
                min_value=float(df["long"].min() - 0.05),
                max_value=float(df["long"].max() + 0.05),
                step=0.002,
                format="%.4f",
                key="inp_long",
            )
            sqft_lot = st.number_input(
                "Lot Size (sqft)",
                min_value=400,
                max_value=int(df["sqft_lot"].max()),
                step=250,
                key="inp_sqft_lot",
            )
            waterfront = st.toggle("Waterfront Property", key="inp_waterfront")
            view_score = st.select_slider(
                "View Rating",
                options=[0, 1, 2, 3, 4],
                format_func=lambda x: VIEW_DESCRIPTIONS[x],
                key="inp_view",
            )

        with col_struct:
            st.subheader("📐 Size & Layout")
            bedrooms = st.slider("Bedrooms", min_value=0, max_value=12, step=1, key="inp_bedrooms")
            bathrooms = st.slider("Bathrooms", min_value=0.5, max_value=8.0, step=0.25, key="inp_bathrooms")
            floors = st.slider("Floors", min_value=1.0, max_value=3.5, step=0.5, key="inp_floors")
            sqft_living = st.number_input(
                "Living Area (sqft)",
                min_value=300,
                max_value=int(df["sqft_living"].max()),
                step=50,
                key="inp_sqft_living",
            )
            max_basement = max(0, sqft_living - 200)
            if st.session_state["inp_sqft_basement"] > max_basement:
                st.session_state["inp_sqft_basement"] = max_basement
            sqft_basement = st.number_input(
                "Basement Area (sqft)",
                min_value=0,
                max_value=max_basement,
                step=50,
                key="inp_sqft_basement",
            )
            sqft_above = max(200, sqft_living - sqft_basement)
            st.caption(f"Above-ground living space: **{sqft_above:,} sqft**")

        with col_qual:
            st.subheader("🏗️ Quality & Neighbors")
            grade = st.select_slider(
                "Construction Grade (1–13)",
                options=list(range(1, 14)),
                format_func=lambda x: GRADE_DESCRIPTIONS[x],
                key="inp_grade",
            )
            condition = st.select_slider(
                "Condition (1–5)",
                options=[1, 2, 3, 4, 5],
                format_func=lambda x: CONDITION_DESCRIPTIONS[x],
                key="inp_condition",
            )
            yr_built = st.slider(
                "Year Built",
                min_value=int(df["yr_built"].min()),
                max_value=int(df["yr_built"].max()),
                step=1,
                key="inp_yr_built",
            )
            yr_renovated = st.number_input(
                "Year Renovated (0 = never)",
                min_value=0,
                max_value=max(2015, int(df["yr_renovated"].max())),
                step=1,
                key="inp_yr_renovated",
            )
            sqft_living15 = st.number_input(
                "Avg Neighbor Living Area (sqft)",
                min_value=300,
                max_value=int(df["sqft_living15"].max()),
                step=50,
                key="inp_sqft_living15",
            )
            sqft_lot15 = st.number_input(
                "Avg Neighbor Lot Size (sqft)",
                min_value=400,
                max_value=int(df["sqft_lot15"].max()),
                step=250,
                key="inp_sqft_lot15",
            )

        input_row = pd.DataFrame(
            [
                {
                    "bedrooms": bedrooms,
                    "bathrooms": bathrooms,
                    "sqft_living": sqft_living,
                    "sqft_lot": sqft_lot,
                    "floors": floors,
                    "waterfront": int(waterfront),
                    "view": view_score,
                    "condition": condition,
                    "grade": grade,
                    "sqft_above": sqft_above,
                    "sqft_basement": sqft_basement,
                    "yr_built": yr_built,
                    "yr_renovated": yr_renovated,
                    "zipcode": selected_zip,
                    "lat": lat_val,
                    "long": long_val,
                    "sqft_living15": sqft_living15,
                    "sqft_lot15": sqft_lot15,
                    "sale_year": 2015,
                    "sale_month": 5,
                }
            ]
        )

        pred_price = max(0.0, float(bundle["pipeline"].predict(engineer_features(input_row))[0]))
        band = bundle["median_rel_err"]
        low_est = pred_price * (1.0 - band)
        high_est = pred_price * (1.0 + band)
        price_per_sqft = pred_price / max(sqft_living, 1)
        zip_med = float(zip_stats.loc[selected_zip, "median_price"])
        vs_zip_pct = ((pred_price - zip_med) / zip_med) * 100.0
        county_med = float(df["price"].median())
        vs_county_pct = ((pred_price - county_med) / county_med) * 100.0

        st.markdown(
            f"""
            <div class="pred-banner">
                <div class="pred-label">Estimated Market Value ({model_name})</div>
                <div class="pred-value">${pred_price:,.0f}</div>
                <div class="pred-sub">
                    Typical range: <b>${low_est:,.0f} – ${high_est:,.0f}</b> (±{band * 100:.1f}% median error)
                    &nbsp;|&nbsp; <b>${price_per_sqft:,.0f} / sqft</b>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Zipcode Median", f"${zip_med:,.0f}", f"{vs_zip_pct:+.1f}% vs zip")
        k2.metric("County Median", f"${county_med:,.0f}", f"{vs_county_pct:+.1f}% vs county")
        k3.metric("Price / SqFt", f"${price_per_sqft:,.0f}")
        k4.metric("Zipcode Sales Sample", f"{int(zip_stats.loc[selected_zip, 'sales_count']):,}")

        st.divider()
        left_viz, right_viz = st.columns([1.15, 1.0], gap="large")

        with left_viz:
            st.subheader("🔍 Key Drivers for This Property")
            st.caption("Estimated dollar impact relative to the King County median home.")
            sens_df = compute_local_sensitivity(bundle["pipeline"], input_row, pred_price, df)
            sens_df["Direction"] = np.where(sens_df["Price Impact ($)"] >= 0, "Above Median", "Below Median")
            sens_chart = (
                alt.Chart(sens_df)
                .mark_bar(cornerRadiusEnd=4)
                .encode(
                    x=alt.X("Price Impact ($):Q", title="Impact on Estimated Price ($)"),
                    y=alt.Y("Factor:N", sort="-x", title=None),
                    color=alt.Color(
                        "Direction:N",
                        scale=alt.Scale(domain=["Above Median", "Below Median"], range=["#10b981", "#ef4444"]),
                        legend=None,
                    ),
                    tooltip=["Factor", alt.Tooltip("Price Impact ($):Q", format="$,.0f")],
                )
                .properties(height=310)
            )
            st.altair_chart(sens_chart, use_container_width=True)

        with right_viz:
            st.subheader("🗺️ Subject Property & Comps Map")
            comps_df = find_comparable_homes(df, nn_index, nn_scaler, input_row)
            map_points = pd.concat(
                [
                    pd.DataFrame({"lat": [lat_val], "lon": [long_val]}),
                    comps_df[["lat", "long"]].rename(columns={"long": "lon"}),
                ],
                ignore_index=True,
            )
            st.map(map_points, zoom=11)

        st.subheader("🏘️ Top 5 Comparable Historical Sales")
        comps_display = comps_df.copy()
        comps_display["price"] = comps_display["price"].map(lambda v: f"${v:,.0f}")
        comps_display["waterfront"] = comps_display["waterfront"].map(lambda v: "Yes" if v == 1 else "No")
        st.dataframe(comps_display, use_container_width=True, hide_index=True)

    # -----------------------------------------------------------------------
    # TAB 2: MARKET EXPLORER
    # -----------------------------------------------------------------------
    with tab_explore:
        st.subheader("📊 King County Housing Market Explorer")

        f1, f2, f3, f4 = st.columns(4)
        with f1:
            zip_filter = st.multiselect(
                "Filter Zipcodes (empty = all)",
                options=list(zip_stats.index),
                default=[],
            )
        with f2:
            min_p, max_p = int(df["price"].min()), int(df["price"].max())
            price_range = st.slider(
                "Price Range ($)",
                min_value=min_p,
                max_value=min(max_p, 4_000_000),
                value=(min_p, min(max_p, 2_500_000)),
                step=25_000,
            )
        with f3:
            bed_range = st.slider("Bedrooms", min_value=0, max_value=10, value=(1, 6))
        with f4:
            wf_only = st.checkbox("Waterfront only", value=False)

        filtered = df[
            (df["price"] >= price_range[0])
            & (df["price"] <= price_range[1])
            & (df["bedrooms"] >= bed_range[0])
            & (df["bedrooms"] <= bed_range[1])
        ]
        if zip_filter:
            filtered = filtered[filtered["zipcode"].isin(zip_filter)]
        if wf_only:
            filtered = filtered[filtered["waterfront"] == 1]

        if filtered.empty:
            st.warning("No properties match the selected filters. Broaden your filter range.")
        else:
            e1, e2, e3, e4 = st.columns(4)
            e1.metric("Matching Sales", f"{len(filtered):,}")
            e2.metric("Median Price", f"${filtered['price'].median():,.0f}")
            e3.metric("Median Living SqFt", f"{filtered['sqft_living'].median():,.0f}")
            e4.metric("Median $/SqFt", f"${(filtered['price'] / filtered['sqft_living']).median():,.0f}")

            sample_eda = filtered.sample(min(2500, len(filtered)), random_state=42)

            c_left, c_right = st.columns(2, gap="large")
            with c_left:
                st.markdown("**Price vs. Living Space (colored by Grade)**")
                scatter = (
                    alt.Chart(sample_eda)
                    .mark_circle(size=42, opacity=0.55)
                    .encode(
                        x=alt.X("sqft_living:Q", title="Living Area (sqft)"),
                        y=alt.Y("price:Q", title="Sale Price ($)"),
                        color=alt.Color("grade:Q", scale=alt.Scale(scheme="viridis"), title="Grade"),
                        tooltip=[
                            alt.Tooltip("price:Q", format="$,.0f"),
                            "sqft_living",
                            "bedrooms",
                            "bathrooms",
                            "grade",
                            "zipcode",
                        ],
                    )
                    .interactive()
                    .properties(height=340)
                )
                st.altair_chart(scatter, use_container_width=True)

            with c_right:
                st.markdown("**Sale Price Distribution**")
                hist = (
                    alt.Chart(filtered)
                    .mark_bar(color="#3b82f6", opacity=0.85)
                    .encode(
                        x=alt.X("price:Q", bin=alt.Bin(maxbins=40), title="Sale Price ($)"),
                        y=alt.Y("count():Q", title="Number of Homes"),
                        tooltip=[alt.Tooltip("count():Q", title="Homes")],
                    )
                    .properties(height=340)
                )
                st.altair_chart(hist, use_container_width=True)

            c_zip, c_geo = st.columns(2, gap="large")
            with c_zip:
                st.markdown("**Top 15 Most Expensive Zipcodes (Median Price)**")
                top_zips = (
                    filtered.groupby("zipcode", as_index=False)["price"]
                    .median()
                    .sort_values("price", ascending=False)
                    .head(15)
                )
                zip_bar = (
                    alt.Chart(top_zips)
                    .mark_bar(color="#10b981", cornerRadiusEnd=4)
                    .encode(
                        x=alt.X("price:Q", title="Median Price ($)"),
                        y=alt.Y("zipcode:N", sort="-x", title="Zipcode"),
                        tooltip=["zipcode", alt.Tooltip("price:Q", format="$,.0f")],
                    )
                    .properties(height=360)
                )
                st.altair_chart(zip_bar, use_container_width=True)

            with c_geo:
                st.markdown("**Geographic Price Hotspots**")
                geo_chart = (
                    alt.Chart(sample_eda)
                    .mark_circle(size=35, opacity=0.65)
                    .encode(
                        x=alt.X("long:Q", scale=alt.Scale(zero=False), title="Longitude"),
                        y=alt.Y("lat:Q", scale=alt.Scale(zero=False), title="Latitude"),
                        color=alt.Color("price:Q", scale=alt.Scale(scheme="turbo"), title="Price ($)"),
                        tooltip=[
                            "zipcode",
                            alt.Tooltip("price:Q", format="$,.0f"),
                            "sqft_living",
                            "grade",
                        ],
                    )
                    .interactive()
                    .properties(height=360)
                )
                st.altair_chart(geo_chart, use_container_width=True)

    # -----------------------------------------------------------------------
    # TAB 3: MODEL PERFORMANCE
    # -----------------------------------------------------------------------
    with tab_model:
        st.subheader("🧠 Model Diagnostics & Algorithm Benchmark")

        eval_df = bundle["eval_df"]
        sample_eval = eval_df.sample(min(2000, len(eval_df)), random_state=42)

        p1, p2 = st.columns(2, gap="large")
        with p1:
            st.markdown(f"**Actual vs. Predicted Prices ({model_name})**")
            max_axis = float(max(sample_eval["actual"].max(), sample_eval["predicted"].max()))
            pts = (
                alt.Chart(sample_eval)
                .mark_circle(size=35, opacity=0.45, color="#3b82f6")
                .encode(
                    x=alt.X("actual:Q", title="Actual Price ($)"),
                    y=alt.Y("predicted:Q", title="Predicted Price ($)"),
                    tooltip=[
                        alt.Tooltip("actual:Q", format="$,.0f"),
                        alt.Tooltip("predicted:Q", format="$,.0f"),
                        alt.Tooltip("residual:Q", format="$,.0f"),
                    ],
                )
            )
            diag_line = (
                alt.Chart(pd.DataFrame({"x": [0, max_axis], "y": [0, max_axis]}))
                .mark_line(color="#ef4444", strokeDash=[5, 5])
                .encode(x="x:Q", y="y:Q")
            )
            st.altair_chart((pts + diag_line).interactive().properties(height=350), use_container_width=True)

        with p2:
            st.markdown("**Top 12 Feature Importances (Permutation R² Drop)**")
            imp_chart = (
                alt.Chart(bundle["importance_df"])
                .mark_bar(color="#8b5cf6", cornerRadiusEnd=4)
                .encode(
                    x=alt.X("importance:Q", title="Mean R² Decrease When Shuffled"),
                    y=alt.Y("feature:N", sort="-x", title=None),
                    tooltip=["feature", alt.Tooltip("importance:Q", format=".4f")],
                )
                .properties(height=350)
            )
            st.altair_chart(imp_chart, use_container_width=True)

        st.divider()
        st.markdown("**Compare All Models on the Same 80/20 Test Split**")
        if st.button("Run Full 3-Model Benchmark", type="primary"):
            with st.spinner("Training HistGradientBoosting, RandomForest, and Ridge Regression..."):
                bench_df = benchmark_all_models(data_sig, df, use_log_target)
            st.session_state["bench_df"] = bench_df

        if "bench_df" in st.session_state:
            st.dataframe(
                st.session_state["bench_df"].style.format(
                    {
                        "R2 Score": "{:.4f}",
                        "RMSE ($)": "${:,.0f}",
                        "MAE ($)": "${:,.0f}",
                        "MAPE (%)": "{:.2f}%",
                        "Train Time (s)": "{:.2f}s",
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )

    # -----------------------------------------------------------------------
    # TAB 4: BATCH PREDICTION
    # -----------------------------------------------------------------------
    with tab_batch:
        st.subheader("📁 Batch Property Valuation")
        st.write(
            "Upload a CSV containing property attributes (`bedrooms`, `bathrooms`, `sqft_living`, "
            "`sqft_lot`, `floors`, `waterfront`, `view`, `condition`, `grade`, `sqft_above`, "
            "`sqft_basement`, `yr_built`, `yr_renovated`, `zipcode`, `lat`, `long`, "
            "`sqft_living15`, `sqft_lot15`) to generate price predictions in bulk."
        )

        template_df = df[REQUIRED_FEATURE_COLUMNS].head(10)
        st.download_button(
            label="⬇️ Download Sample Input CSV (10 rows)",
            data=template_df.to_csv(index=False).encode("utf-8"),
            file_name="sample_properties.csv",
            mime="text/csv",
        )

        batch_file = st.file_uploader("Upload properties CSV for batch prediction", type=["csv"], key="batch_csv")
        if batch_file is not None:
            try:
                raw_batch = pd.read_csv(batch_file)
                clean_batch = clean_housing_dataframe(raw_batch, require_price=False)
                preds = np.maximum(0.0, bundle["pipeline"].predict(engineer_features(clean_batch)))
                result_df = raw_batch.iloc[clean_batch["_orig_pos"].to_numpy()].copy()
                result_df["predicted_price"] = np.round(preds, 2)
                result_df["predicted_price_per_sqft"] = np.round(
                    preds / np.maximum(clean_batch["sqft_living"].to_numpy(), 1.0), 2
                )

                st.success(f"Generated predictions for {len(result_df):,} properties using {model_name}.")
                st.dataframe(result_df.head(50), use_container_width=True)
                st.download_button(
                    label="⬇️ Download Predictions CSV",
                    data=result_df.to_csv(index=False).encode("utf-8"),
                    file_name="house_price_predictions.csv",
                    mime="text/csv",
                    type="primary",
                )
            except Exception as exc:
                st.error(f"Could not score batch file: {exc}")


if __name__ == "__main__":
    main()
