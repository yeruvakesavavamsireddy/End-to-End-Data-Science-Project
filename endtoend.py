

# ─── Standard library ─────────────────────────────────────────────────────────
import os, json, warnings, joblib, logging
from pathlib import Path
warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ─── Data & ML ────────────────────────────────────────────────────────────────
import numpy  as np
import pandas as pd

from sklearn.pipeline         import Pipeline
from sklearn.compose          import ColumnTransformer
from sklearn.preprocessing    import StandardScaler, OneHotEncoder
from sklearn.impute           import SimpleImputer
from sklearn.ensemble         import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection  import train_test_split, cross_val_score
from sklearn.metrics          import mean_absolute_error, mean_squared_error, r2_score

# ─── Visualisation ────────────────────────────────────────────────────────────
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ─── API ──────────────────────────────────────────────────────────────────────
from fastapi          import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic         import BaseModel, Field
import uvicorn

MODEL_PATH = Path("house_price_model.pkl")

# ══════════════════════════════════════════════════════════════════════════════
# 1.  DATA COLLECTION — Synthetic house dataset
# ══════════════════════════════════════════════════════════════════════════════

def collect_data(n: int = 1500) -> pd.DataFrame:
    """Generate a realistic house price dataset."""
    np.random.seed(42)
    neighbourhoods = ["Downtown", "Suburbs", "Midtown", "Lakeside", "Uptown"]
    house_types    = ["Apartment", "Villa", "Townhouse", "Studio", "Penthouse"]

    data = {
        "size_sqft"     : np.random.randint(400, 4000, n),
        "bedrooms"      : np.random.randint(1, 6, n),
        "bathrooms"     : np.random.randint(1, 4, n),
        "age_years"     : np.random.randint(0, 50, n),
        "floors"        : np.random.randint(1, 5, n),
        "garage"        : np.random.randint(0, 3, n),
        "pool"          : np.random.randint(0, 2, n),
        "neighbourhood" : np.random.choice(neighbourhoods, n),
        "house_type"    : np.random.choice(house_types, n),
        "distance_cbd"  : np.round(np.random.uniform(1, 50, n), 1),
    }
    df = pd.DataFrame(data)

    # Introduce realistic missing values
    for col in ["bathrooms", "garage"]:
        mask = np.random.random(n) < 0.04
        df.loc[mask, col] = np.nan

    # Price formula (realistic)
    nbhd_premium = {"Downtown": 1.4, "Suburbs": 0.9,
                    "Midtown": 1.1, "Lakeside": 1.2, "Uptown": 1.0}
    type_premium = {"Apartment": 1.0, "Villa": 1.5,
                    "Townhouse": 1.1, "Studio": 0.7, "Penthouse": 1.8}

    price = (
        df["size_sqft"] * 150
        + df["bedrooms"] * 8_000
        + df["bathrooms"].fillna(1) * 5_000
        - df["age_years"] * 500
        + df["pool"] * 20_000
        + df["garage"].fillna(0) * 10_000
        - df["distance_cbd"] * 1_500
        + np.random.normal(0, 15_000, n)
    )
    price *= df["neighbourhood"].map(nbhd_premium).values
    price *= df["house_type"].map(type_premium).values
    df["price"] = np.clip(price, 50_000, 2_000_000).round(-3)

    return df


# ══════════════════════════════════════════════════════════════════════════════
# 2.  PRE-PROCESSING + MODEL TRAINING
# ══════════════════════════════════════════════════════════════════════════════

NUM_FEATURES = ["size_sqft","bedrooms","bathrooms","age_years",
                "floors","garage","pool","distance_cbd"]
CAT_FEATURES = ["neighbourhood","house_type"]

def build_preprocessing_pipeline() -> ColumnTransformer:
    return ColumnTransformer([
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler",  StandardScaler())
        ]), NUM_FEATURES),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe",     OneHotEncoder(handle_unknown="ignore", sparse_output=False))
        ]), CAT_FEATURES),
    ])


def train_and_evaluate(df: pd.DataFrame) -> Pipeline:
    """Train model, evaluate metrics, and return the fitted pipeline."""
    X = df[NUM_FEATURES + CAT_FEATURES]
    y = df["price"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42)

    pipeline = Pipeline([
        ("preprocessing", build_preprocessing_pipeline()),
        ("model", RandomForestRegressor(
            n_estimators=200, max_depth=12,
            min_samples_split=5, random_state=42, n_jobs=-1))
    ])

    # 5-fold cross-validation
    cv_scores = cross_val_score(pipeline, X_train, y_train,
                                cv=5, scoring="r2", n_jobs=-1)
    logger.info(f"CV R² scores: {cv_scores.round(4)} | Mean: {cv_scores.mean():.4f}")

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    mae  = mean_absolute_error(y_test, y_pred)
    rmse = mean_squared_error(y_test, y_pred, squared=False)
    r2   = r2_score(y_test, y_pred)

    logger.info(f"Test MAE:  ${mae:,.0f}")
    logger.info(f"Test RMSE: ${rmse:,.0f}")
    logger.info(f"Test R²:   {r2:.4f}")
    print(f"\n  ✔  Test MAE : ${mae:,.0f}")
    print(f"  ✔  Test RMSE: ${rmse:,.0f}")
    print(f"  ✔  Test R²  : {r2:.4f}")

    # ── Feature Importance Plot ────────────────────────────────────────────
    rf         = pipeline.named_steps["model"]
    ohe_names  = pipeline.named_steps["preprocessing"] \
                         .named_transformers_["cat"] \
                         .named_steps["ohe"].get_feature_names_out(CAT_FEATURES).tolist()
    feat_names = NUM_FEATURES + ohe_names
    importances = rf.feature_importances_

    top_n = 15
    idx = np.argsort(importances)[::-1][:top_n]

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle("TASK 3 — House Price Prediction Model", fontsize=14, fontweight="bold")

    axes[0].barh([feat_names[i] for i in idx][::-1],
                 importances[idx][::-1], color="#2196F3")
    axes[0].set_title(f"Top {top_n} Feature Importances")
    axes[0].set_xlabel("Importance Score")
    axes[0].grid(axis="x", alpha=0.3)

    axes[1].scatter(y_test / 1000, y_pred / 1000, alpha=0.4, color="#4CAF50", s=20)
    lims = [min(y_test.min(), y_pred.min()) / 1000,
            max(y_test.max(), y_pred.max()) / 1000]
    axes[1].plot(lims, lims, "r--", lw=2, label="Perfect Prediction")
    axes[1].set_title(f"Actual vs Predicted Price (R²={r2:.3f})")
    axes[1].set_xlabel("Actual Price ($k)"); axes[1].set_ylabel("Predicted Price ($k)")
    axes[1].legend(); axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("/mnt/user-data/outputs/task3_model_evaluation.png",
                dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✔  Model evaluation plot saved → task3_model_evaluation.png")

    return pipeline


# ══════════════════════════════════════════════════════════════════════════════
# 3.  FASTAPI APPLICATION
# ══════════════════════════════════════════════════════════════════════════════

app = FastAPI(
    title="🏠 House Price Prediction API",
    description=(
        "CODTECH Internship — Task 3\n\n"
        "End-to-end Data Science project: "
        "predict house prices using a trained Random Forest model."
    ),
    version="1.0.0"
)


class HouseFeatures(BaseModel):
    size_sqft     : float  = Field(..., gt=0,   description="Total area in square feet",  example=1500)
    bedrooms      : int    = Field(..., ge=1,   description="Number of bedrooms",           example=3)
    bathrooms     : float  = Field(1.0, ge=0,   description="Number of bathrooms",          example=2.0)
    age_years     : int    = Field(0,   ge=0,   description="Age of the property in years", example=10)
    floors        : int    = Field(1,   ge=1,   description="Number of floors",             example=2)
    garage        : int    = Field(0,   ge=0,   description="Number of garage spaces",      example=1)
    pool          : int    = Field(0,   ge=0, le=1, description="Pool: 1=Yes, 0=No",       example=0)
    neighbourhood : str    = Field(..., description="Neighbourhood name",
                                   example="Downtown")
    house_type    : str    = Field(..., description="Type of property",
                                   example="Villa")
    distance_cbd  : float  = Field(..., gt=0,   description="Distance to CBD in km",        example=5.0)


class PredictionResponse(BaseModel):
    predicted_price_usd  : float
    predicted_price_formatted : str
    confidence_range_low  : float
    confidence_range_high : float
    model_version         : str = "1.0.0"


@app.on_event("startup")
def load_model():
    """Load the pre-trained model on startup."""
    global MODEL
    if MODEL_PATH.exists():
        MODEL = joblib.load(MODEL_PATH)
        logger.info("Model loaded from disk.")
    else:
        logger.warning("No saved model found — training fresh model …")
        df    = collect_data()
        MODEL = train_and_evaluate(df)
        joblib.dump(MODEL, MODEL_PATH)
        logger.info("Model trained and saved.")


@app.get("/", response_class=HTMLResponse, summary="Health Check")
def root():
    return """
    <html><body style="font-family:Arial;max-width:700px;margin:50px auto;padding:20px">
    <h1>🏠 House Price Prediction API</h1>
    <p><b>Status:</b> <span style="color:green">✅ Online</span></p>
    <p><b>Task:</b> CODTECH Internship — Task 3 (End-to-End Data Science)</p>
    <p>Visit <a href="/docs">/docs</a> for the interactive Swagger UI.</p>
    <hr>
    <h3>Quick Example (POST /predict)</h3>
    <pre style="background:#f0f0f0;padding:15px;border-radius:8px">{
  "size_sqft": 1800,
  "bedrooms": 3,
  "bathrooms": 2,
  "age_years": 5,
  "floors": 2,
  "garage": 1,
  "pool": 0,
  "neighbourhood": "Suburbs",
  "house_type": "Townhouse",
  "distance_cbd": 12.5
}</pre>
    </body></html>
    """


@app.post("/predict", response_model=PredictionResponse, summary="Predict House Price")
def predict(features: HouseFeatures):
    """
    Predict the market price of a house given its features.
    Returns the predicted price with a ±10 % confidence range.
    """
    try:
        input_df = pd.DataFrame([features.model_dump()])
        price    = float(MODEL.predict(input_df)[0])
        return PredictionResponse(
            predicted_price_usd       = round(price, 2),
            predicted_price_formatted = f"${price:,.0f}",
            confidence_range_low      = round(price * 0.90, 2),
            confidence_range_high     = round(price * 1.10, 2),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/model/info", summary="Model Information")
def model_info():
    """Return metadata about the trained model."""
    return {
        "model_type"      : "RandomForestRegressor",
        "features"        : NUM_FEATURES + CAT_FEATURES,
        "target"          : "house_price_usd",
        "training_samples": 1200,
        "framework"       : "scikit-learn",
        "task"            : "Regression",
    }


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print("\n" + "█"*70)
    print("  CODTECH INTERNSHIP — TASK 3: END-TO-END DATA SCIENCE PROJECT")
    print("█"*70)

    print("\n[1/3] Collecting data …")
    df = collect_data(n=1500)
    print(f"  ✔  Dataset: {len(df)} records | Price range: ${df.price.min():,.0f} – ${df.price.max():,.0f}")

    print("\n[2/3] Training & evaluating model …")
    pipeline = train_and_evaluate(df)
    joblib.dump(pipeline, MODEL_PATH)
    print(f"  ✔  Model saved → {MODEL_PATH}")

    print("\n[3/3] Starting FastAPI server …")
    print("  ✔  API running at: http://127.0.0.1:8000")
    print("  ✔  Swagger docs : http://127.0.0.1:8000/docs\n")
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="warning")


if __name__ == "__main__":
    main()
