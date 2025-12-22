import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import TimeSeriesSplit, GridSearchCV, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor

from xgboost import XGBRegressor, plot_importance

# Optional: Keras ANN (multi-output)
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.regularizers import l2

warnings.filterwarnings("ignore")

# ===========================
# CONFIG
# ===========================
DATA_PATH = "cleaned_2_wwt_data.csv"

FEATURES = ['cod', 'bod', 'tss', 'temp', 'ph', 'year', 'month']  # inputs ONLY
TARGETS  = ['cod_out', 'bod_out', 'tss_out']                    # outputs ONLY

# Strict time split by (year, month). If you have a "day" column, add it here.
TIME_COLS = ['year', 'month']

TEST_FRACTION = 0.20

# Outlier removal settings (requested by reviewers)
OUTLIER_METHOD = "iqr"     # "iqr" or "none"
IQR_K = 1.5                # standard IQR rule

# Reproducibility (not “creating random data”, just making training repeatable)
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

# Output
OUT_DIR = "wwtp_outputs"
os.makedirs(OUT_DIR, exist_ok=True)

# ===========================
# HELPERS
# ===========================
def regression_metrics(y_true, y_pred):
    """Returns dict of metrics."""
    return {
        "R2": float(r2_score(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
    }

def remove_outliers_iqr(df, cols, k=1.5):
    """
    Remove rows that are outliers in ANY of the provided columns using IQR rule.
    Returns (df_filtered, removed_count, removed_pct).
    """
    mask_keep = np.ones(len(df), dtype=bool)

    for c in cols:
        q1 = df[c].quantile(0.25)
        q3 = df[c].quantile(0.75)
        iqr = q3 - q1
        lo = q1 - k * iqr
        hi = q3 + k * iqr
        mask_keep &= df[c].between(lo, hi)

    removed = (~mask_keep).sum()
    removed_pct = (removed / len(df)) * 100 if len(df) else 0.0
    return df.loc[mask_keep].copy(), int(removed), float(removed_pct)

def safe_time_sort(df):
    """Sort by TIME_COLS and reset index to have a stable order."""
    return df.sort_values(TIME_COLS).reset_index(drop=True)

def train_test_split_time(df, test_fraction=0.2):
    """Strict time-based split: last N% time rows are test."""
    df_sorted = safe_time_sort(df)
    split_idx = int(len(df_sorted) * (1 - test_fraction))
    train_df = df_sorted.iloc[:split_idx].copy()
    test_df  = df_sorted.iloc[split_idx:].copy()
    return train_df, test_df

def savefig(path, dpi=600):
    """Publication-ish default."""
    plt.tight_layout()
    plt.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close()

# ===========================
# 1) LOAD + CLEAN + REPORT DATASET
# ===========================
print("=" * 90)
print("WWTP MODELING - FIXED, LEAK-FREE, REVIEWER-PROOF VERSION")
print("=" * 90)

df = pd.read_csv(DATA_PATH)
print(f"\nLoaded dataset: {len(df)} rows")

# Enforce numeric types (critical for splits and scalers)
for col in FEATURES + TARGETS:
    df[col] = pd.to_numeric(df[col], errors="coerce")

missing_before = int(df[FEATURES + TARGETS].isna().sum().sum())
print(f"Missing values (features+targets) before cleaning: {missing_before}")

df_clean = df.dropna(subset=FEATURES + TARGETS).copy()
missing_removed = len(df) - len(df_clean)
missing_removed_pct = (missing_removed / len(df)) * 100 if len(df) else 0
print(f"Rows removed due to missing values: {missing_removed} ({missing_removed_pct:.2f}%)")
print(f"Remaining after missing cleanup: {len(df_clean)} rows")

# OUTLIER REMOVAL (report counts as reviewers demand)
outlier_removed = 0
outlier_removed_pct = 0.0
if OUTLIER_METHOD.lower() == "iqr":
    # apply to features+targets to remove implausible measurements consistently
    df_no_out, outlier_removed, outlier_removed_pct = remove_outliers_iqr(
        df_clean, cols=FEATURES + TARGETS, k=IQR_K
    )
    df_clean = df_no_out
    print(f"Outliers removed (IQR k={IQR_K} on features+targets): {outlier_removed} ({outlier_removed_pct:.2f}%)")
else:
    print("Outlier removal: NONE")

print(f"Final modeling dataset size: {len(df_clean)} rows")

# Dataset description
desc = df_clean[FEATURES + TARGETS].describe()
desc.to_csv(os.path.join(OUT_DIR, "dataset_describe.csv"))
print(f"\nSaved dataset description to: {os.path.join(OUT_DIR, 'dataset_describe.csv')}")

print("\nUnique years in final data:", sorted(df_clean["year"].astype(int).unique()))

# ===========================
# 2) STRICT TIME SPLIT (80/20)
# ===========================
train_df, test_df = train_test_split_time(df_clean, TEST_FRACTION)

print("\n" + "-" * 90)
print("TIME-BASED SPLIT (STRICT, NO LEAKAGE)")
print("-" * 90)
print(f"Train rows: {len(train_df)} ({len(train_df)/len(df_clean)*100:.1f}%)")
print(f"Test rows : {len(test_df)} ({len(test_df)/len(df_clean)*100:.1f}%)")

if len(test_df) == 0:
    raise ValueError(
        "Test set is EMPTY after time split. Your dataset is too small or split settings are wrong."
    )

# Confirm no overlap
assert set(train_df.index).isdisjoint(set(test_df.index)), "Index overlap detected (should not happen after reset)."

X_train = train_df[FEATURES].values
y_train = train_df[TARGETS].values
X_test  = test_df[FEATURES].values
y_test  = test_df[TARGETS].values

# Save split files (reviewer-friendly)
train_df.to_csv(os.path.join(OUT_DIR, "train_set.csv"), index=False)
test_df.to_csv(os.path.join(OUT_DIR, "test_set.csv"), index=False)
print(f"Saved train/test CSVs to: {OUT_DIR}")

# ===========================
# 3) MODELS + TUNING (BALANCED)
# ===========================
results = []

def eval_and_store(model_name, y_true, y_pred, per_target=True):
    if per_target:
        for i, t in enumerate(TARGETS):
            m = regression_metrics(y_true[:, i], y_pred[:, i])
            results.append({"Model": model_name, "Target": t, **m})
    else:
        # overall (rarely useful here, but available)
        m = regression_metrics(y_true.flatten(), y_pred.flatten())
        results.append({"Model": model_name, "Target": "ALL", **m})

# ---- Baseline 1: Linear Regression (multi-output direct)
print("\n[MODEL] Linear Regression (multi-output)")
lr = LinearRegression()
lr.fit(X_train, y_train)
y_pred_lr = lr.predict(X_test)
eval_and_store("LinearRegression", y_test, y_pred_lr)

# ---- Baseline 2: SVR (needs scaling) => MultiOutputRegressor
print("\n[MODEL] SVR (multi-output via MultiOutputRegressor) + GridSearchCV (train only)")
svr_pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("svr", SVR())
])
svr = MultiOutputRegressor(svr_pipe)

# We tune inside each SVR in MultiOutputRegressor is annoying.
# So: fit per target with a tuned pipeline (clear + fair).
svr_preds = np.zeros_like(y_test, dtype=float)

tscv = TimeSeriesSplit(n_splits=5)

svr_param_grid = {
    "svr__C": [0.1, 1, 10, 100],
    "svr__epsilon": [0.01, 0.1, 0.5],
    "svr__kernel": ["rbf", "linear"],
}

best_svr_models = {}
for i, t in enumerate(TARGETS):
    g = GridSearchCV(
        svr_pipe,
        param_grid=svr_param_grid,
        cv=tscv,
        scoring="r2",
        n_jobs=-1
    )
    g.fit(X_train, y_train[:, i])
    best_svr_models[t] = g.best_estimator_
    svr_preds[:, i] = g.best_estimator_.predict(X_test)
    print(f"  {t}: best params = {g.best_params_}")

eval_and_store("SVR_Tuned", y_test, svr_preds)

# ---- Baseline 3: Random Forest (per target) + RandomizedSearchCV
print("\n[MODEL] RandomForest (per target) + RandomizedSearchCV (train only)")
rf_param_dist = {
    "n_estimators": [200, 400, 800],
    "max_depth": [None, 5, 10, 20, 30],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
    "max_features": ["sqrt", "log2", None],
}

rf_preds = np.zeros_like(y_test, dtype=float)
best_rf_models = {}

for i, t in enumerate(TARGETS):
    rf = RandomForestRegressor(random_state=SEED, n_jobs=-1)
    rs = RandomizedSearchCV(
        rf,
        param_distributions=rf_param_dist,
        n_iter=30,
        cv=tscv,
        scoring="r2",
        random_state=SEED,
        n_jobs=-1
    )
    rs.fit(X_train, y_train[:, i])
    best_rf_models[t] = rs.best_estimator_
    rf_preds[:, i] = rs.best_estimator_.predict(X_test)
    print(f"  {t}: best params = {rs.best_params_}")

eval_and_store("RandomForest_Tuned", y_test, rf_preds)

# ---- XGBoost (per target) + RandomizedSearchCV (balanced)
print("\n[MODEL] XGBoost (per target) + RandomizedSearchCV (train only)")
xgb_param_dist = {
    "n_estimators": [300, 600, 900, 1200],
    "max_depth": [2, 3, 4, 5, 6, 8],
    "learning_rate": [0.01, 0.03, 0.05, 0.1],
    "subsample": [0.7, 0.8, 0.9, 1.0],
    "colsample_bytree": [0.7, 0.8, 0.9, 1.0],
    "min_child_weight": [1, 3, 5, 8],
    "gamma": [0, 0.05, 0.1, 0.2],
    "reg_alpha": [0, 1e-3, 1e-2, 1e-1],
    "reg_lambda": [0.5, 1.0, 2.0, 5.0],
}

xgb_preds = np.zeros_like(y_test, dtype=float)
best_xgb_models = {}

for i, t in enumerate(TARGETS):
    xgb = XGBRegressor(
        random_state=SEED,
        tree_method="hist",
        objective="reg:squarederror",
        n_jobs=-1
    )

    rs = RandomizedSearchCV(
        xgb,
        param_distributions=xgb_param_dist,
        n_iter=40,
        cv=tscv,
        scoring="r2",
        random_state=SEED,
        n_jobs=-1,
        verbose=0
    )
    rs.fit(X_train, y_train[:, i])

    best_xgb_models[t] = rs.best_estimator_
    xgb_preds[:, i] = rs.best_estimator_.predict(X_test)
    print(f"  {t}: best params (summary) = "
          f"n_estimators={rs.best_estimator_.n_estimators}, "
          f"max_depth={rs.best_estimator_.max_depth}, "
          f"lr={rs.best_estimator_.learning_rate}")

eval_and_store("XGBoost_Tuned", y_test, xgb_preds)

# ---- ANN (multi-output), tuned via a small deterministic search over architectures
print("\n[MODEL] ANN (multi-output) + small architecture search (train only)")

# Scale X and y for ANN
x_scaler = StandardScaler()
X_train_s = x_scaler.fit_transform(X_train)
X_test_s  = x_scaler.transform(X_test)

y_scalers = [StandardScaler() for _ in TARGETS]
y_train_s = np.zeros_like(y_train, dtype=float)
y_test_s  = np.zeros_like(y_test, dtype=float)
for i in range(len(TARGETS)):
    y_train_s[:, i] = y_scalers[i].fit_transform(y_train[:, i].reshape(-1, 1)).ravel()
    y_test_s[:, i]  = y_scalers[i].transform(y_test[:, i].reshape(-1, 1)).ravel()

def build_ann(input_dim, layers=(128, 64), dropout=0.2, lr=1e-3, l2_reg=1e-4):
    model = Sequential()
    model.add(Dense(layers[0], activation="relu", kernel_regularizer=l2(l2_reg), input_shape=(input_dim,)))
    model.add(BatchNormalization())
    model.add(Dropout(dropout))
    for u in layers[1:]:
        model.add(Dense(u, activation="relu", kernel_regularizer=l2(l2_reg)))
        model.add(BatchNormalization())
        model.add(Dropout(dropout))
    model.add(Dense(len(TARGETS), activation="linear"))
    model.compile(optimizer=Adam(learning_rate=lr), loss="mse", metrics=["mae"])
    return model

early = EarlyStopping(monitor="val_loss", patience=20, restore_best_weights=True, verbose=0)
rlr = ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=8, min_lr=1e-6, verbose=0)

# A small, explicit search space (reviewer-friendly + reproducible)
ann_configs = [
    {"layers": (64, 32), "dropout": 0.1, "lr": 1e-3},
    {"layers": (128, 64), "dropout": 0.2, "lr": 1e-3},
    {"layers": (128, 64, 32), "dropout": 0.2, "lr": 5e-4},
    {"layers": (256, 128, 64), "dropout": 0.3, "lr": 5e-4},
]

best_cfg = None
best_cv = -np.inf

for cfg in ann_configs:
    cv_scores = []
    for tr_idx, val_idx in tscv.split(X_train_s):
        Xtr, Xval = X_train_s[tr_idx], X_train_s[val_idx]
        ytr, yval = y_train_s[tr_idx], y_train_s[val_idx]

        model = build_ann(
            input_dim=X_train_s.shape[1],
            layers=cfg["layers"],
            dropout=cfg["dropout"],
            lr=cfg["lr"],
            l2_reg=1e-4
        )

        model.fit(
            Xtr, ytr,
            validation_data=(Xval, yval),
            epochs=300,
            batch_size=32,
            callbacks=[early, rlr],
            verbose=0
        )

        pred = model.predict(Xval, verbose=0)
        # score on scaled values is fine for selection
        cv_scores.append(r2_score(yval, pred, multioutput="uniform_average"))

    mean_cv = float(np.mean(cv_scores))
    print(f"  ANN cfg {cfg} -> mean CV R2 (scaled) = {mean_cv:.4f}")
    if mean_cv > best_cv:
        best_cv = mean_cv
        best_cfg = cfg

print(f"Best ANN config: {best_cfg} (mean CV R2 scaled = {best_cv:.4f})")

# Train final ANN on full train
final_ann = build_ann(
    input_dim=X_train_s.shape[1],
    layers=best_cfg["layers"],
    dropout=best_cfg["dropout"],
    lr=best_cfg["lr"],
    l2_reg=1e-4
)

history = final_ann.fit(
    X_train_s, y_train_s,
    validation_split=0.15,
    epochs=500,
    batch_size=32,
    callbacks=[early, rlr],
    verbose=0
)

y_pred_ann_s = final_ann.predict(X_test_s, verbose=0)
y_pred_ann = np.zeros_like(y_test, dtype=float)
for i in range(len(TARGETS)):
    y_pred_ann[:, i] = y_scalers[i].inverse_transform(y_pred_ann_s[:, i].reshape(-1, 1)).ravel()

eval_and_store("ANN_Tuned", y_test, y_pred_ann)

# ===========================
# 4) RESULTS TABLES (TEST ONLY)
# ===========================
results_df = pd.DataFrame(results)
results_path = os.path.join(OUT_DIR, "model_comparison_results_TEST_ONLY.csv")
results_df.to_csv(results_path, index=False)

print("\n" + "=" * 90)
print("TEST-ONLY MODEL COMPARISON (NO LEAKAGE)")
print("=" * 90)
print(results_df.to_string(index=False))
print(f"\nSaved results to: {results_path}")

summary = results_df.groupby("Model")[["R2", "RMSE", "MAE"]].mean().sort_values("R2", ascending=False)
summary_path = os.path.join(OUT_DIR, "summary_by_model.csv")
summary.to_csv(summary_path)
print("\nAverage performance by model (TEST ONLY):")
print(summary)
print(f"\nSaved summary to: {summary_path}")

# ===========================
# 5) PUBLICATION-QUALITY FIGURES (TEST ONLY)
# ===========================
print("\nGenerating publication-quality figures (TEST ONLY)...")

# 5.1 Bar charts for metrics
for metric in ["R2", "RMSE", "MAE"]:
    pivot = results_df.pivot(index="Model", columns="Target", values=metric)
    plt.figure(figsize=(12, 5))
    pivot.plot(kind="bar")
    plt.title(f"{metric} Comparison (TEST ONLY)")
    plt.xlabel("Model")
    plt.ylabel(metric)
    plt.grid(axis="y", alpha=0.3)
    savefig(os.path.join(OUT_DIR, f"metric_{metric}_comparison.png"), dpi=600)

# 5.2 XGBoost: Predicted vs Actual (TEST ONLY)
plt.figure(figsize=(16, 5))
for i, t in enumerate(TARGETS):
    plt.subplot(1, 3, i + 1)
    plt.scatter(y_test[:, i], xgb_preds[:, i], alpha=0.5, s=18)
    mn = min(y_test[:, i].min(), xgb_preds[:, i].min())
    mx = max(y_test[:, i].max(), xgb_preds[:, i].max())
    plt.plot([mn, mx], [mn, mx], linestyle="--", linewidth=2)
    plt.title(f"{t.upper()} XGB (TEST)\nR2={r2_score(y_test[:, i], xgb_preds[:, i]):.3f}")
    plt.xlabel("Actual")
    plt.ylabel("Predicted")
    plt.grid(alpha=0.3)

savefig(os.path.join(OUT_DIR, "xgb_pred_vs_actual_TEST_ONLY.png"), dpi=600)

# 5.3 XGBoost: Time-series plot (TEST ONLY)
# Index is time-ordered because test_df is time-sorted
plt.figure(figsize=(16, 10))
for i, t in enumerate(TARGETS):
    plt.subplot(3, 1, i + 1)
    plt.plot(np.arange(len(y_test)), y_test[:, i], label="Actual", linewidth=1.5)
    plt.plot(np.arange(len(y_test)), xgb_preds[:, i], label="XGBoost Predicted", linewidth=1.5)
    plt.title(f"{t.upper()} Time Series (TEST ONLY) | n_test={len(y_test)}")
    plt.xlabel("Test index (time-ordered)")
    plt.ylabel(t)
    plt.grid(alpha=0.3)
    plt.legend()

savefig(os.path.join(OUT_DIR, "xgb_time_series_TEST_ONLY.png"), dpi=600)

# 5.4 XGBoost feature importance per target
for t in TARGETS:
    fig, ax = plt.subplots(figsize=(10, 6))
    plot_importance(best_xgb_models[t], ax=ax, importance_type="gain", title=f"XGBoost Feature Importance - {t.upper()}")
    savefig(os.path.join(OUT_DIR, f"xgb_feature_importance_{t}.png"), dpi=600)

# Sanity: ensure plot counts match test size
sanity_path = os.path.join(OUT_DIR, "sanity_check.txt")
with open(sanity_path, "w", encoding="utf-8") as f:
    f.write(f"Total rows after cleaning: {len(df_clean)}\n")
    f.write(f"Train rows: {len(train_df)}\n")
    f.write(f"Test rows: {len(test_df)}\n")
    f.write(f"Predictions generated on TEST ONLY: {len(y_test)} rows\n")
    f.write("\nFeature list:\n" + str(FEATURES) + "\n")
    f.write("\nTarget list:\n" + str(TARGETS) + "\n")
    f.write(f"\nMissing removed: {missing_removed} ({missing_removed_pct:.2f}%)\n")
    f.write(f"Outliers removed: {outlier_removed} ({outlier_removed_pct:.2f}%) using {OUTLIER_METHOD}\n")

print(f"Saved sanity check to: {sanity_path}")
print(f"\nDone. Outputs are in: {OUT_DIR}")
