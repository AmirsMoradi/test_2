import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import random
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.model_selection import KFold, GridSearchCV, RandomizedSearchCV
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.regularizers import l2
from deap import base, creator, tools, algorithms
from xgboost import XGBRegressor
from xgboost import plot_importance
import warnings
warnings.filterwarnings('ignore')

print("="*80)
print("WASTEWATER TREATMENT PLANT MODELING - CORRECTED VERSION")
print("="*80)

# ============================================================================
# 1. LOAD AND DESCRIBE DATA
# ============================================================================
print("\n[1] LOADING AND DESCRIBING DATASET")
print("-"*80)

df = pd.read_csv("cleaned_2_wwt_data.csv")

# Report original dataset size
print(f"Original dataset size: {len(df)} samples")

# Define features and targets clearly
# Assuming: cod, bod, tss, temp, ph are INLET parameters
# cod_out, bod_out, tss_out are OUTLET parameters (targets)
features = ['cod', 'bod', 'tss', 'temp', 'ph', 'year', 'month']
targets = ['cod_out', 'bod_out', 'tss_out']

print(f"\nInput Features (Inlet Parameters + Time): {features}")
print(f"Target Variables (Outlet Parameters): {targets}")

# Report missing data
missing_before = df[features + targets].isnull().sum().sum()
print(f"\nMissing values before cleaning: {missing_before}")

# Remove missing values
df_clean = df.dropna(subset=features + targets)
removed_samples = len(df) - len(df_clean)
removed_percentage = (removed_samples / len(df)) * 100

print(f"Samples removed due to missing data: {removed_samples} ({removed_percentage:.2f}%)")
print(f"Final dataset size: {len(df_clean)} samples")

# Dataset statistics
print("\n" + "="*80)
print("DATASET STATISTICS")
print("="*80)
print(df_clean[features + targets].describe())

# ============================================================================
# 2. PROPER TRAIN/TEST SPLIT (80/20)
# ============================================================================
print("\n[2] CREATING TRAIN/TEST SPLIT (80/20)")
print("-"*80)

# Split: years < 2023 for training, >= 2023 for testing
train_df = df_clean[df_clean['year'] < 2023].copy()
test_df = df_clean[df_clean['year'] >= 2023].copy()

X_train = train_df[features].values
y_train = train_df[targets].values
X_test = test_df[features].values
y_test = test_df[targets].values

print(f"Training set: {len(X_train)} samples ({len(X_train)/len(df_clean)*100:.1f}%)")
print(f"Test set: {len(X_test)} samples ({len(X_test)/len(df_clean)*100:.1f}%)")
print(f"Training years: {train_df['year'].min()} - {train_df['year'].max()}")
print(f"Test years: {test_df['year'].min()} - {test_df['year'].max()}")

# Verify no data leakage
assert len(set(train_df.index) & set(test_df.index)) == 0, "Data leakage detected!"
print("\n✓ No data leakage detected between train and test sets")

# ============================================================================
# 3. FEATURE SCALING
# ============================================================================
print("\n[3] STANDARDIZING FEATURES")
print("-"*80)

scaler_X = StandardScaler()
X_train_scaled = scaler_X.fit_transform(X_train)
X_test_scaled = scaler_X.transform(X_test)  # Use fitted scaler from training

scalers_y = {}
y_train_scaled = np.zeros_like(y_train)
y_test_scaled = np.zeros_like(y_test)

for i, col in enumerate(targets):
    scalers_y[col] = StandardScaler()
    y_train_scaled[:, i] = scalers_y[col].fit_transform(y_train[:, i].reshape(-1, 1)).reshape(-1)
    y_test_scaled[:, i] = scalers_y[col].transform(y_test[:, i].reshape(-1, 1)).reshape(-1)

print("✓ Features and targets standardized")

# ============================================================================
# 4. BASELINE MODELS
# ============================================================================
print("\n[4] TRAINING BASELINE MODELS")
print("="*80)

baseline_results = {}

# 4.1 Linear Regression
print("\n[4.1] Linear Regression")
print("-"*80)
lr_models = {}
for i, target in enumerate(targets):
    lr = LinearRegression()
    lr.fit(X_train, y_train[:, i])
    y_pred = lr.predict(X_test)
    lr_models[target] = lr
    
    r2 = r2_score(y_test[:, i], y_pred)
    rmse = np.sqrt(mean_squared_error(y_test[:, i], y_pred))
    mae = mean_absolute_error(y_test[:, i], y_pred)
    
    baseline_results[f'LR_{target}'] = {'R2': r2, 'RMSE': rmse, 'MAE': mae}
    print(f"{target} → R²: {r2:.4f}, RMSE: {rmse:.4f}, MAE: {mae:.4f}")

# 4.2 Support Vector Regression
print("\n[4.2] Support Vector Regression (with hyperparameter tuning)")
print("-"*80)
svr_models = {}
for i, target in enumerate(targets):
    print(f"Tuning SVR for {target}...")
    svr = SVR()
    param_grid = {
        'C': [0.1, 1, 10, 100],
        'epsilon': [0.01, 0.1, 0.5],
        'kernel': ['rbf', 'linear']
    }
    grid_search = GridSearchCV(svr, param_grid, cv=3, scoring='r2', n_jobs=-1, verbose=0)
    grid_search.fit(X_train_scaled, y_train_scaled[:, i])
    
    best_svr = grid_search.best_estimator_
    svr_models[target] = (best_svr, scalers_y[target])
    
    y_pred_scaled = best_svr.predict(X_test_scaled)
    y_pred = scalers_y[target].inverse_transform(y_pred_scaled.reshape(-1, 1)).reshape(-1)
    
    r2 = r2_score(y_test[:, i], y_pred)
    rmse = np.sqrt(mean_squared_error(y_test[:, i], y_pred))
    mae = mean_absolute_error(y_test[:, i], y_pred)
    
    baseline_results[f'SVR_{target}'] = {'R2': r2, 'RMSE': rmse, 'MAE': mae}
    print(f"{target} → R²: {r2:.4f}, RMSE: {rmse:.4f}, MAE: {mae:.4f}")
    print(f"  Best params: {grid_search.best_params_}")

# 4.3 Random Forest
print("\n[4.3] Random Forest (with hyperparameter tuning)")
print("-"*80)
rf_models = {}
for i, target in enumerate(targets):
    print(f"Tuning Random Forest for {target}...")
    rf = RandomForestRegressor(random_state=42)
    param_grid = {
        'n_estimators': [100, 200, 300],
        'max_depth': [10, 20, 30, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4]
    }
    random_search = RandomizedSearchCV(rf, param_grid, n_iter=20, cv=3, 
                                       scoring='r2', random_state=42, n_jobs=-1, verbose=0)
    random_search.fit(X_train, y_train[:, i])
    
    best_rf = random_search.best_estimator_
    rf_models[target] = best_rf
    
    y_pred = best_rf.predict(X_test)
    
    r2 = r2_score(y_test[:, i], y_pred)
    rmse = np.sqrt(mean_squared_error(y_test[:, i], y_pred))
    mae = mean_absolute_error(y_test[:, i], y_pred)
    
    baseline_results[f'RF_{target}'] = {'R2': r2, 'RMSE': rmse, 'MAE': mae}
    print(f"{target} → R²: {r2:.4f}, RMSE: {rmse:.4f}, MAE: {mae:.4f}")
    print(f"  Best params: n_estimators={best_rf.n_estimators}, max_depth={best_rf.max_depth}")

# ============================================================================
# 5. IMPROVED ANN (Multi-output)
# ============================================================================
print("\n[5] TRAINING IMPROVED ANN (Multi-output)")
print("="*80)

def create_improved_model(layers=[128, 128, 64, 64], dropout=0.3, learning_rate=0.001, l2_reg=0.001):
    """Create a deeper, more sophisticated ANN architecture"""
    model = Sequential()
    
    # Input layer
    model.add(Dense(layers[0], activation='relu', 
                    kernel_regularizer=l2(l2_reg),
                    input_shape=(X_train_scaled.shape[1],)))
    model.add(BatchNormalization())
    model.add(Dropout(dropout))
    
    # Hidden layers
    for units in layers[1:]:
        model.add(Dense(units, activation='relu', kernel_regularizer=l2(l2_reg)))
        model.add(BatchNormalization())
        model.add(Dropout(dropout))
    
    # Output layer (3 outputs for multi-output regression)
    model.add(Dense(3, activation='linear'))
    
    model.compile(optimizer=Adam(learning_rate=learning_rate), 
                  loss='mse', 
                  metrics=['mae'])
    return model

# Train improved ANN
print("\n[5.1] Training baseline ANN (without GA optimization)")
print("-"*80)

ann_model = create_improved_model(layers=[128, 128, 64, 64], dropout=0.3, 
                                  learning_rate=0.001, l2_reg=0.001)

early_stop = EarlyStopping(monitor='val_loss', patience=30, restore_best_weights=True, verbose=0)
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=10, verbose=0, min_lr=1e-6)

history = ann_model.fit(
    X_train_scaled, y_train_scaled,
    validation_split=0.15,
    epochs=500,
    batch_size=32,
    callbacks=[early_stop, reduce_lr],
    verbose=0
)

print(f"Training completed in {len(history.history['loss'])} epochs")

# Evaluate on TEST set
y_pred_scaled_ann = ann_model.predict(X_test_scaled, verbose=0)
y_pred_ann = np.column_stack([
    scalers_y[target].inverse_transform(y_pred_scaled_ann[:, i].reshape(-1, 1)).reshape(-1)
    for i, target in enumerate(targets)
])

print("\nANN Performance on TEST set:")
for i, target in enumerate(targets):
    r2 = r2_score(y_test[:, i], y_pred_ann[:, i])
    rmse = np.sqrt(mean_squared_error(y_test[:, i], y_pred_ann[:, i]))
    mae = mean_absolute_error(y_test[:, i], y_pred_ann[:, i])
    
    baseline_results[f'ANN_{target}'] = {'R2': r2, 'RMSE': rmse, 'MAE': mae}
    print(f"{target} → R²: {r2:.4f}, RMSE: {rmse:.4f}, MAE: {mae:.4f}")

# ============================================================================
# 6. ANN-GA OPTIMIZATION (Improved)
# ============================================================================
print("\n[6] ANN-GA OPTIMIZATION (Improved)")
print("="*80)

# Setup GA
if 'FitnessMin' in dir(creator):
    del creator.FitnessMin
    del creator.Individual

creator.create("FitnessMin", base.Fitness, weights=(-1.0,))
creator.create("Individual", list, fitness=creator.FitnessMin)

toolbox = base.Toolbox()

# More comprehensive parameter space
# [layer1_neurons, layer2_neurons, layer3_neurons, layer4_neurons, dropout, learning_rate]
toolbox.register("attr_layer1", random.randint, 64, 256)
toolbox.register("attr_layer2", random.randint, 64, 256)
toolbox.register("attr_layer3", random.randint, 32, 128)
toolbox.register("attr_layer4", random.randint, 32, 128)
toolbox.register("attr_dropout", random.uniform, 0.1, 0.5)
toolbox.register("attr_lr", random.uniform, 0.0001, 0.01)

toolbox.register("individual", tools.initCycle, creator.Individual,
                (toolbox.attr_layer1, toolbox.attr_layer2, toolbox.attr_layer3, 
                 toolbox.attr_layer4, toolbox.attr_dropout, toolbox.attr_lr), n=1)
toolbox.register("population", tools.initRepeat, list, toolbox.individual)

def eval_ann_ga(individual):
    """Evaluate ANN configuration using k-fold cross-validation"""
    layer1, layer2, layer3, layer4, dropout, lr = individual
    layers = [int(layer1), int(layer2), int(layer3), int(layer4)]
    dropout = float(dropout)
    lr = float(lr)
    
    try:
        model = create_improved_model(layers=layers, dropout=dropout, 
                                     learning_rate=lr, l2_reg=0.001)
        
        # Use k-fold cross-validation
        kf = KFold(n_splits=3, shuffle=True, random_state=42)
        mse_scores = []
        
        for train_idx, val_idx in kf.split(X_train_scaled):
            X_tr, X_val = X_train_scaled[train_idx], X_train_scaled[val_idx]
            y_tr, y_val = y_train_scaled[train_idx], y_train_scaled[val_idx]
            
            early_stop_ga = EarlyStopping(monitor='val_loss', patience=10, 
                                          restore_best_weights=True, verbose=0)
            
            model.fit(X_tr, y_tr, 
                     validation_data=(X_val, y_val),
                     epochs=50, 
                     batch_size=32, 
                     callbacks=[early_stop_ga],
                     verbose=0)
            
            y_pred = model.predict(X_val, verbose=0)
            mse = mean_squared_error(y_val, y_pred)
            mse_scores.append(mse)
        
        return (np.mean(mse_scores),)
    
    except Exception as e:
        return (float('inf'),)

toolbox.register("evaluate", eval_ann_ga)
toolbox.register("mate", tools.cxBlend, alpha=0.5)
toolbox.register("mutate", tools.mutGaussian, mu=0, sigma=20, indpb=0.3)
toolbox.register("select", tools.selTournament, tournsize=3)

print("\n[6.1] Running Genetic Algorithm (20 individuals, 20 generations)")
print("-"*80)
print("This may take several minutes...")

population = toolbox.population(n=20)  # Increased from 8
n_generations = 20  # Increased from 10

# Evaluate initial population
fitnesses = list(map(toolbox.evaluate, population))
for ind, fit in zip(population, fitnesses):
    ind.fitness.values = fit

print(f"Generation 0: Best fitness = {tools.selBest(population, k=1)[0].fitness.values[0]:.4f}")

# Evolution
for gen in range(1, n_generations + 1):
    offspring = algorithms.varAnd(population, toolbox, cxpb=0.6, mutpb=0.3)
    
    # Constrain parameters to valid ranges
    for ind in offspring:
        ind[0] = max(64, min(256, ind[0]))   # layer1
        ind[1] = max(64, min(256, ind[1]))   # layer2
        ind[2] = max(32, min(128, ind[2]))   # layer3
        ind[3] = max(32, min(128, ind[3]))   # layer4
        ind[4] = max(0.1, min(0.5, ind[4]))  # dropout
        ind[5] = max(0.0001, min(0.01, ind[5]))  # learning_rate
    
    # Evaluate offspring
    fits = list(map(toolbox.evaluate, offspring))
    for fit, ind in zip(fits, offspring):
        ind.fitness.values = fit
    
    # Select next generation
    population = toolbox.select(offspring, k=len(population))
    
    best_fit = tools.selBest(population, k=1)[0].fitness.values[0]
    if gen % 5 == 0:
        print(f"Generation {gen}: Best fitness = {best_fit:.4f}")

# Get best individual
best_individual = tools.selBest(population, k=1)[0]
best_layers = [int(best_individual[0]), int(best_individual[1]), 
               int(best_individual[2]), int(best_individual[3])]
best_dropout = float(best_individual[4])
best_lr = float(best_individual[5])

print("\n[6.2] Best GA-optimized hyperparameters:")
print("-"*80)
print(f"Layers: {best_layers}")
print(f"Dropout: {best_dropout:.3f}")
print(f"Learning Rate: {best_lr:.5f}")

# Train final ANN-GA model with best hyperparameters
print("\n[6.3] Training final ANN-GA model with optimized hyperparameters")
print("-"*80)

ann_ga_model = create_improved_model(layers=best_layers, dropout=best_dropout, 
                                     learning_rate=best_lr, l2_reg=0.001)

history_ga = ann_ga_model.fit(
    X_train_scaled, y_train_scaled,
    validation_split=0.15,
    epochs=500,
    batch_size=32,
    callbacks=[early_stop, reduce_lr],
    verbose=0
)

print(f"Training completed in {len(history_ga.history['loss'])} epochs")

# Evaluate on TEST set
y_pred_scaled_ga = ann_ga_model.predict(X_test_scaled, verbose=0)
y_pred_ga = np.column_stack([
    scalers_y[target].inverse_transform(y_pred_scaled_ga[:, i].reshape(-1, 1)).reshape(-1)
    for i, target in enumerate(targets)
])

print("\nANN-GA Performance on TEST set:")
for i, target in enumerate(targets):
    r2 = r2_score(y_test[:, i], y_pred_ga[:, i])
    rmse = np.sqrt(mean_squared_error(y_test[:, i], y_pred_ga[:, i]))
    mae = mean_absolute_error(y_test[:, i], y_pred_ga[:, i])
    
    baseline_results[f'ANN-GA_{target}'] = {'R2': r2, 'RMSE': rmse, 'MAE': mae}
    print(f"{target} → R²: {r2:.4f}, RMSE: {rmse:.4f}, MAE: {mae:.4f}")

# ============================================================================
# 7. XGBOOST (with hyperparameter tuning)
# ============================================================================
print("\n[7] TRAINING XGBOOST (with hyperparameter tuning)")
print("="*80)

xgb_models = {}
for i, target in enumerate(targets):
    print(f"\n[7.{i+1}] Tuning XGBoost for {target}...")
    print("-"*80)
    
    xgb = XGBRegressor(random_state=42, tree_method='hist')
    
    param_grid = {
        'n_estimators': [100, 200, 300, 500],
        'max_depth': [3, 5, 7, 9],
        'learning_rate': [0.01, 0.05, 0.1, 0.2],
        'subsample': [0.7, 0.8, 0.9, 1.0],
        'colsample_bytree': [0.7, 0.8, 0.9, 1.0],
        'min_child_weight': [1, 3, 5],
        'gamma': [0, 0.1, 0.2]
    }
    
    random_search = RandomizedSearchCV(
        xgb, param_grid, n_iter=30, cv=3,
        scoring='r2', random_state=42, n_jobs=-1, verbose=0
    )
    
    random_search.fit(X_train, y_train[:, i])
    
    best_xgb = random_search.best_estimator_
    xgb_models[target] = best_xgb
    
    # Evaluate on TEST set
    y_pred_xgb = best_xgb.predict(X_test)
    
    r2 = r2_score(y_test[:, i], y_pred_xgb)
    rmse = np.sqrt(mean_squared_error(y_test[:, i], y_pred_xgb))
    mae = mean_absolute_error(y_test[:, i], y_pred_xgb)
    
    baseline_results[f'XGBoost_{target}'] = {'R2': r2, 'RMSE': rmse, 'MAE': mae}
    print(f"{target} → R²: {r2:.4f}, RMSE: {rmse:.4f}, MAE: {mae:.4f}")
    print(f"Best params: n_estimators={best_xgb.n_estimators}, max_depth={best_xgb.max_depth}, "
          f"lr={best_xgb.learning_rate:.3f}")

# ============================================================================
# 8. COMPREHENSIVE RESULTS COMPARISON
# ============================================================================
print("\n" + "="*80)
print("COMPREHENSIVE MODEL COMPARISON (TEST SET PERFORMANCE)")
print("="*80)

# Create results DataFrame
results_df = pd.DataFrame(baseline_results).T
results_df = results_df.reset_index()
results_df[['Model', 'Target']] = results_df['index'].str.split('_', n=1, expand=True)
results_df = results_df.drop('index', axis=1)
results_df = results_df[['Model', 'Target', 'R2', 'RMSE', 'MAE']]

print("\n" + results_df.to_string(index=False))

# Save results
results_df.to_csv("model_comparison_results.csv", index=False)
print("\n✓ Results saved to 'model_comparison_results.csv'")

# Summary by model
print("\n" + "="*80)
print("AVERAGE PERFORMANCE BY MODEL")
print("="*80)
summary = results_df.groupby('Model')[['R2', 'RMSE', 'MAE']].mean()
print(summary)

# ============================================================================
# 9. VISUALIZATION
# ============================================================================
print("\n[9] GENERATING VISUALIZATIONS")
print("="*80)

# 9.1 Model Comparison Bar Chart
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
metrics = ['R2', 'RMSE', 'MAE']
for idx, metric in enumerate(metrics):
    pivot_data = results_df.pivot(index='Model', columns='Target', values=metric)
    pivot_data.plot(kind='bar', ax=axes[idx], width=0.8)
    axes[idx].set_title(f'{metric} Comparison Across Models', fontsize=12, fontweight='bold')
    axes[idx].set_xlabel('Model')
    axes[idx].set_ylabel(metric)
    axes[idx].legend(title='Target Variable')
    axes[idx].grid(axis='y', alpha=0.3)
    if metric == 'R2':
        axes[idx].set_ylim([0, 1])
plt.tight_layout()
plt.savefig("model_comparison_metrics.png", dpi=300)
print("✓ Saved: model_comparison_metrics.png")
plt.close()

# 9.2 XGBoost Predictions vs Actual
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for i, target in enumerate(targets):
    y_pred_xgb = xgb_models[target].predict(X_test)
    axes[i].scatter(y_test[:, i], y_pred_xgb, alpha=0.5, s=20)
    axes[i].plot([y_test[:, i].min(), y_test[:, i].max()], 
                 [y_test[:, i].min(), y_test[:, i].max()], 
                 'r--', lw=2, label='Perfect Prediction')
    axes[i].set_xlabel('Actual', fontsize=11)
    axes[i].set_ylabel('Predicted', fontsize=11)
    axes[i].set_title(f'{target.upper()} - XGBoost (Test Set)\nR² = {baseline_results[f"XGBoost_{target}"]["R2"]:.4f}',
                     fontsize=12, fontweight='bold')
    axes[i].legend()
    axes[i].grid(alpha=0.3)
plt.tight_layout()
plt.savefig("xgboost_predictions_vs_actual.png", dpi=300)
print("✓ Saved: xgboost_predictions_vs_actual.png")
plt.close()

# 9.3 Error Distribution for XGBoost
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for i, target in enumerate(targets):
    y_pred_xgb = xgb_models[target].predict(X_test)
    errors = y_pred_xgb - y_test[:, i]
    axes[i].hist(errors, bins=30, edgecolor='black', alpha=0.7, color='orange')
    axes[i].axvline(0, color='red', linestyle='--', linewidth=2, label='Zero Error')
    axes[i].set_xlabel('Prediction Error', fontsize=11)
    axes[i].set_ylabel('Frequency', fontsize=11)
    axes[i].set_title(f'{target.upper()} - Error Distribution (Test Set)', 
                     fontsize=12, fontweight='bold')
    axes[i].legend()
    axes[i].grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig("xgboost_error_distribution.png", dpi=300)
print("✓ Saved: xgboost_error_distribution.png")
plt.close()

# 9.4 Feature Importance for XGBoost
for target in targets:
    fig, ax = plt.subplots(figsize=(10, 6))
    plot_importance(xgb_models[target], ax=ax, importance_type='gain', 
                   title=f'Feature Importance - {target.upper()} (XGBoost)')
    plt.tight_layout()
    plt.savefig(f"xgboost_feature_importance_{target}.png", dpi=300)
    print(f"✓ Saved: xgboost_feature_importance_{target}.png")
    plt.close()

# 9.5 Time Series Predictions (Test Set)
fig, axes = plt.subplots(3, 1, figsize=(16, 12))
for i, target in enumerate(targets):
    y_pred_xgb = xgb_models[target].predict(X_test)
    
    axes[i].plot(range(len(y_test[:, i])), y_test[:, i], 
                label='Actual', alpha=0.7, linewidth=1.5)
    axes[i].plot(range(len(y_pred_xgb)), y_pred_xgb, 
                label='XGBoost Predicted', alpha=0.7, linewidth=1.5)
    axes[i].set_xlabel('Test Sample Index', fontsize=11)
    axes[i].set_ylabel(target, fontsize=11)
    axes[i].set_title(f'{target.upper()} - Time Series Comparison (Test Set)', 
                     fontsize=12, fontweight='bold')
    axes[i].legend()
    axes[i].grid(alpha=0.3)
plt.tight_layout()
plt.savefig("xgboost_time_series_predictions.png", dpi=300)
print("✓ Saved: xgboost_time_series_predictions.png")
plt.close()

# 9.6 Residual plots
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for i, target in enumerate(targets):
    y_pred_xgb = xgb_models[target].predict(X_test)
    residuals = y_test[:, i] - y_pred_xgb
    axes[i].scatter(y_pred_xgb, residuals, alpha=0.5, s=20)
    axes[i].axhline(0, color='red', linestyle='--', linewidth=2)
    axes[i].set_xlabel('Predicted Values', fontsize=11)
    axes[i].set_ylabel('Residuals', fontsize=11
