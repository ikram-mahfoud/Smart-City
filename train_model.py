import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import pickle
import os
import matplotlib.pyplot as plt

print("=" * 60)
print("TRAFFIC PREDICTION MODEL TRAINER")
print("=" * 60)

# Step 1: Load the dataset
print("\n📂 Step 1: Loading dataset...")
try:
    df = pd.read_csv('traffic_dataset.csv')
    print(f"✅ Dataset loaded successfully!")
    print(f"   - Total samples: {len(df)}")
    print(f"   - Features: {df.columns.tolist()}")
except FileNotFoundError:
    print("❌ Error: 'traffic_dataset.csv' not found!")
    print("   Please run 'create_dataset.py' first to generate the dataset.")
    exit()

# Step 2: Data Preprocessing
print("\n🔧 Step 2: Preprocessing data...")

# Convert date_time to datetime
df['date_time'] = pd.to_datetime(df['date_time'])

# Extract time features
df['year'] = df['date_time'].dt.year
df['month'] = df['date_time'].dt.month
df['day'] = df['date_time'].dt.day
df['hour'] = df['date_time'].dt.hour
df['day_of_week'] = df['date_time'].dt.dayofweek

print("   ✓ Extracted time features (year, month, day, hour, day_of_week)")

# Encode categorical variables
print("   ✓ Encoding categorical variables...")

# Weather main encoding
weather_main_unique = df['weather_main'].unique()
weather_main_map = {weather: idx for idx, weather in enumerate(weather_main_unique)}
df['weather_main_encoded'] = df['weather_main'].map(weather_main_map)

# Weather description encoding
weather_desc_unique = df['weather_description'].unique()
weather_desc_map = {desc: idx for idx, desc in enumerate(weather_desc_unique)}
df['weather_desc_encoded'] = df['weather_description'].map(weather_desc_map)

print(f"      - Weather conditions: {len(weather_main_unique)} types")
print(f"      - Weather descriptions: {len(weather_desc_unique)} types")

# Step 3: Feature Selection
print("\n📊 Step 3: Selecting features...")

feature_columns = [
    'temp',
    'rain_1h',
    'snow_1h',
    'clouds_all',
    'weather_main_encoded',
    'weather_desc_encoded',
    'year',
    'month',
    'day',
    'hour',
    'day_of_week'
]

X = df[feature_columns]
y = df['traffic_volume']

print(f"   ✓ Features selected: {len(feature_columns)}")
print(f"   ✓ Target variable: traffic_volume")

# Step 4: Train-Test Split
print("\n✂️ Step 4: Splitting data into train/test sets...")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"   ✓ Training samples: {len(X_train)}")
print(f"   ✓ Testing samples: {len(X_test)}")

# Step 5: Train Multiple Models
print("\n🤖 Step 5: Training machine learning models...")
print("-" * 60)

models = {
    'GradientBoostingRegressor': GradientBoostingRegressor(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=5,
        random_state=42
    ),
    'RandomForestRegressor': RandomForestRegressor(
        n_estimators=100,
        max_depth=20,
        random_state=42,
        n_jobs=-1
    ),
    'LinearRegression': LinearRegression()
}

results = {}
predictions = {}

for name, model in models.items():
    print(f"\n🔄 Training {name}...")
    
    # Train the model
    model.fit(X_train, y_train)
    print(f"   ✓ Model trained successfully!")
    
    # Make predictions
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)
    predictions[name] = y_pred_test
    
    # Calculate metrics
    r2_train = r2_score(y_train, y_pred_train)
    r2_test = r2_score(y_test, y_pred_test)
    mse = mean_squared_error(y_test, y_pred_test)
    mae = mean_absolute_error(y_test, y_pred_test)
    rmse = np.sqrt(mse)
    
    results[name] = {
        'r2_train': r2_train,
        'r2_test': r2_test,
        'mse': mse,
        'mae': mae,
        'rmse': rmse
    }
    
    print(f"   📈 Performance Metrics:")
    print(f"      - R² Score (Train): {r2_train:.4f}")
    print(f"      - R² Score (Test):  {r2_test:.4f}")
    print(f"      - MSE:  {mse:.2f}")
    print(f"      - MAE:  {mae:.2f}")
    print(f"      - RMSE: {rmse:.2f}")
    
    # Save the model
    os.makedirs('models', exist_ok=True)
    model_filename = f'models/{name}.pkl'
    with open(model_filename, 'wb') as f:
        pickle.dump(model, f)
    print(f"   💾 Model saved: {model_filename}")

# Step 6: Save Encodings
print("\n💾 Step 6: Saving encodings and metadata...")

encodings = {
    'weather_main_map': weather_main_map,
    'weather_desc_map': weather_desc_map,
    'feature_columns': feature_columns
}

with open('models/encodings.pkl', 'wb') as f:
    pickle.dump(encodings, f)

print("   ✓ Encodings saved: models/encodings.pkl")

# Step 7: Model Comparison
print("\n" + "=" * 60)
print("📊 MODEL COMPARISON SUMMARY")
print("=" * 60)

# Find best model
best_model = max(results.items(), key=lambda x: x[1]['r2_test'])

for name, metrics in results.items():
    print(f"\n{name}:")
    print(f"  R² Score:  {metrics['r2_test']:.4f}")
    print(f"  RMSE:      {metrics['rmse']:.2f}")
    print(f"  MAE:       {metrics['mae']:.2f}")
    if name == best_model[0]:
        print("  ⭐ BEST MODEL")

# Step 8: Visualization
print("\n📈 Step 8: Creating visualization...")

try:
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('Traffic Prediction Model Analysis', fontsize=16, fontweight='bold')
    
    # Plot 1: R² Score Comparison
    ax1 = axes[0, 0]
    model_names = list(results.keys())
    r2_scores = [results[m]['r2_test'] for m in model_names]
    colors = ['#00d4ff', '#7b2ff7', '#ff6b6b']
    ax1.bar(model_names, r2_scores, color=colors, alpha=0.7)
    ax1.set_ylabel('R² Score')
    ax1.set_title('Model Performance (R² Score)')
    ax1.set_ylim([0, 1])
    ax1.grid(axis='y', alpha=0.3)
    
    # Plot 2: RMSE Comparison
    ax2 = axes[0, 1]
    rmse_scores = [results[m]['rmse'] for m in model_names]
    ax2.bar(model_names, rmse_scores, color=colors, alpha=0.7)
    ax2.set_ylabel('RMSE')
    ax2.set_title('Root Mean Square Error (Lower is Better)')
    ax2.grid(axis='y', alpha=0.3)
    
    # Plot 3: Actual vs Predicted (Best Model)
    ax3 = axes[1, 0]
    best_predictions = predictions[best_model[0]]
    ax3.scatter(y_test, best_predictions, alpha=0.5, c='#00d4ff')
    ax3.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 
             'r--', lw=2, label='Perfect Prediction')
    ax3.set_xlabel('Actual Traffic Volume')
    ax3.set_ylabel('Predicted Traffic Volume')
    ax3.set_title(f'Actual vs Predicted ({best_model[0]})')
    ax3.legend()
    ax3.grid(alpha=0.3)
    
    # Plot 4: Residuals (Best Model)
    ax4 = axes[1, 1]
    residuals = y_test - best_predictions
    ax4.scatter(best_predictions, residuals, alpha=0.5, c='#7b2ff7')
    ax4.axhline(y=0, color='r', linestyle='--', lw=2)
    ax4.set_xlabel('Predicted Traffic Volume')
    ax4.set_ylabel('Residuals')
    ax4.set_title(f'Residual Plot ({best_model[0]})')
    ax4.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('model_analysis.png', dpi=300, bbox_inches='tight')
    print("   ✓ Visualization saved: model_analysis.png")
    
except Exception as e:
    print(f"   ⚠️ Could not create visualization: {e}")

# Step 9: Test Prediction
print("\n🧪 Step 9: Testing prediction with sample data...")

# Create a sample input
sample_input = {
    'temp': 285.0,
    'rain_1h': 0.0,
    'snow_1h': 0.0,
    'clouds_all': 40,
    'weather_main_encoded': weather_main_map['Clouds'],
    'weather_desc_encoded': weather_desc_map['scattered clouds'],
    'year': 2012,
    'month': 10,
    'day': 15,
    'hour': 17,  # 5 PM (rush hour)
    'day_of_week': 2  # Wednesday
}

sample_df = pd.DataFrame([sample_input])

print("\n📋 Sample Input:")
print(f"   Temperature: 285K (12°C)")
print(f"   Weather: Clouds - scattered clouds")
print(f"   Date: 2012-10-15 17:00 (Wednesday, 5 PM)")

print("\n🔮 Predictions:")
for name, model in models.items():
    with open(f'models/{name}.pkl', 'rb') as f:
        loaded_model = pickle.load(f)
    prediction = loaded_model.predict(sample_df)[0]
    
    # Classify traffic level
    if prediction < 2000:
        level = "🟢 Low Traffic"
    elif prediction < 4000:
        level = "🟡 Medium Traffic"
    else:
        level = "🔴 High Traffic"
    
    print(f"   {name}: {prediction:.0f} vehicles - {level}")

print("\n" + "=" * 60)
print("✅ TRAINING COMPLETE!")
print("=" * 60)
print("\n📁 Generated Files:")
print("   ✓ models/GradientBoostingRegressor.pkl")
print("   ✓ models/RandomForestRegressor.pkl")
print("   ✓ models/LinearRegression.pkl")
print("   ✓ models/encodings.pkl")
print("   ✓ model_analysis.png")
print("\n💡 You can now use these models in your Flask application!")
print("   Or load them for predictions using:")
print("   >>> import pickle")
print("   >>> with open('models/GradientBoostingRegressor.pkl', 'rb') as f:")
print("   >>>     model = pickle.load(f)")