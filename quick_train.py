"""
Script d'entraînement rapide - Version simplifiée (10 minutes)
Pour démo et tests rapides
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import pickle
import os

print("🚀 ENTRAÎNEMENT RAPIDE - Modèles de Prédiction de Trafic")
print("=" * 60)

# Créer dossiers
os.makedirs('models', exist_ok=True)

# 1. CHARGER DONNÉES
print("\n📂 Étape 1/4: Chargement des données...")
df = pd.read_csv('traffic_dataset.csv')
print(f"   ✓ {len(df)} échantillons chargés")

# 2. PRÉTRAITEMENT
print("\n🔧 Étape 2/4: Prétraitement...")

# Convertir date
df['date_time'] = pd.to_datetime(df['date_time'])
df = df.sort_values('date_time')

# Extraire features temporelles
df['year'] = df['date_time'].dt.year
df['month'] = df['date_time'].dt.month
df['day'] = df['date_time'].dt.day
df['hour'] = df['date_time'].dt.hour
df['day_of_week'] = df['date_time'].dt.dayofweek

# Encoder météo
weather_main_map = {w: i for i, w in enumerate(df['weather_main'].unique())}
weather_desc_map = {d: i for i, d in enumerate(df['weather_description'].unique())}

df['weather_main_encoded'] = df['weather_main'].map(weather_main_map)
df['weather_desc_encoded'] = df['weather_description'].map(weather_desc_map)

# Features
feature_columns = [
    'temp', 'rain_1h', 'snow_1h', 'clouds_all',
    'weather_main_encoded', 'weather_desc_encoded',
    'hour', 'day_of_week', 'month'
]

X = df[feature_columns].values
y = df['traffic_volume'].values

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"   ✓ Train: {len(X_train)}, Test: {len(X_test)}")

# 3. ENTRAÎNER MODÈLES
print("\n🤖 Étape 3/4: Entraînement des modèles...")

models = {
    'GradientBoostingRegressor': GradientBoostingRegressor(n_estimators=100, random_state=42),
    'RandomForestRegressor': RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
    'LinearRegression': LinearRegression()
}

results = {}

for name, model in models.items():
    print(f"\n   🔄 {name}...")
    
    # Entraîner
    model.fit(X_train, y_train)
    
    # Prédire
    y_pred = model.predict(X_test)
    
    # Métriques
    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    
    results[name] = {
        'r2_score': r2,
        'rmse': rmse,
        'mae': mae
    }
    
    print(f"      R²: {r2:.4f}, RMSE: {rmse:.2f}, MAE: {mae:.2f}")
    
    # Sauvegarder
    with open(f'models/{name}.pkl', 'wb') as f:
        pickle.dump(model, f)
    
    print(f"      ✓ Sauvegardé")

# 4. LSTM (OPTIONNEL)
print("\n🧠 Entraînement LSTM (optionnel)...")

try:
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    from tensorflow.keras.callbacks import EarlyStopping
    
    # Préparer séquences
    scaler = MinMaxScaler()
    data = df[feature_columns + ['traffic_volume']].values
    scaled_data = scaler.fit_transform(data)
    
    sequence_length = 24
    X_seq, y_seq = [], []
    
    for i in range(len(scaled_data) - sequence_length):
        X_seq.append(scaled_data[i:i+sequence_length, :-1])
        y_seq.append(scaled_data[i+sequence_length, -1])
    
    X_seq = np.array(X_seq)
    y_seq = np.array(y_seq)
    
    split = int(0.8 * len(X_seq))
    X_train_seq = X_seq[:split]
    X_test_seq = X_seq[split:]
    y_train_seq = y_seq[:split]
    y_test_seq = y_seq[split:]
    
    # Modèle LSTM
    model_lstm = Sequential([
        LSTM(64, activation='relu', return_sequences=True, 
             input_shape=(sequence_length, X_seq.shape[2])),
        Dropout(0.2),
        LSTM(32, activation='relu'),
        Dropout(0.2),
        Dense(16, activation='relu'),
        Dense(1)
    ])
    
    model_lstm.compile(optimizer='adam', loss='mse', metrics=['mae'])
    
    early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
    
    print("   🎓 Entraînement LSTM (20 epochs)...")
    history = model_lstm.fit(
        X_train_seq, y_train_seq,
        epochs=20,
        batch_size=32,
        validation_data=(X_test_seq, y_test_seq),
        callbacks=[early_stop],
        verbose=0
    )
    
    # Évaluer
    y_pred_lstm = model_lstm.predict(X_test_seq, verbose=0)
    mse_lstm = mean_squared_error(y_test_seq, y_pred_lstm)
    r2_lstm = 1 - (mse_lstm / np.var(y_test_seq))
    
    results['LSTM'] = {
        'r2_score': r2_lstm,
        'rmse': np.sqrt(mse_lstm),
        'mae': mean_absolute_error(y_test_seq, y_pred_lstm)
    }
    
    print(f"      R²: {r2_lstm:.4f}")
    
    # Sauvegarder
    model_lstm.save('models/lstm_model.h5')
    with open('models/lstm_scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    
    print("      ✓ LSTM sauvegardé")
    
except ImportError:
    print("   ⚠️  TensorFlow non disponible - LSTM ignoré")
    print("      Installation: pip install tensorflow")
except Exception as e:
    print(f"   ⚠️  Erreur LSTM: {e}")

# 5. SAUVEGARDER CONFIGS
print("\n💾 Étape 4/4: Sauvegarde des configurations...")

config = {
    'weather_main_map': weather_main_map,
    'weather_desc_map': weather_desc_map,
    'feature_columns': feature_columns
}

with open('models/encodings.pkl', 'wb') as f:
    pickle.dump(config, f)

print("   ✓ Configurations sauvegardées")

# RÉSUMÉ
print("\n" + "=" * 60)
print("✅ ENTRAÎNEMENT TERMINÉ!")
print("=" * 60)

print("\n📊 RÉSULTATS:")
print("┌─────────────────────────────┬──────────┬──────────┐")
print("│ Modèle                      │ R² Score │   RMSE   │")
print("├─────────────────────────────┼──────────┼──────────┤")

for name, metrics in sorted(results.items(), key=lambda x: x[1]['r2_score'], reverse=True):
    print(f"│ {name:27} │ {metrics['r2_score']:8.4f} │ {metrics['rmse']:8.2f} │")

print("└─────────────────────────────┴──────────┴──────────┘")

best = max(results.items(), key=lambda x: x[1]['r2_score'])
print(f"\n🏆 Meilleur modèle: {best[0]} (R² = {best[1]['r2_score']:.4f})")

print("\n📁 Fichiers générés:")
for model_name in models.keys():
    print(f"   ✓ models/{model_name}.pkl")

if 'LSTM' in results:
    print(f"   ✓ models/lstm_model.h5")
    print(f"   ✓ models/lstm_scaler.pkl")

print(f"   ✓ models/encodings.pkl")

print("\n💡 Prochaine étape:")
print("   python app.py")
print("   Puis ouvrir: http://127.0.0.1:5000")

print("\n✨ Tous les modèles sont prêts à être utilisés!")