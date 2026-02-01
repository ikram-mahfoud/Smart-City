"""
Script d'entraînement LSTM pour prédiction de trafic
Conforme au cahier des charges - Réseaux neuronaux récurrents
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler  # normalisation des données entre 0 et 1
from sklearn.model_selection import train_test_split
import pickle
import matplotlib.pyplot as plt #  pour visualiser les résultats (courbes d’entraînement, résidus…).
 
# Importer TensorFlow/Keras
try:
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout, Bidirectional
    from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
    print("✅ TensorFlow importé avec succès")
except ImportError:
    print("❌ TensorFlow non installé. Installez avec: pip install tensorflow")
    exit()

def prepare_sequences(data, sequence_length=24):
    """
    Prépare les séquences temporelles pour LSTM
    
    Args:
        data: Données normalisées
        sequence_length: Nombre d'heures à considérer (24h par défaut)
    
    Returns:
        X: Séquences d'entrée (samples, timesteps, features)
        y: Valeurs cibles (traffic_volume)
    """
    X, y = [], []
    
    for i in range(len(data) - sequence_length):
        X.append(data[i:i+sequence_length, :-1])  # Toutes les features sauf la dernière
        y.append(data[i+sequence_length, -1])     # Traffic volume
    
    return np.array(X), np.array(y)

def create_lstm_model(sequence_length, n_features):
    """
    Crée un modèle LSTM bidirectionnel
    
    Architecture conforme au cahier des charges:
    - LSTM pour analyser les séries temporelles
    - Prédiction des embouteillages à court terme
    """
    model = Sequential([
        # Première couche LSTM bidirectionnelle
        Bidirectional(LSTM(128, activation='relu', return_sequences=True),
                     input_shape=(sequence_length, n_features)),
        Dropout(0.3),
        
        # Deuxième couche LSTM
        LSTM(64, activation='relu', return_sequences=True),
        Dropout(0.2),
        
        # Troisième couche LSTM
        LSTM(32, activation='relu'),
        Dropout(0.2),
        
        # Couches Dense
        Dense(16, activation='relu'),
        Dropout(0.1),
        Dense(1)  # Prédiction du volume de trafic
    ])
    
    model.compile(
        optimizer='adam',
        loss='mse',
        metrics=['mae', 'mse']
    )
    
    return model

def train_lstm_model(csv_path='traffic_dataset.csv', epochs=50):
    """
    Entraîne le modèle LSTM sur les données de trafic
    """
    print("=" * 70)
    print("ENTRAÎNEMENT MODÈLE LSTM - PRÉDICTION TRAFIC")
    print("=" * 70)
    
    # 1. CHARGEMENT DES DONNÉES
    print("\n📂 Étape 1: Chargement des données...")
    df = pd.read_csv(csv_path)
    print(f"   ✓ {len(df)} échantillons chargés")
    
    # 2. PRÉTRAITEMENT
    print("\n🔧 Étape 2: Prétraitement des données...")
    
    # Convertir date_time
    df['date_time'] = pd.to_datetime(df['date_time'])
    df = df.sort_values('date_time')
    
    # Extraire features temporelles
    df['hour'] = df['date_time'].dt.hour
    df['day_of_week'] = df['date_time'].dt.dayofweek
    df['month'] = df['date_time'].dt.month
    df['day'] = df['date_time'].dt.day
    
    # Encoder variables catégorielles
    weather_main_map = {weather: idx for idx, weather in enumerate(df['weather_main'].unique())}
    weather_desc_map = {desc: idx for idx, desc in enumerate(df['weather_description'].unique())}
    
    df['weather_main_encoded'] = df['weather_main'].map(weather_main_map)
    df['weather_desc_encoded'] = df['weather_description'].map(weather_desc_map)
    
    print("   ✓ Variables temporelles extraites")
    print("   ✓ Variables catégorielles encodées")
    
    # Sélectionner features
    feature_columns = [
        'temp', 'rain_1h', 'snow_1h', 'clouds_all',
        'weather_main_encoded', 'weather_desc_encoded',
        'hour', 'day_of_week', 'month', 'day'
    ]
    
    # Préparer données pour normalisation
    data = df[feature_columns + ['traffic_volume']].values
    
    # Normalisation
    scaler = MinMaxScaler()
    scaled_data = scaler.fit_transform(data)
    
    print(f"   ✓ Données normalisées avec MinMaxScaler")
    
    # 3. CRÉATION DES SÉQUENCES
    print("\n📊 Étape 3: Création des séquences temporelles...")
    
    sequence_length = 24  # 24 heures de données pour prédire la prochaine heure
    X, y = prepare_sequences(scaled_data, sequence_length)
    
    print(f"   ✓ {len(X)} séquences créées")
    print(f"   ✓ Forme X: {X.shape} (samples, timesteps, features)")
    print(f"   ✓ Forme y: {y.shape}")
    
    # 4. SPLIT TRAIN/TEST
    print("\n✂️ Étape 4: Division train/test...")
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, shuffle=False
    )
    
    print(f"   ✓ Train: {len(X_train)} échantillons")
    print(f"   ✓ Test: {len(X_test)} échantillons")
    
    # 5. CRÉATION DU MODÈLE
    print("\n🤖 Étape 5: Création du modèle LSTM...")
    
    n_features = X.shape[2]
    model = create_lstm_model(sequence_length, n_features)
    
    print(f"   ✓ Modèle créé avec {n_features} features")
    print("\n   📋 Architecture du modèle:")
    model.summary()
    
    # 6. ENTRAÎNEMENT
    print(f"\n🎓 Étape 6: Entraînement du modèle ({epochs} epochs)...")
    
    # Callbacks
    early_stop = EarlyStopping(
        monitor='val_loss',
        patience=10,
        restore_best_weights=True
    )
    
    checkpoint = ModelCheckpoint(
        'models/lstm_model_best.h5',
        monitor='val_loss',
        save_best_only=True,
        verbose=0
    )
    
    # Entraînement
    history = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=32,
        validation_data=(X_test, y_test),
        callbacks=[early_stop, checkpoint],
        verbose=1
    )
    
    # 7. ÉVALUATION
    print("\n📈 Étape 7: Évaluation du modèle...")
    
    train_loss, train_mae, train_mse = model.evaluate(X_train, y_train, verbose=0)
    test_loss, test_mae, test_mse = model.evaluate(X_test, y_test, verbose=0)
    
    print(f"\n   📊 Résultats Train:")
    print(f"      - Loss: {train_loss:.4f}")
    print(f"      - MAE: {train_mae:.4f}")
    print(f"      - RMSE: {np.sqrt(train_mse):.4f}")
    
    print(f"\n   📊 Résultats Test:")
    print(f"      - Loss: {test_loss:.4f}")
    print(f"      - MAE: {test_mae:.4f}")
    print(f"      - RMSE: {np.sqrt(test_mse):.4f}")
    
    # Calculer R² score
    y_pred = model.predict(X_test, verbose=0)
    r2 = 1 - (test_mse / np.var(y_test))
    print(f"      - R² Score: {r2:.4f}")
    
    # 8. SAUVEGARDE
    print("\n💾 Étape 8: Sauvegarde du modèle...")
    
    model.save('models/lstm_model.h5')
    
    with open('models/lstm_scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    
    with open('models/lstm_config.pkl', 'wb') as f:
        pickle.dump({
            'sequence_length': sequence_length,
            'feature_columns': feature_columns,
            'weather_main_map': weather_main_map,
            'weather_desc_map': weather_desc_map
        }, f)
    
    print("   ✓ Modèle sauvegardé: models/lstm_model.h5")
    print("   ✓ Scaler sauvegardé: models/lstm_scaler.pkl")
    print("   ✓ Config sauvegardée: models/lstm_config.pkl")
    
    # 9. VISUALISATION
    print("\n📊 Étape 9: Création des visualisations...")
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('LSTM Traffic Prediction - Training Results', fontsize=16, fontweight='bold')
    
    # Loss
    axes[0, 0].plot(history.history['loss'], label='Train Loss', color='blue')
    axes[0, 0].plot(history.history['val_loss'], label='Val Loss', color='red')
    axes[0, 0].set_title('Model Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.3)
    
    # MAE
    axes[0, 1].plot(history.history['mae'], label='Train MAE', color='blue')
    axes[0, 1].plot(history.history['val_mae'], label='Val MAE', color='red')
    axes[0, 1].set_title('Mean Absolute Error')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('MAE')
    axes[0, 1].legend()
    axes[0, 1].grid(alpha=0.3)
    
    # Predictions vs Actual
    axes[1, 0].scatter(y_test, y_pred, alpha=0.5, color='blue')
    axes[1, 0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 
                    'r--', lw=2, label='Perfect Prediction')
    axes[1, 0].set_title('Predictions vs Actual')
    axes[1, 0].set_xlabel('Actual Traffic Volume')
    axes[1, 0].set_ylabel('Predicted Traffic Volume')
    axes[1, 0].legend()
    axes[1, 0].grid(alpha=0.3)
    
    # Residuals
    residuals = y_test - y_pred.flatten()
    axes[1, 1].hist(residuals, bins=50, color='purple', alpha=0.7)
    axes[1, 1].set_title('Residuals Distribution')
    axes[1, 1].set_xlabel('Residual')
    axes[1, 1].set_ylabel('Frequency')
    axes[1, 1].grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('lstm_training_results.png', dpi=300, bbox_inches='tight')
    print("   ✓ Graphiques sauvegardés: lstm_training_results.png")
    
    # 10. RÉSUMÉ
    print("\n" + "=" * 70)
    print("✅ ENTRAÎNEMENT TERMINÉ AVEC SUCCÈS!")
    print("=" * 70)
    print(f"\n📊 Résumé des Performances:")
    print(f"   - R² Score: {r2:.4f} ({'Excellent' if r2 > 0.9 else 'Bon' if r2 > 0.7 else 'Acceptable'})")
    print(f"   - RMSE: {np.sqrt(test_mse):.2f}")
    print(f"   - MAE: {test_mae:.2f}")
    
    print(f"\n📁 Fichiers générés:")
    print(f"   - models/lstm_model.h5")
    print(f"   - models/lstm_scaler.pkl")
    print(f"   - models/lstm_config.pkl")
    print(f"   - lstm_training_results.png")
    
    print(f"\n💡 Utilisation:")
    print(f"   Le modèle LSTM est maintenant disponible dans l'interface web!")
    print(f"   Sélectionnez 'LSTM (Deep Learning)' dans le formulaire de prédiction.")
    
    return model, history, scaler

if __name__ == "__main__":
    try:
        model, history, scaler = train_lstm_model(epochs=50)
    except FileNotFoundError:
        print("\n❌ Erreur: traffic_dataset.csv non trouvé!")
        print("   Exécutez d'abord: python create_dataset.py")
    except Exception as e:
        print(f"\n❌ Erreur pendant l'entraînement: {e}")
        import traceback
        traceback.print_exc()