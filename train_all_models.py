"""
Script d'entraînement complet pour tous les modèles
- Modèles ML classiques (Gradient Boosting, Random Forest, Linear Regression)
- Deep Learning (LSTM, CNN, DNN)
- Comparaison des performances
- Visualisations
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import pickle
import os
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Vérifier TensorFlow
try:
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout, Conv1D, MaxPooling1D, Flatten, Bidirectional
    from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
    from tensorflow.keras.optimizers import Adam
    TENSORFLOW_AVAILABLE = True
    print("✅ TensorFlow disponible")
except ImportError:
    TENSORFLOW_AVAILABLE = False
    print("⚠️  TensorFlow non disponible - Les modèles Deep Learning seront ignorés")
    print("   Installation: pip install tensorflow")

# Créer dossiers
os.makedirs('models', exist_ok=True)
os.makedirs('results', exist_ok=True)


class TrafficModelTrainer:
    """
    Classe pour entraîner tous les modèles de prédiction de trafic
    """
    
    def __init__(self, csv_path='traffic_dataset.csv'):
        self.csv_path = csv_path
        self.df = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.scaler = None
        self.results = {}
        
    def load_and_preprocess_data(self):
        """Charge et prétraite les données"""
        print("\n" + "="*70)
        print("📂 ÉTAPE 1: CHARGEMENT ET PRÉTRAITEMENT DES DONNÉES")
        print("="*70)
        
        # Charger données
        print(f"\n📥 Chargement de {self.csv_path}...")
        self.df = pd.read_csv(self.csv_path)
        print(f"   ✓ {len(self.df)} échantillons chargés")
        print(f"   ✓ Colonnes: {list(self.df.columns)}")
        
        # Convertir date_time
        if 'date_time' in self.df.columns:
            self.df['date_time'] = pd.to_datetime(self.df['date_time'])
            self.df = self.df.sort_values('date_time')
            
            # Extraire features temporelles
            self.df['year'] = self.df['date_time'].dt.year
            self.df['month'] = self.df['date_time'].dt.month
            self.df['day'] = self.df['date_time'].dt.day
            self.df['hour'] = self.df['date_time'].dt.hour
            self.df['day_of_week'] = self.df['date_time'].dt.dayofweek
            self.df['is_weekend'] = self.df['day_of_week'].isin([5, 6]).astype(int)
            
            print("   ✓ Features temporelles extraites")
        
        # Encoder variables catégorielles
        self.weather_main_map = {weather: idx for idx, weather in enumerate(self.df['weather_main'].unique())}
        self.weather_desc_map = {desc: idx for idx, desc in enumerate(self.df['weather_description'].unique())}
        
        self.df['weather_main_encoded'] = self.df['weather_main'].map(self.weather_main_map)
        self.df['weather_desc_encoded'] = self.df['weather_description'].map(self.weather_desc_map)
        
        print(f"   ✓ Variables catégorielles encodées")
        print(f"      - {len(self.weather_main_map)} types de météo")
        print(f"      - {len(self.weather_desc_map)} descriptions météo")
        
        # Sélectionner features
        self.feature_columns = [
            'temp', 'rain_1h', 'snow_1h', 'clouds_all',
            'weather_main_encoded', 'weather_desc_encoded',
            'hour', 'day_of_week', 'month', 'is_weekend'
        ]
        
        print(f"\n   ✓ Features sélectionnées: {len(self.feature_columns)}")
        for i, feat in enumerate(self.feature_columns, 1):
            print(f"      {i}. {feat}")
        
        # Préparer X et y
        X = self.df[self.feature_columns].values
        y = self.df['traffic_volume'].values
        
        # Split train/test
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, shuffle=False
        )
        
        print(f"\n   ✓ Données divisées:")
        print(f"      - Train: {len(self.X_train)} échantillons ({len(self.X_train)/len(X)*100:.1f}%)")
        print(f"      - Test:  {len(self.X_test)} échantillons ({len(self.X_test)/len(X)*100:.1f}%)")
        
        # Statistiques
        print(f"\n   📊 Statistiques du trafic:")
        print(f"      - Min:    {y.min():.0f} véhicules")
        print(f"      - Max:    {y.max():.0f} véhicules")
        print(f"      - Moyenne: {y.mean():.0f} véhicules")
        print(f"      - Médiane: {np.median(y):.0f} véhicules")
        
        return self
    
    def train_classical_models(self):
        """Entraîne les modèles ML classiques"""
        print("\n" + "="*70)
        print("🤖 ÉTAPE 2: ENTRAÎNEMENT MODÈLES ML CLASSIQUES")
        print("="*70)
        
        models = {
            'GradientBoostingRegressor': GradientBoostingRegressor(
                n_estimators=200,
                learning_rate=0.1,
                max_depth=5,
                random_state=42,
                verbose=0
            ),
            'RandomForestRegressor': RandomForestRegressor(
                n_estimators=200,
                max_depth=20,
                random_state=42,
                n_jobs=-1,
                verbose=0
            ),
            'LinearRegression': LinearRegression()
        }
        
        for name, model in models.items():
            print(f"\n🔄 Entraînement {name}...")
            
            # Entraîner
            model.fit(self.X_train, self.y_train)
            
            # Prédictions
            y_train_pred = model.predict(self.X_train)
            y_test_pred = model.predict(self.X_test)
            
            # Métriques
            train_r2 = r2_score(self.y_train, y_train_pred)
            test_r2 = r2_score(self.y_test, y_test_pred)
            mse = mean_squared_error(self.y_test, y_test_pred)
            mae = mean_absolute_error(self.y_test, y_test_pred)
            rmse = np.sqrt(mse)
            
            self.results[name] = {
                'model': model,
                'train_r2': train_r2,
                'test_r2': test_r2,
                'mse': mse,
                'mae': mae,
                'rmse': rmse,
                'predictions': y_test_pred
            }
            
            print(f"   ✅ Entraînement terminé!")
            print(f"   📊 Performances:")
            print(f"      - R² (Train): {train_r2:.4f}")
            print(f"      - R² (Test):  {test_r2:.4f}")
            print(f"      - RMSE:       {rmse:.2f}")
            print(f"      - MAE:        {mae:.2f}")
            
            # Sauvegarder
            with open(f'models/{name}.pkl', 'wb') as f:
                pickle.dump(model, f)
            print(f"   💾 Modèle sauvegardé: models/{name}.pkl")
        
        return self
    
    def prepare_sequences_lstm(self, sequence_length=24):
        """Prépare les séquences pour LSTM"""
        # Normaliser données
        scaler = MinMaxScaler()
        data = self.df[self.feature_columns + ['traffic_volume']].values
        scaled_data = scaler.fit_transform(data)
        
        # Créer séquences
        X, y = [], []
        for i in range(len(scaled_data) - sequence_length):
            X.append(scaled_data[i:i+sequence_length, :-1])
            y.append(scaled_data[i+sequence_length, -1])
        
        X = np.array(X)
        y = np.array(y)
        
        # Split
        split = int(0.8 * len(X))
        X_train = X[:split]
        X_test = X[split:]
        y_train = y[:split]
        y_test = y[split:]
        
        return X_train, X_test, y_train, y_test, scaler
    
    def train_lstm_model(self, epochs=50):
        """Entraîne modèle LSTM"""
        if not TENSORFLOW_AVAILABLE:
            print("\n⚠️  LSTM ignoré (TensorFlow non disponible)")
            return self
        
        print("\n" + "="*70)
        print("🧠 ÉTAPE 3: ENTRAÎNEMENT MODÈLE LSTM")
        print("="*70)
        
        print("\n📊 Préparation des séquences temporelles...")
        sequence_length = 24
        X_train, X_test, y_train, y_test, scaler = self.prepare_sequences_lstm(sequence_length)
        
        print(f"   ✓ Séquences créées:")
        print(f"      - Forme X_train: {X_train.shape}")
        print(f"      - Forme y_train: {y_train.shape}")
        print(f"      - Longueur séquence: {sequence_length} heures")
        
        print("\n🏗️  Construction du modèle LSTM...")
        model = Sequential([
            Bidirectional(LSTM(128, activation='relu', return_sequences=True),
                         input_shape=(sequence_length, X_train.shape[2])),
            Dropout(0.3),
            LSTM(64, activation='relu', return_sequences=True),
            Dropout(0.2),
            LSTM(32, activation='relu'),
            Dropout(0.2),
            Dense(16, activation='relu'),
            Dense(1)
        ])
        
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='mse',
            metrics=['mae']
        )
        
        print("   ✓ Architecture:")
        model.summary()
        
        print(f"\n🎓 Entraînement ({epochs} epochs)...")
        
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=0.00001),
            ModelCheckpoint('models/lstm_best.h5', save_best_only=True, monitor='val_loss')
        ]
        
        history = model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=32,
            validation_data=(X_test, y_test),
            callbacks=callbacks,
            verbose=1
        )
        
        print("\n✅ Entraînement LSTM terminé!")
        
        # Évaluation
        y_pred = model.predict(X_test, verbose=0)
        mse = mean_squared_error(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        r2 = 1 - (mse / np.var(y_test))
        
        self.results['LSTM'] = {
            'model': model,
            'history': history.history,
            'test_r2': r2,
            'mse': mse,
            'mae': mae,
            'rmse': rmse,
            'predictions': y_pred,
            'scaler': scaler,
            'sequence_length': sequence_length
        }
        
        print(f"\n   📊 Performances LSTM:")
        print(f"      - R² Score: {r2:.4f}")
        print(f"      - RMSE:     {rmse:.2f}")
        print(f"      - MAE:      {mae:.2f}")
        
        # Sauvegarder
        model.save('models/lstm_model.h5')
        with open('models/lstm_scaler.pkl', 'wb') as f:
            pickle.dump(scaler, f)
        
        print("   💾 Modèle sauvegardé: models/lstm_model.h5")
        
        return self
    
    def train_cnn_model(self, epochs=50):
        """Entraîne modèle CNN 1D"""
        if not TENSORFLOW_AVAILABLE:
            print("\n⚠️  CNN ignoré (TensorFlow non disponible)")
            return self
        
        print("\n" + "="*70)
        print("🧠 ÉTAPE 4: ENTRAÎNEMENT MODÈLE CNN")
        print("="*70)
        
        print("\n📊 Préparation des séquences...")
        sequence_length = 24
        X_train, X_test, y_train, y_test, scaler = self.prepare_sequences_lstm(sequence_length)
        
        print("\n🏗️  Construction du modèle CNN 1D...")
        model = Sequential([
            Conv1D(64, kernel_size=3, activation='relu', input_shape=(sequence_length, X_train.shape[2])),
            MaxPooling1D(pool_size=2),
            Conv1D(128, kernel_size=3, activation='relu'),
            MaxPooling1D(pool_size=2),
            Conv1D(64, kernel_size=3, activation='relu'),
            Flatten(),
            Dense(64, activation='relu'),
            Dropout(0.3),
            Dense(32, activation='relu'),
            Dropout(0.2),
            Dense(1)
        ])
        
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='mse',
            metrics=['mae']
        )
        
        print("   ✓ Architecture:")
        model.summary()
        
        print(f"\n🎓 Entraînement ({epochs} epochs)...")
        
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
            ModelCheckpoint('models/cnn_best.h5', save_best_only=True, monitor='val_loss')
        ]
        
        history = model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=32,
            validation_data=(X_test, y_test),
            callbacks=callbacks,
            verbose=1
        )
        
        print("\n✅ Entraînement CNN terminé!")
        
        # Évaluation
        y_pred = model.predict(X_test, verbose=0)
        mse = mean_squared_error(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        r2 = 1 - (mse / np.var(y_test))
        
        self.results['CNN'] = {
            'model': model,
            'history': history.history,
            'test_r2': r2,
            'mse': mse,
            'mae': mae,
            'rmse': rmse,
            'predictions': y_pred
        }
        
        print(f"\n   📊 Performances CNN:")
        print(f"      - R² Score: {r2:.4f}")
        print(f"      - RMSE:     {rmse:.2f}")
        print(f"      - MAE:      {mae:.2f}")
        
        # Sauvegarder
        model.save('models/cnn_model.h5')
        print("   💾 Modèle sauvegardé: models/cnn_model.h5")
        
        return self
    
    def save_encodings(self):
        """Sauvegarde les encodings et configurations"""
        print("\n💾 Sauvegarde des configurations...")
        
        config = {
            'weather_main_map': self.weather_main_map,
            'weather_desc_map': self.weather_desc_map,
            'feature_columns': self.feature_columns
        }
        
        with open('models/encodings.pkl', 'wb') as f:
            pickle.dump(config, f)
        
        print("   ✓ Configurations sauvegardées: models/encodings.pkl")
    
    def compare_models(self):
        """Compare les performances de tous les modèles"""
        print("\n" + "="*70)
        print("📊 ÉTAPE 5: COMPARAISON DES MODÈLES")
        print("="*70)
        
        # Tableau comparatif
        print("\n┌─────────────────────────────┬──────────┬──────────┬──────────┬──────────┐")
        print("│ Modèle                      │ R² Score │   RMSE   │   MAE    │  Rank    │")
        print("├─────────────────────────────┼──────────┼──────────┼──────────┼──────────┤")
        
        # Trier par R² score
        sorted_models = sorted(self.results.items(), key=lambda x: x[1]['test_r2'], reverse=True)
        
        for rank, (name, metrics) in enumerate(sorted_models, 1):
            r2 = metrics['test_r2']
            rmse = metrics['rmse']
            mae = metrics['mae']
            
            star = " ⭐" if rank == 1 else ""
            
            print(f"│ {name:27} │ {r2:8.4f} │ {rmse:8.2f} │ {mae:8.2f} │    #{rank}{star:3} │")
        
        print("└─────────────────────────────┴──────────┴──────────┴──────────┴──────────┘")
        
        # Meilleur modèle
        best_model_name = sorted_models[0][0]
        best_r2 = sorted_models[0][1]['test_r2']
        
        print(f"\n🏆 MEILLEUR MODÈLE: {best_model_name}")
        print(f"   R² Score: {best_r2:.4f}")
        
        if best_r2 > 0.95:
            print("   Évaluation: ⭐⭐⭐⭐⭐ Excellent!")
        elif best_r2 > 0.90:
            print("   Évaluation: ⭐⭐⭐⭐ Très bon!")
        elif best_r2 > 0.85:
            print("   Évaluation: ⭐⭐⭐ Bon!")
        elif best_r2 > 0.75:
            print("   Évaluation: ⭐⭐ Acceptable")
        else:
            print("   Évaluation: ⭐ À améliorer")
        
        return self
    
    def create_visualizations(self):
        """Crée les visualisations"""
        print("\n" + "="*70)
        print("📈 ÉTAPE 6: CRÉATION DES VISUALISATIONS")
        print("="*70)
        
        fig = plt.figure(figsize=(20, 12))
        
        # 1. Comparaison R² Score
        ax1 = plt.subplot(2, 3, 1)
        models = list(self.results.keys())
        r2_scores = [self.results[m]['test_r2'] for m in models]
        colors = ['#00d4ff', '#7b2ff7', '#ff6b6b', '#4ecdc4', '#95e1d3']
        
        bars = ax1.bar(models, r2_scores, color=colors[:len(models)], alpha=0.7)
        ax1.set_ylabel('R² Score', fontsize=12, fontweight='bold')
        ax1.set_title('Comparaison R² Score', fontsize=14, fontweight='bold')
        ax1.set_ylim([0, 1])
        ax1.grid(axis='y', alpha=0.3)
        
        # Ajouter valeurs sur les barres
        for bar, score in zip(bars, r2_scores):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                    f'{score:.4f}', ha='center', va='bottom', fontweight='bold')
        
        plt.xticks(rotation=45, ha='right')
        
        # 2. Comparaison RMSE
        ax2 = plt.subplot(2, 3, 2)
        rmse_scores = [self.results[m]['rmse'] for m in models]
        
        bars = ax2.bar(models, rmse_scores, color=colors[:len(models)], alpha=0.7)
        ax2.set_ylabel('RMSE', fontsize=12, fontweight='bold')
        ax2.set_title('Root Mean Square Error (Lower is Better)', fontsize=14, fontweight='bold')
        ax2.grid(axis='y', alpha=0.3)
        
        for bar, score in zip(bars, rmse_scores):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height,
                    f'{score:.0f}', ha='center', va='bottom', fontweight='bold')
        
        plt.xticks(rotation=45, ha='right')
        
        # 3. Actual vs Predicted (meilleur modèle)
        ax3 = plt.subplot(2, 3, 3)
        best_model = max(self.results.items(), key=lambda x: x[1]['test_r2'])
        
        if 'LSTM' in best_model[0] or 'CNN' in best_model[0]:
            # Pour LSTM/CNN, utiliser les prédictions spéciales
            y_test_plot = best_model[1]['predictions'].flatten()
            y_actual = self.prepare_sequences_lstm()[3]
        else:
            y_test_plot = best_model[1]['predictions']
            y_actual = self.y_test
        
        ax3.scatter(y_actual, y_test_plot, alpha=0.5, color='#00d4ff', s=20)
        ax3.plot([y_actual.min(), y_actual.max()], [y_actual.min(), y_actual.max()],
                'r--', lw=2, label='Perfect Prediction')
        ax3.set_xlabel('Actual Traffic Volume', fontsize=12, fontweight='bold')
        ax3.set_ylabel('Predicted Traffic Volume', fontsize=12, fontweight='bold')
        ax3.set_title(f'Actual vs Predicted - {best_model[0]}', fontsize=14, fontweight='bold')
        ax3.legend()
        ax3.grid(alpha=0.3)
        
        # 4. Distribution des erreurs
        ax4 = plt.subplot(2, 3, 4)
        residuals = y_actual - y_test_plot
        ax4.hist(residuals, bins=50, color='#7b2ff7', alpha=0.7, edgecolor='black')
        ax4.axvline(x=0, color='red', linestyle='--', linewidth=2)
        ax4.set_xlabel('Residuals', fontsize=12, fontweight='bold')
        ax4.set_ylabel('Frequency', fontsize=12, fontweight='bold')
        ax4.set_title('Distribution des Erreurs', fontsize=14, fontweight='bold')
        ax4.grid(alpha=0.3)
        
        # 5. MAE Comparison
        ax5 = plt.subplot(2, 3, 5)
        mae_scores = [self.results[m]['mae'] for m in models]
        
        bars = ax5.bar(models, mae_scores, color=colors[:len(models)], alpha=0.7)
        ax5.set_ylabel('MAE', fontsize=12, fontweight='bold')
        ax5.set_title('Mean Absolute Error', fontsize=14, fontweight='bold')
        ax5.grid(axis='y', alpha=0.3)
        
        for bar, score in zip(bars, mae_scores):
            height = bar.get_height()
            ax5.text(bar.get_x() + bar.get_width()/2., height,
                    f'{score:.0f}', ha='center', va='bottom', fontweight='bold')
        
        plt.xticks(rotation=45, ha='right')
        
        # 6. Training History (si LSTM/CNN disponible)
        ax6 = plt.subplot(2, 3, 6)
        
        if 'LSTM' in self.results and 'history' in self.results['LSTM']:
            history = self.results['LSTM']['history']
            ax6.plot(history['loss'], label='Train Loss', color='blue', linewidth=2)
            ax6.plot(history['val_loss'], label='Val Loss', color='red', linewidth=2)
            ax6.set_xlabel('Epoch', fontsize=12, fontweight='bold')
            ax6.set_ylabel('Loss', fontsize=12, fontweight='bold')
            ax6.set_title('LSTM Training History', fontsize=14, fontweight='bold')
            ax6.legend()
            ax6.grid(alpha=0.3)
        else:
            ax6.text(0.5, 0.5, 'Deep Learning\nTraining History\nNot Available',
                    ha='center', va='center', fontsize=14, transform=ax6.transAxes)
            ax6.axis('off')
        
        plt.tight_layout()
        plt.savefig('results/model_comparison.png', dpi=300, bbox_inches='tight')
        print("   ✓ Graphiques sauvegardés: results/model_comparison.png")
        
        return self


def main():
    """Fonction principale"""
    print("\n" + "="*70)
    print("🚀 ENTRAÎNEMENT COMPLET - SMART TRAFFIC PREDICTION")
    print("="*70)
    print(f"📅 Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Initialiser
    trainer = TrafficModelTrainer('traffic_dataset.csv')
    
    try:
        # Pipeline complet
        (trainer
         .load_and_preprocess_data()
         .train_classical_models()
         .train_lstm_model(epochs=50)
         .train_cnn_model(epochs=50)
         .save_encodings()
         .compare_models()
         .create_visualizations())
        
        # Résumé final
        print("\n" + "="*70)
        print("✅ ENTRAÎNEMENT TERMINÉ AVEC SUCCÈS!")
        print("="*70)
        
        print("\n📁 Fichiers générés:")
        print("   Modèles ML Classiques:")
        print("      - models/GradientBoostingRegressor.pkl")
        print("      - models/RandomForestRegressor.pkl")
        print("      - models/LinearRegression.pkl")
        
        if TENSORFLOW_AVAILABLE:
            print("   Modèles Deep Learning:")
            print("      - models/lstm_model.h5")
            print("      - models/lstm_scaler.pkl")
            print("      - models/cnn_model.h5")
        
        print("   Configurations:")
        print("      - models/encodings.pkl")
        
        print("   Visualisations:")
        print("      - results/model_comparison.png")
        
        print("\n💡 Utilisation:")
        print("   Les modèles sont maintenant disponibles dans votre application Flask!")
        print("   Lancez: python app.py")
        
    except FileNotFoundError:
        print("\n❌ Erreur: traffic_dataset.csv non trouvé!")
        print("   Exécutez d'abord: python create_dataset.py")
    except Exception as e:
        print(f"\n❌ Erreur pendant l'entraînement: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()