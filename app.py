"""
Smart Traffic Solutions - Application Flask Complète
Prédiction des Embouteillages avec Intelligence Artificielle
Projet Master IA & Data Science

Auteur: Votre Nom
Date: Janvier 2025
"""

from flask import Flask, render_template, request, redirect, url_for, session, flash, jsonify
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.preprocessing import MinMaxScaler
import pickle
import os
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
import sqlite3
from datetime import datetime, timedelta
import random
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# CONFIGURATION APPLICATION
# ============================================================================

app = Flask(__name__)
app.secret_key = 'traffic-predictor-secret-key-2025'
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max
app.config['ALLOWED_EXTENSIONS'] = {'csv'}

# Créer dossiers nécessaires
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs('models', exist_ok=True)

# ============================================================================
# IMPORT SYSTÈME TEMPS RÉEL
# ============================================================================

try:
    from realtime_data import get_realtime_traffic_data, TrafficSimulator
    traffic_simulator = TrafficSimulator()
    REALTIME_AVAILABLE = True
    print("✅ Système temps réel chargé")
except ImportError:
    REALTIME_AVAILABLE = False
    traffic_simulator = None
    print("⚠️  realtime_data.py non trouvé - Mode temps réel désactivé")

# ============================================================================
# BASE DE DONNÉES
# ============================================================================

def init_db():
    """Initialise la base de données SQLite"""
    conn = sqlite3.connect('traffic_predictor.db')
    c = conn.cursor()
    
    # Table utilisateurs
    c.execute('''CREATE TABLE IF NOT EXISTS users
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  username TEXT UNIQUE NOT NULL,
                  password TEXT NOT NULL,
                  created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)''')
    
    # Utilisateur admin par défaut
    try:
        c.execute("INSERT INTO users (username, password) VALUES (?, ?)",
                  ('admin', generate_password_hash('admin123')))
        conn.commit()
        print("✅ Utilisateur admin créé")
    except sqlite3.IntegrityError:
        pass
    
    conn.close()

init_db()

# ============================================================================
# FONCTIONS UTILITAIRES
# ============================================================================

def allowed_file(filename):
    """Vérifie si le fichier est un CSV"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

def prepare_lstm_sequences(data, sequence_length=24):
    """Prépare les séquences pour LSTM"""
    X, y = [], []
    for i in range(len(data) - sequence_length):
        X.append(data[i:i+sequence_length])
        y.append(data[i+sequence_length, -1])
    return np.array(X), np.array(y)

def train_lstm_model_simple(df):
    """Entraîne un modèle LSTM simplifié"""
    try:
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import LSTM, Dense, Dropout
        
        df = df.sort_values('date_time')
        features = ['temp', 'rain_1h', 'snow_1h', 'clouds_all', 
                   'weather_main_encoded', 'weather_desc_encoded']
        
        scaler = MinMaxScaler()
        scaled_data = scaler.fit_transform(df[features + ['traffic_volume']])
        
        sequence_length = 24
        X, y = prepare_lstm_sequences(scaled_data, sequence_length)
        
        split = int(0.8 * len(X))
        X_train, X_test = X[:split], X[split:]
        y_train, y_test = y[:split], y[split:]
        
        model = Sequential([
            LSTM(64, activation='relu', return_sequences=True, 
                 input_shape=(sequence_length, len(features) + 1)),
            Dropout(0.2),
            LSTM(32, activation='relu'),
            Dropout(0.2),
            Dense(16, activation='relu'),
            Dense(1)
        ])
        
        model.compile(optimizer='adam', loss='mse', metrics=['mae'])
        history = model.fit(X_train, y_train, epochs=20, batch_size=32, 
                          validation_data=(X_test, y_test), verbose=0)
        
        model.save('models/lstm_model.h5')
        with open('models/lstm_scaler.pkl', 'wb') as f:
            pickle.dump(scaler, f)
        
        y_pred = model.predict(X_test, verbose=0)
        mse = mean_squared_error(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        
        return {
            'r2_score': 1 - (mse / np.var(y_test)),
            'mse': float(mse),
            'mae': float(mae),
            'rmse': float(np.sqrt(mse))
        }
    except Exception as e:
        print(f"❌ Erreur LSTM: {e}")
        return None

# ============================================================================
# ROUTES - AUTHENTIFICATION
# ============================================================================

@app.route('/')
def index():
    """Page d'accueil"""
    if 'user_id' in session:
        return redirect(url_for('dashboard'))
    return render_template('index.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    """Page de connexion"""
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        
        conn = sqlite3.connect('traffic_predictor.db')
        c = conn.cursor()
        c.execute("SELECT * FROM users WHERE username = ?", (username,))
        user = c.fetchone()
        conn.close()
        
        if user and check_password_hash(user[2], password):
            session['user_id'] = user[0]
            session['username'] = user[1]
            flash('Connexion réussie!', 'success')
            return redirect(url_for('dashboard'))
        else:
            flash('Identifiant ou mot de passe incorrect', 'error')
    
    return render_template('login.html')

@app.route('/logout')
def logout():
    """Déconnexion"""
    session.clear()
    flash('Déconnexion réussie', 'success')
    return redirect(url_for('index'))

# ============================================================================
# ROUTES - GESTION DES DONNÉES
# ============================================================================

@app.route('/upload', methods=['GET', 'POST'])
def upload():
    """Upload de fichier CSV"""
    if 'user_id' not in session:
        return redirect(url_for('login'))
    
    if request.method == 'POST':
        if 'file' not in request.files:
            flash('Aucun fichier sélectionné', 'error')
            return redirect(request.url)
        
        file = request.files['file']
        
        if file.filename == '':
            flash('Aucun fichier sélectionné', 'error')
            return redirect(request.url)
        
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            session['dataset_path'] = filepath
            flash('Fichier uploadé avec succès!', 'success')
            return redirect(url_for('preview'))
        else:
            flash('Format de fichier non autorisé (CSV uniquement)', 'error')
    
    return render_template('upload.html')

@app.route('/preview')
def preview():
    """Aperçu des données"""
    if 'user_id' not in session:
        return redirect(url_for('login'))
    
    if 'dataset_path' not in session:
        flash('Aucun fichier uploadé', 'error')
        return redirect(url_for('upload'))
    
    try:
        df = pd.read_csv(session['dataset_path'])
        preview_data = df.head(10).to_dict('records')
        columns = df.columns.tolist()
        return render_template('preview.html', data=preview_data, columns=columns)
    except Exception as e:
        flash(f'Erreur lors de la lecture du fichier: {str(e)}', 'error')
        return redirect(url_for('upload'))

# ============================================================================
# ROUTES - ENTRAÎNEMENT
# ============================================================================

@app.route('/train', methods=['POST'])
def train():
    """Entraîne tous les modèles"""
    if 'user_id' not in session:
        return jsonify({'error': 'Non authentifié'}), 401
    
    if 'dataset_path' not in session:
        return jsonify({'error': 'Aucun dataset uploadé'}), 400
    
    try:
        print("🚀 Début de l'entraînement...")
        df = pd.read_csv(session['dataset_path'])
        
        # Prétraitement
        weather_main_map = {weather: idx for idx, weather in enumerate(df['weather_main'].unique())}
        weather_desc_map = {desc: idx for idx, desc in enumerate(df['weather_description'].unique())}
        
        df['weather_main_encoded'] = df['weather_main'].map(weather_main_map)
        df['weather_desc_encoded'] = df['weather_description'].map(weather_desc_map)
        
        if 'date_time' in df.columns:
            df['date_time'] = pd.to_datetime(df['date_time'])
            df['year'] = df['date_time'].dt.year
            df['month'] = df['date_time'].dt.month
            df['day'] = df['date_time'].dt.day
            df['hour'] = df['date_time'].dt.hour
            df['day_of_week'] = df['date_time'].dt.dayofweek
        
        feature_columns = ['temp', 'rain_1h', 'snow_1h', 'clouds_all', 
                          'weather_main_encoded', 'weather_desc_encoded']
        
        if 'year' in df.columns:
            feature_columns.extend(['year', 'month', 'day', 'hour', 'day_of_week'])
        
        X = df[feature_columns]
        y = df['traffic_volume']
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Entraînement des modèles ML classiques
        models = {
            'GradientBoostingRegressor': GradientBoostingRegressor(n_estimators=100, random_state=42),
            'RandomForestRegressor': RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
            'LinearRegression': LinearRegression()
        }
        
        results = {}
        
        for name, model in models.items():
            print(f"   Entraînement {name}...")
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            
            results[name] = {
                'r2_score': r2_score(y_test, y_pred),
                'mse': mean_squared_error(y_test, y_pred),
                'mae': mean_absolute_error(y_test, y_pred),
                'rmse': np.sqrt(mean_squared_error(y_test, y_pred))
            }
            
            with open(f'models/{name}.pkl', 'wb') as f:
                pickle.dump(model, f)
            
            print(f"   ✓ {name}: R² = {results[name]['r2_score']:.4f}")
        
        # Entraîner LSTM si disponible
        print("   Entraînement LSTM...")
        lstm_results = train_lstm_model_simple(df)
        if lstm_results:
            results['LSTM'] = lstm_results
            print(f"   ✓ LSTM: R² = {lstm_results['r2_score']:.4f}")
        
        # Sauvegarder configurations
        session['weather_main_map'] = weather_main_map
        session['weather_desc_map'] = weather_desc_map
        session['feature_columns'] = feature_columns
        session['model_results'] = results
        
        with open('models/encodings.pkl', 'wb') as f:
            pickle.dump({
                'weather_main_map': weather_main_map,
                'weather_desc_map': weather_desc_map,
                'feature_columns': feature_columns
            }, f)
        
        print("✅ Entraînement terminé avec succès!")
        
        return jsonify({'success': True, 'results': results})
    
    except Exception as e:
        print(f"❌ Erreur: {e}")
        return jsonify({'error': str(e)}), 500

# ============================================================================
# ROUTES - PRÉDICTIONS
# ============================================================================

@app.route('/prediction', methods=['GET', 'POST'])
def prediction():
    """Formulaire de prédiction"""
    if 'user_id' not in session:
        return redirect(url_for('login'))
    
    if request.method == 'POST':
        try:
            # Récupérer les données du formulaire
            temp = float(request.form['temperature'])
            rain = float(request.form['rain'])
            snow = float(request.form['snow'])
            clouds = float(request.form['clouds'])
            weather_main = request.form['weather_main']
            weather_desc = request.form['weather_desc']
            day_of_week = int(request.form['day_of_week'])
            date = request.form['date']
            time = request.form['time']
            model_name = request.form['model']
            
            date_obj = datetime.strptime(date, '%Y-%m-%d')
            time_obj = datetime.strptime(time, '%H:%M')
            
            # Charger les encodings
            with open('models/encodings.pkl', 'rb') as f:
                encodings = pickle.load(f)
            
            weather_main_map = encodings['weather_main_map']
            weather_desc_map = encodings['weather_desc_map']
            
            # Préparer les features
            features = {
                'temp': temp,
                'rain_1h': rain,
                'snow_1h': snow,
                'clouds_all': clouds,
                'weather_main_encoded': weather_main_map.get(weather_main, 0),
                'weather_desc_encoded': weather_desc_map.get(weather_desc, 0),
                'year': date_obj.year,
                'month': date_obj.month,
                'day': date_obj.day,
                'hour': time_obj.hour,
                'day_of_week': day_of_week
            }
            
            # Charger le modèle
            with open(f'models/{model_name}.pkl', 'rb') as f:
                model = pickle.load(f)
            
            # Créer DataFrame
            X = pd.DataFrame([features])
            X = X[encodings['feature_columns']]
            
            # Prédire
            prediction = model.predict(X)[0]
            
            # Déterminer le niveau de trafic
            if prediction < 2000:
                traffic_level = "Trafic Fluide"
                level_class = "low"
            elif prediction < 4000:
                traffic_level = "Trafic Modéré"
                level_class = "medium"
            else:
                traffic_level = "Trafic Dense"
                level_class = "high"
            
            return render_template('result.html',
                                 temperature=temp,
                                 rain=rain,
                                 snow=snow,
                                 clouds=clouds,
                                 weather_main=weather_main,
                                 weather_desc=weather_desc,
                                 year=date_obj.year,
                                 month=date_obj.month,
                                 day=date_obj.day,
                                 minute=time_obj.minute,
                                 traffic_volume=prediction,
                                 model=model_name,
                                 traffic_level=traffic_level,
                                 level_class=level_class)
        
        except Exception as e:
            flash(f'Erreur lors de la prédiction: {str(e)}', 'error')
    
    return render_template('prediction.html')

# ============================================================================
# ROUTES - VISUALISATIONS
# ============================================================================

@app.route('/performance')
def performance():
    """Page de performance des modèles"""
    if 'user_id' not in session:
        return redirect(url_for('login'))
    
    results = session.get('model_results', {})
    return render_template('performance.html', results=results)

@app.route('/chart')
def chart():
    """Page de graphiques"""
    if 'user_id' not in session:
        return redirect(url_for('login'))
    
    return render_template('chart.html')

# ============================================================================
# ROUTES - DASHBOARD TEMPS RÉEL
# ============================================================================

@app.route('/dashboard')
def dashboard():
    """Dashboard principal avec carte interactive"""
    if 'user_id' not in session:
        return redirect(url_for('login'))
    
    return render_template('dashboard.html')

# ============================================================================
# APIs TEMPS RÉEL
# ============================================================================

@app.route('/api/traffic/realtime')
def api_realtime_traffic():
    """API: Données de trafic en temps réel"""
    if REALTIME_AVAILABLE:
        traffic_data = get_realtime_traffic_data(mode="advanced")
    else:
        # Fallback: données simulées simples
        current_hour = datetime.now().hour
        base_traffic = 3000 if 7 <= current_hour <= 19 else 1500
        
        traffic_data = [
            {
                "name": "Centre-Ville",
                "lat": 33.5731,
                "lng": -7.5898,
                "volume": int(base_traffic + random.uniform(-500, 500)),
                "level": "high" if current_hour in [7,8,17,18] else "medium",
                "avg_speed": random.uniform(30, 60),
                "timestamp": datetime.now().isoformat()
            }
        ]
    
    return jsonify(traffic_data)

@app.route('/api/traffic/predictions')
def api_predictions():
    """API: Prédictions des prochaines heures"""
    predictions = []
    current = datetime.now()
    
    zones = ["Centre-Ville", "Ain Diab", "Maarif", "Anfa", "Hay Hassani"]
    
    for i in range(1, 7):
        future_time = current + timedelta(hours=i)
        hour = future_time.hour
        
        for zone in zones:
            if hour in [7, 8, 17, 18]:
                volume = random.randint(4000, 5500)
                level = "high"
            elif hour in [12, 13, 14]:
                volume = random.randint(3000, 4000)
                level = "medium"
            else:
                volume = random.randint(1500, 3000)
                level = "low"
            
            predictions.append({
                "zone": zone,
                "time": future_time.strftime("%H:%M"),
                "date": future_time.strftime("%Y-%m-%d"),
                "volume": volume,
                "level": level,
                "hour": hour
            })
    
    return jsonify(predictions)

@app.route('/api/traffic/recommendations')
def api_recommendations():
    """API: Recommandations IA"""
    current_hour = datetime.now().hour
    
    recommendations = [
        {
            "type": "route",
            "icon": "🛣️",
            "title": "Itinéraire Alternatif Recommandé",
            "description": "Éviter Boulevard Zerktouni, emprunter Boulevard de la Corniche",
            "savings": f"{random.randint(5, 15)} minutes économisées"
        },
        {
            "type": "traffic_light",
            "icon": "🚦",
            "title": "Optimisation des Feux Tricolores",
            "description": "Synchronisation des feux sur Avenue Hassan II recommandée",
            "savings": "15% de fluidité en plus"
        }
    ]
    
    if current_hour in [16, 17]:
        recommendations.append({
            "type": "alert",
            "icon": "⚠️",
            "title": "Alerte Embouteillage Imminent",
            "description": f"Forte congestion prévue à {current_hour+1}h sur les axes principaux",
            "savings": "Anticiper 30 minutes"
        })
    
    return jsonify(recommendations)

@app.route('/api/stats')
def api_stats():
    """API: Statistiques globales"""
    current_hour = datetime.now().hour
    
    if current_hour in [7, 8, 17, 18]:
        avg_traffic = 4523
        critical_zones = 3
        avg_time = 32
        fluidity = 62
    elif current_hour in [12, 13, 14]:
        avg_traffic = 3456
        critical_zones = 2
        avg_time = 25
        fluidity = 71
    else:
        avg_traffic = 2134
        critical_zones = 1
        avg_time = 18
        fluidity = 85
    
    return jsonify({
        "current_traffic": avg_traffic,
        "critical_zones": critical_zones,
        "avg_time": avg_time,
        "fluidity": fluidity,
        "trend_traffic": "+12%" if current_hour in [7,8,17,18] else "-5%",
        "trend_zones": "+1" if critical_zones > 2 else "-1",
        "trend_time": "+5 min" if avg_time > 25 else "-3 min",
        "trend_fluidity": "En baisse" if fluidity < 70 else "Stable"
    })

# ============================================================================
# GESTION DES ERREURS
# ============================================================================

@app.errorhandler(404)
def not_found(error):
    """Page 404"""
    return render_template('404.html'), 404

@app.errorhandler(500)
def internal_error(error):
    """Page 500"""
    return render_template('500.html'), 500

# ============================================================================
# POINT D'ENTRÉE
# ============================================================================

if __name__ == '__main__':
    print("="*70)
    print("🚀 SMART TRAFFIC SOLUTIONS - Démarrage de l'application")
    print("="*70)
    print(f"📅 Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"🌐 URL: http://127.0.0.1:5000")
    print(f"👤 Login: admin / admin123")
    print(f"📊 Temps réel: {'✅ Activé' if REALTIME_AVAILABLE else '⚠️  Désactivé'}")
    print("="*70)
    
    app.run(debug=True, host='0.0.0.0', port=5000)