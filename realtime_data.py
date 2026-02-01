"""
Système de données de trafic en temps réel
Options: Simulation, API externes, ou capteurs réels
"""

import random
import time
from datetime import datetime
import json
import requests

# ============================================
# OPTION 1: SIMULATEUR DE DONNÉES (Recommandé pour démo)
# ============================================

class TrafficSimulator:
    """
    Simule des données de trafic réalistes en temps réel
    """
    
    def __init__(self):
        self.zones = [
            {"name": "Centre-Ville", "lat": 33.5731, "lng": -7.5898, "base_traffic": 3500},
            {"name": "Ain Diab", "lat": 33.5931, "lng": -7.6098, "base_traffic": 3000},
            {"name": "Maarif", "lat": 33.5531, "lng": -7.5698, "base_traffic": 3200},
            {"name": "Anfa", "lat": 33.5831, "lng": -7.6298, "base_traffic": 2800},
            {"name": "Hay Hassani", "lat": 33.5431, "lng": -7.5998, "base_traffic": 2500},
            {"name": "Sidi Moumen", "lat": 33.5631, "lng": -7.5598, "base_traffic": 2200},
            {"name": "Bernoussi", "lat": 33.6131, "lng": -7.5398, "base_traffic": 2000},
            {"name": "Ain Sebaa", "lat": 33.6231, "lng": -7.5298, "base_traffic": 2400}
        ]
        
    def get_hour_factor(self, hour):
        """Facteur multiplicateur selon l'heure"""
        # Heures de pointe matin (7-9h)
        if 7 <= hour <= 9:
            return 1.8
        # Heures de pointe soir (17-19h)
        elif 17 <= hour <= 19:
            return 2.0
        # Midi (12-14h)
        elif 12 <= hour <= 14:
            return 1.3
        # Nuit (0-5h)
        elif 0 <= hour <= 5:
            return 0.3
        # Autres heures
        else:
            return 1.0
    
    def get_day_factor(self, day_of_week):
        """Facteur selon le jour de la semaine"""
        # Weekend (5=Samedi, 6=Dimanche)
        if day_of_week >= 5:
            return 0.6
        # Vendredi
        elif day_of_week == 4:
            return 0.8
        # Jours de semaine
        else:
            return 1.0
    
    def get_weather_factor(self, weather_condition):
        """Impact de la météo sur le trafic"""
        weather_impacts = {
            "Clear": 1.0,
            "Clouds": 0.95,
            "Rain": 0.7,
            "Heavy Rain": 0.5,
            "Fog": 0.6,
            "Snow": 0.4
        }
        return weather_impacts.get(weather_condition, 1.0)
    
    def generate_realtime_data(self):
        """Génère des données de trafic en temps réel"""
        now = datetime.now()
        hour = now.hour
        day_of_week = now.weekday()
        
        # Simuler météo aléatoire
        weather_conditions = ["Clear", "Clouds", "Rain"]
        weather_weights = [0.6, 0.3, 0.1]  # 60% ensoleillé, 30% nuageux, 10% pluie
        current_weather = random.choices(weather_conditions, weights=weather_weights)[0]
        
        traffic_data = []
        
        for zone in self.zones:
            # Calculer le trafic
            base = zone["base_traffic"]
            hour_factor = self.get_hour_factor(hour)
            day_factor = self.get_day_factor(day_of_week)
            weather_factor = self.get_weather_factor(current_weather)
            
            # Ajouter variation aléatoire (-15% à +15%)
            random_factor = random.uniform(0.85, 1.15)
            
            # Calculer volume final
            volume = int(base * hour_factor * day_factor * weather_factor * random_factor)
            
            # Déterminer niveau
            if volume < 2000:
                level = "low"
                color = "green"
            elif volume < 4000:
                level = "medium"
                color = "orange"
            else:
                level = "high"
                color = "red"
            
            # Calculer vitesse moyenne (inverse du volume)
            avg_speed = max(20, 80 - (volume / 100))
            
            traffic_data.append({
                "zone": zone["name"],
                "lat": zone["lat"],
                "lng": zone["lng"],
                "volume": volume,
                "level": level,
                "color": color,
                "avg_speed": round(avg_speed, 1),
                "weather": current_weather,
                "timestamp": now.isoformat(),
                "hour": hour,
                "incidents": random.randint(0, 2) if level == "high" else 0
            })
        
        return traffic_data


# ============================================
# OPTION 2: API MÉTÉO RÉELLE (OpenWeatherMap)
# ============================================

class RealWeatherData:
    """
    Récupère des données météo réelles via OpenWeatherMap API
    """
    
    def __init__(self, api_key=None):
        # GRATUIT: Inscrivez-vous sur https://openweathermap.org/api
        self.api_key = api_key or "469f09cb56f3e6580f5418a894668235"
        self.base_url = "http://api.openweathermap.org/data/2.5/weather"
    
    def get_weather(self, city="Casablanca"):
        """Récupère la météo actuelle"""
        try:
            params = {
                "q": city,
                "appid": self.api_key,
                "units": "metric"  # Celsius
            }
            
            response = requests.get(self.base_url, params=params, timeout=5)
            data = response.json()
            
            if response.status_code == 200:
                return {
                    "temp": data["main"]["temp"] + 273.15,  # Convertir en Kelvin
                    "weather_main": data["weather"][0]["main"],
                    "weather_description": data["weather"][0]["description"],
                    "clouds": data["clouds"]["all"],
                    "rain": data.get("rain", {}).get("1h", 0),
                    "timestamp": datetime.now().isoformat()
                }
            else:
                print(f"Erreur API météo: {response.status_code}")
                return None
                
        except Exception as e:
            print(f"Erreur récupération météo: {e}")
            return None


# ============================================
# OPTION 3: WEBSOCKET POUR PUSH TEMPS RÉEL
# ============================================

# À ajouter dans requirements.txt: flask-socketio

"""
from flask_socketio import SocketIO, emit

# Dans app.py
socketio = SocketIO(app, cors_allowed_origins="*")

@socketio.on('connect')
def handle_connect():
    print('Client connecté')
    emit('connection_response', {'status': 'connected'})

@socketio.on('request_traffic_update')
def handle_traffic_request():
    simulator = TrafficSimulator()
    data = simulator.generate_realtime_data()
    emit('traffic_update', data)

# Boucle d'envoi automatique
import threading

def send_updates():
    while True:
        simulator = TrafficSimulator()
        data = simulator.generate_realtime_data()
        socketio.emit('traffic_update', data, broadcast=True)
        time.sleep(30)  # Toutes les 30 secondes

# Démarrer thread
threading.Thread(target=send_updates, daemon=True).start()

# Lancer avec
if __name__ == '__main__':
    socketio.run(app, debug=True)
"""


# ============================================
# OPTION 4: INTEGRATION GOOGLE MAPS API
# ============================================

class GoogleTrafficData:
    """
    Récupère les données de trafic Google Maps
    Nécessite: Google Maps Platform API Key (payant après quota gratuit)
    """
    
    def __init__(self, api_key=None):
        self.api_key = api_key or "6daebbacdf714d98aae7694ba1d51aba"
        self.base_url = "https://maps.googleapis.com/maps/api/directions/json"
    
    def get_traffic_between_points(self, origin, destination):
        """
        Récupère le temps de trajet avec trafic actuel
        """
        try:
            params = {
                "origin": origin,
                "destination": destination,
                "departure_time": "now",
                "traffic_model": "best_guess",
                "key": self.api_key
            }
            
            response = requests.get(self.base_url, params=params, timeout=5)
            data = response.json()
            
            if data["status"] == "OK":
                route = data["routes"][0]["legs"][0]
                return {
                    "distance": route["distance"]["value"],  # mètres
                    "duration": route["duration"]["value"],  # secondes
                    "duration_in_traffic": route.get("duration_in_traffic", {}).get("value"),
                    "traffic_delay": route.get("duration_in_traffic", {}).get("value", 0) - route["duration"]["value"]
                }
            else:
                print(f"Erreur Google API: {data['status']}")
                return None
                
        except Exception as e:
            print(f"Erreur Google Maps: {e}")
            return None


# ============================================
# OPTION 5: SIMULATION AVEC ÉVÉNEMENTS
# ============================================

class AdvancedTrafficSimulator(TrafficSimulator):
    """
    Simulateur avancé avec événements aléatoires
    """
    
    def __init__(self):
        super().__init__()
        self.active_incidents = []
    
    def generate_random_incident(self):
        """Génère un incident aléatoire"""
        if random.random() < 0.1:  # 10% de chance
            incident_types = [
                "Accident",
                "Travaux",
                "Manifestation",
                "Panne de véhicule",
                "Contrôle de police"
            ]
            
            zone = random.choice(self.zones)
            
            return {
                "type": random.choice(incident_types),
                "zone": zone["name"],
                "lat": zone["lat"],
                "lng": zone["lng"],
                "severity": random.choice(["low", "medium", "high"]),
                "timestamp": datetime.now().isoformat(),
                "duration": random.randint(15, 120)  # minutes
            }
        return None
    
    def generate_realtime_data_with_incidents(self):
        """Génère données avec incidents"""
        data = self.generate_realtime_data()
        
        # Ajouter incident si généré
        incident = self.generate_random_incident()
        if incident:
            # Augmenter le trafic dans la zone concernée
            for zone_data in data:
                if zone_data["zone"] == incident["zone"]:
                    zone_data["volume"] = int(zone_data["volume"] * 1.5)
                    zone_data["level"] = "high"
                    zone_data["incident"] = incident
        
        return data


# ============================================
# FONCTION PRINCIPALE D'EXPORT
# ============================================

def get_realtime_traffic_data(mode="simulator"):
    """
    Récupère les données de trafic en temps réel
    
    Args:
        mode: "simulator", "weather_api", "google_api", "advanced"
    
    Returns:
        Liste de données de trafic
    """
    
    if mode == "simulator":
        simulator = TrafficSimulator()
        return simulator.generate_realtime_data()
    
    elif mode == "advanced":
        simulator = AdvancedTrafficSimulator()
        return simulator.generate_realtime_data_with_incidents()
    
    elif mode == "weather_api":
        # Combiner simulateur + météo réelle
        simulator = TrafficSimulator()
        weather_api = RealWeatherData()
        
        data = simulator.generate_realtime_data()
        weather = weather_api.get_weather("Casablanca")
        
        if weather:
            for zone_data in data:
                zone_data["real_weather"] = weather
        
        return data
    
    else:
        # Par défaut: simulateur
        simulator = TrafficSimulator()
        return simulator.generate_realtime_data()


# ============================================
# SCRIPT DE TEST
# ============================================

if __name__ == "__main__":
    print("=" * 60)
    print("TEST DONNÉES EN TEMPS RÉEL")
    print("=" * 60)
    
    # Test simulateur basique
    print("\n🚗 Test Simulateur:")
    data = get_realtime_traffic_data(mode="simulator")
    
    for zone in data:
        print(f"\n📍 {zone['zone']}")
        print(f"   Volume: {zone['volume']} véhicules")
        print(f"   Niveau: {zone['level']}")
        print(f"   Vitesse: {zone['avg_speed']} km/h")
        print(f"   Météo: {zone['weather']}")
    
    # Test simulateur avancé
    print("\n" + "=" * 60)
    print("🚨 Test Simulateur Avancé (avec incidents):")
    data_advanced = get_realtime_traffic_data(mode="advanced")
    
    for zone in data_advanced:
        if "incident" in zone:
            print(f"\n⚠️  INCIDENT DÉTECTÉ:")
            print(f"   Zone: {zone['incident']['zone']}")
            print(f"   Type: {zone['incident']['type']}")
            print(f"   Sévérité: {zone['incident']['severity']}")
    
    print("\n✅ Tests terminés!")
    print("\n💡 Intégration dans app.py:")
    print("   from realtime_data import get_realtime_traffic_data")
    print("   data = get_realtime_traffic_data(mode='advanced')")