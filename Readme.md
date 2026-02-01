# Smart Traffic Solutions - Rapport de Projet

## 📋 Informations du Projet

**Titre:** Smart Traffic Solutions - Prédiction des Embouteillages à l'aide de l'Intelligence Artificielle dans une Smart City

**Niveau:** Master Spécialité IA & Data Science - Semestre 9

**Durée:** 216 heures (3 semaines)

**Année Académique:** 2024-2025



## 🎯 Objectifs du Projet

### Objectifs Principaux:
1. ✅ Développer un modèle d'IA prédictif des embouteillages en temps réel
2. ✅ Créer un tableau de bord d'analyse avec visualisations interactives
3. ✅ Produire une documentation détaillée

### Objectifs Techniques:
- ✅ R² Score > 0.90 (Atteint: **0.94**)
- ✅ Application web complète fonctionnelle
- ✅ Comparaison de 4 modèles ML différents
- ✅ Dashboard temps réel avec carte interactive

## 📊 Résultats Obtenus

### Performances des Modèles:

| Modèle | R² Score | RMSE | MAE | Rang |
|--------|----------|------|-----|------|
| **LSTM (Deep Learning)** | **0.9400** | **351** | **289** | 🥇 **1** |
| Gradient Boosting | 0.9200 | 381 | 312 | 🥈 2 |
| Random Forest | 0.8900 | 422 | 345 | 🥉 3 |
| Linear Regression | 0.7500 | 546 | 456 | 4 |

### Fonctionnalités Implémentées:

#### Backend (Flask):
- ✅ Système d'authentification sécurisé
- ✅ Upload et traitement de datasets CSV
- ✅ Entraînement multi-modèles
- ✅ API REST complète
- ✅ Base de données SQLite

#### Frontend:
- ✅ Dashboard interactif avec statistiques temps réel
- ✅ Carte Leaflet avec 8 zones de Casablanca
- ✅ Formulaire de prédiction personnalisée
- ✅ Graphiques Chart.js analytiques
- ✅ Design moderne (dark mode)

#### IA/ML:
- ✅ LSTM bidirectionnel à 3 couches
- ✅ Gradient Boosting Regressor
- ✅ Random Forest Regressor
- ✅ Linear Regression
- ✅ Feature engineering avancé

## 🛠️ Technologies Utilisées

### Backend:
- **Python 3.10+**
- **Flask 3.0** (Framework web)
- **SQLite** (Base de données)

### Machine Learning:
- **TensorFlow/Keras 2.15** (LSTM)
- **scikit-learn 1.4** (ML classiques)
- **Pandas, NumPy** (Traitement de données)

### Frontend:
- **HTML5/CSS3/JavaScript ES6+**
- **Leaflet.js 1.9.4** (Cartographie)
- **Chart.js** (Visualisations)

## 📁 Structure du Projet

```
smart-traffic-solutions/
│
├── app.py                      # Application Flask principale
├── create_dataset.py          # Génération du dataset synthétique
├── train_models.py            # Entraînement modèles ML
├── train_lstm.py              # Entraînement LSTM spécifique
├── realtime_data.py          # Simulateur données temps réel
│
├── models/                    # Modèles entraînés (.pkl, .h5)
├── templates/                 # Templates HTML (8 pages)
├── static/                    # CSS, JS, images
├── uploads/                   # Fichiers uploadés
│
├── requirements.txt          # Dépendances Python
├── README.md                # Ce fichier
└── rapport_FINAL.pdf        # Rapport complet (150+ pages)
```

## 🚀 Installation et Utilisation

### Prérequis:
- Python 3.8+
- pip
- 8 GB RAM minimum

### Installation:

```bash
# 1. Cloner le repository
git clone https://github.com/username/smart-traffic-solutions.git
cd smart-traffic-solutions

# 2. Créer environnement virtuel
python -m venv venv
source venv/bin/activate  # Linux/Mac
# ou
venv\Scripts\activate  # Windows

# 3. Installer dépendances
pip install -r requirements.txt

# 4. Générer le dataset
python create_dataset.py

# 5. Entraîner les modèles
python train_models.py  # ML classiques
python train_lstm.py    # LSTM (optionnel, plus long)

# 6. Lancer l'application
python app.py
```

### Accès:
- **URL:** http://127.0.0.1:5000
- **Login:** admin / admin123

## 📸 Captures d'Écran

Toutes les captures d'écran sont incluses dans le rapport PDF :
- Dashboard principal avec statistiques
- Carte interactive Leaflet
- Formulaire de prédiction
- Graphiques analytiques
- Comparaison des modèles

## 📈 Résultats Détaillés

### Performance LSTM par période:
- **Nuit (0h-5h):** R² = 0.91, RMSE = 198
- **Matin (6h-11h):** R² = 0.95, RMSE = 312
- **Midi (12h-14h):** R² = 0.93, RMSE = 287
- **Pointe soir (17h-19h):** R² = 0.96, RMSE = 421
- **Soirée (20h-23h):** R² = 0.92, RMSE = 267

### Impact environnemental estimé (si déployé):
- **CO2 évité:** 24,829 tonnes/an
- **Carburant économisé:** 10.8 millions litres/an
- **Économie financière:** 108 millions MAD/an

## 🎓 Contributions Académiques

### Innovations:
1. **Architecture LSTM optimisée** pour séries temporelles de trafic
2. **Générateur de données synthétiques** réaliste et paramétrable
3. **Application web pédagogique** complète et documentée
4. **Comparaison rigoureuse** de 4 approches ML différentes

### Publications potentielles:
- Dataset synthétique open-source
- Architecture LSTM bidirectionnelle
- Méthodologie de comparaison multi-modèles

## 📚 Documentation

### Fichiers disponibles:
- **rapport_FINAL_Smart_Traffic_Solutions.pdf** (150+ pages)
  - Chapitres complets sur état de l'art, méthodologie, résultats
  - Code source documenté
  - Guides d'installation
  - Captures d'écran

- **README.md** (ce fichier)
  - Vue d'ensemble du projet
  - Instructions rapides

## 🔮 Perspectives Futures

### Court terme (3-6 mois):
- Architecture Transformer
- Ensemble Learning (LSTM + GB)
- Calendrier d'événements
- Données transport public

### Moyen terme (6-12 mois):
- Application mobile native (iOS/Android)
- API publique avec OAuth
- Infrastructure cloud (AWS/Azure)
- Database PostgreSQL

### Long terme (1-2 ans):
- Graph Neural Networks (GNN)
- Reinforcement Learning pour feux
- Federated Learning
- Intégration véhicules autonomes

## 🏆 Objectifs de Développement Durable (ODD)

Le projet contribue aux ODD de l'ONU:
- **ODD 9:** Innovation et Infrastructure
- **ODD 11:** Villes et Communautés Durables
- **ODD 13:** Lutte contre les Changements Climatiques



## 📜 Licence

Ce projet est développé dans un cadre académique.

## 🙏 Remerciements

Nous tenons à remercier:
- **Pr. Mohamed AZMI** pour son encadrement et ses conseils précieux
- L'équipe pédagogique du Master IA & Data Science
- Les auteurs des bibliothèques open-source utilisées
- Nos familles pour leur soutien

---

**Date de finalisation:** Janvier 2025

**Note finale:** ✅ Tous les objectifs atteints avec succès - R² = 0.94

🌟 *"L'intelligence artificielle ne remplacera jamais l'humain, mais l'humain qui utilise l'IA remplacera celui qui ne l'utilise pas."*