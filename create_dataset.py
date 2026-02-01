import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

# Set random seed for reproducibility
np.random.seed(42)
random.seed(42)

# Define parameters
num_samples = 5000  # Number of data points

# Weather conditions
weather_conditions = {
    'Clear': ['sky is clear'],
    'Clouds': ['few clouds', 'scattered clouds', 'broken clouds', 'overcast clouds'],
    'Rain': ['light rain', 'moderate rain', 'heavy intensity rain', 'light intensity drizzle'],
    'Snow': ['light snow', 'snow', 'heavy snow'],
    'Mist': ['mist', 'fog'],
    'Drizzle': ['light intensity drizzle', 'drizzle'],
    'Thunderstorm': ['thunderstorm', 'thunderstorm with rain']
}

# Generate data
data = []

# Start date: January 1, 2012
start_date = datetime(2012, 1, 1, 0, 0, 0)

print("Generating traffic dataset...")

for i in range(num_samples):
    # Generate datetime (hourly intervals)
    current_date = start_date + timedelta(hours=i)
    
    # Extract time features
    hour = current_date.hour
    day_of_week = current_date.weekday()
    month = current_date.month
    
    # Holiday indicator (simplified - just weekends for this example)
    holiday = '-' if day_of_week < 5 else 'Weekend'
    
    # Temperature (Kelvin) - varies by season and time of day
    base_temp = 280 + 15 * np.sin(2 * np.pi * month / 12)  # Seasonal variation
    temp = base_temp + np.random.normal(0, 5) - 2 * np.sin(2 * np.pi * hour / 24)  # Daily variation
    
    # Weather main (probabilities vary by season)
    if month in [12, 1, 2]:  # Winter
        weather_main = random.choices(
            ['Clear', 'Clouds', 'Rain', 'Snow', 'Mist'],
            weights=[0.2, 0.3, 0.2, 0.2, 0.1]
        )[0]
    elif month in [3, 4, 5]:  # Spring
        weather_main = random.choices(
            ['Clear', 'Clouds', 'Rain', 'Mist'],
            weights=[0.3, 0.3, 0.3, 0.1]
        )[0]
    elif month in [6, 7, 8]:  # Summer
        weather_main = random.choices(
            ['Clear', 'Clouds', 'Rain', 'Thunderstorm'],
            weights=[0.5, 0.3, 0.15, 0.05]
        )[0]
    else:  # Fall
        weather_main = random.choices(
            ['Clear', 'Clouds', 'Rain', 'Mist'],
            weights=[0.3, 0.4, 0.2, 0.1]
        )[0]
    
    # Weather description based on main condition
    weather_description = random.choice(weather_conditions[weather_main])
    
    # Rain, snow, clouds based on weather
    if weather_main == 'Rain':
        rain_1h = np.random.uniform(0.5, 15)
        snow_1h = 0
        clouds_all = np.random.randint(60, 100)
    elif weather_main == 'Snow':
        rain_1h = 0
        snow_1h = np.random.uniform(0.5, 10)
        clouds_all = np.random.randint(70, 100)
    elif weather_main == 'Clouds':
        rain_1h = 0
        snow_1h = 0
        clouds_all = np.random.randint(40, 100)
    elif weather_main == 'Clear':
        rain_1h = 0
        snow_1h = 0
        clouds_all = np.random.randint(0, 30)
    else:  # Mist, Drizzle, Thunderstorm
        rain_1h = np.random.uniform(0, 5)
        snow_1h = 0
        clouds_all = np.random.randint(50, 90)
    
    # Traffic volume calculation (based on multiple factors)
    # Base traffic
    base_traffic = 3000
    
    # Rush hour effect (7-9 AM and 5-7 PM)
    if hour in [7, 8, 17, 18]:
        rush_hour_boost = 2500
    elif hour in [6, 9, 16, 19]:
        rush_hour_boost = 1500
    else:
        rush_hour_boost = 0
    
    # Weekday vs weekend
    if day_of_week < 5:  # Weekday
        weekday_factor = 1.2
    else:  # Weekend
        weekday_factor = 0.7
    
    # Weather impact (bad weather reduces traffic)
    if weather_main in ['Rain', 'Snow']:
        weather_factor = 0.85
    elif weather_main == 'Thunderstorm':
        weather_factor = 0.7
    else:
        weather_factor = 1.0
    
    # Night time (low traffic)
    if hour >= 23 or hour <= 5:
        night_factor = 0.3
    else:
        night_factor = 1.0
    
    # Calculate final traffic volume
    traffic_volume = (base_traffic + rush_hour_boost) * weekday_factor * weather_factor * night_factor
    traffic_volume = max(0, traffic_volume + np.random.normal(0, 300))  # Add noise
    
    # Create data row
    row = {
        'holiday': holiday,
        'temp': round(temp, 2),
        'rain_1h': round(rain_1h, 2),
        'snow_1h': round(snow_1h, 2),
        'clouds_all': int(clouds_all),
        'weather_main': weather_main,
        'weather_description': weather_description,
        'date_time': current_date.strftime('%Y-%m-%d %H:%M:%S'),
        'traffic_volume': int(traffic_volume)
    }
    
    data.append(row)
    
    # Progress indicator
    if (i + 1) % 500 == 0:
        print(f"Generated {i + 1}/{num_samples} samples...")

# Create DataFrame
df = pd.DataFrame(data)

# Save to CSV
filename = 'traffic_dataset.csv'
df.to_csv(filename, index=False)

print(f"\n✅ Dataset created successfully!")
print(f"📁 Saved as: {filename}")
print(f"📊 Total samples: {len(df)}")
print(f"\n📈 Dataset Statistics:")
print(df.describe())
print(f"\n🌤️ Weather Distribution:")
print(df['weather_main'].value_counts())
print(f"\n📊 Sample data (first 5 rows):")
print(df.head())
print(f"\n💡 You can now upload this file to your Flask application!")
print(f"   File location: {filename}")