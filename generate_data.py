# Save as generate_data.py
import pandas as pd
import numpy as np

# Generate synthetic data for weather forecasting
np.random.seed(0)

dates = pd.date_range(start="2020-01-01", periods=1000, freq="H")
temperature = np.random.uniform(15, 35, size=1000)  # Temperature in Celsius
humidity = np.random.uniform(40, 80, size=1000)  # Humidity in percentage
pressure = np.random.uniform(980, 1020, size=1000)  # Pressure in hPa
wind_speed = np.random.uniform(0, 20, size=1000)  # Wind speed in km/h

# Simulating weather conditions
weather_conditions = np.random.choice(["Sunny", "Rainy", "Cloudy", "Windy"], size=1000)

# Create a DataFrame
data = pd.DataFrame({
    'Date': dates,
    'Temperature': temperature,
    'Humidity': humidity,
    'Pressure': pressure,
    'Wind Speed': wind_speed,
    'Weather Condition': weather_conditions
})

# Save to CSV
data.to_csv("weather_dataset.csv", index=False)

print("Synthetic weather dataset created and saved as weather_dataset.csv.")
