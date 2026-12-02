from flask import Flask, render_template, request
import requests
import joblib
import numpy as np
from datetime import datetime


app = Flask(__name__)
prediction_history = []


# Load ML models
temp_model = joblib.load('models/temp_model.pkl')
weather_model = joblib.load('models/weather_model.pkl')

# OpenWeatherMap API key
API_KEY = '2818604112b48f9337139d194c2dc578'

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        city = request.form['city']
        url = f'https://api.openweathermap.org/data/2.5/weather?q={city}&appid={API_KEY}&units=metric'
        response = requests.get(url)
        data = response.json()

        if data.get('cod') != 200:
            return f"City '{city}' not found."

        # Extract live weather data
        temperature = data['main']['temp']
        humidity = data['main']['humidity']
        pressure = data['main']['pressure']
        wind_speed = data['wind']['speed'] * 3.6  # convert m/s to km/h

        # Model input
        features = np.array([[temperature, humidity, pressure, wind_speed]])

        # Predictions
        temp_pred = temp_model.predict(features)[0]
        weather_pred = weather_model.predict(features)[0]
        weather_condition = ['Sunny', 'Rainy', 'Cloudy', 'Windy'][weather_pred]
        prediction_history.append({
    'city': city,
    'temperature': temperature,
    'humidity': humidity,
    'pressure': pressure,
    'wind_speed': round(wind_speed, 2),
    'prediction': weather_condition,
    'datetime': datetime.now().strftime("%Y-%m-%d %H:%M:%S")  # add current date & time

})


        return render_template('result.html',
                               city=city,
                               temperature=temperature,
                               humidity=humidity,
                               pressure=pressure,
                               wind_speed=round(wind_speed, 2),
                               temp_pred=temp_pred,
                               weather_condition=weather_condition)
    except Exception as e:
        return f"Error: {e}"

@app.route('/history')
def history():
    return render_template('history.html', history=prediction_history)

if __name__ == '__main__':
    app.run(debug=True)
