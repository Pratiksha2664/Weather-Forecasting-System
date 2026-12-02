import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import mean_absolute_error, accuracy_score
from sklearn.preprocessing import LabelEncoder
import joblib

# Check if the 'models' directory exists, if not, create it
model_dir = 'models'
if not os.path.exists(model_dir):
    os.makedirs(model_dir)

# Load the dataset
data = pd.read_csv("weather_dataset.csv")

# Preprocessing: Encoding the Weather Condition column
le = LabelEncoder()
data['Weather Condition'] = le.fit_transform(data['Weather Condition'])

# Features for prediction
X = data[['Temperature', 'Humidity', 'Pressure', 'Wind Speed']]
y_temp = data['Temperature']
y_weather = data['Weather Condition']

# Split data into training and test sets
X_train, X_test, y_train_temp, y_test_temp, y_train_weather, y_test_weather = train_test_split(
    X, y_temp, y_weather, test_size=0.2, random_state=42
)

# Train a RandomForest Regressor for temperature prediction
temp_model = RandomForestRegressor(n_estimators=100, random_state=42)
temp_model.fit(X_train, y_train_temp)

# Predict temperature and calculate error
y_pred_temp = temp_model.predict(X_test)
temp_error = mean_absolute_error(y_test_temp, y_pred_temp)
print(f"Temperature Prediction Error (MAE): {temp_error}")

# Train a RandomForest Classifier for weather condition prediction
weather_model = RandomForestClassifier(n_estimators=100, random_state=42)
weather_model.fit(X_train, y_train_weather)

# Predict weather condition and calculate accuracy
y_pred_weather = weather_model.predict(X_test)
weather_accuracy = accuracy_score(y_test_weather, y_pred_weather)
print(f"Weather Condition Prediction Accuracy: {weather_accuracy}")

# Save the models in the 'models' directory
joblib.dump(temp_model, os.path.join(model_dir, 'temp_model.pkl'))
joblib.dump(weather_model, os.path.join(model_dir, 'weather_model.pkl'))
