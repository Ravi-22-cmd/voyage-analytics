import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error
import joblib
import json
import os

os.makedirs('models', exist_ok=True)
os.makedirs('metrics', exist_ok=True)

df = pd.read_csv('data/processed/flights_processed.csv')

le_from   = LabelEncoder()
le_to     = LabelEncoder()
le_type   = LabelEncoder()
le_agency = LabelEncoder()

df['from']       = le_from.fit_transform(df['from'])
df['to']         = le_to.fit_transform(df['to'])
df['flightType'] = le_type.fit_transform(df['flightType'])
df['agency']     = le_agency.fit_transform(df['agency'])

X = df.drop(columns=['price', 'travelCode', 'userCode'])
y = df['price']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
metrics = {
    'r2': round(r2_score(y_test, y_pred), 4),
    'mae': round(mean_absolute_error(y_test, y_pred), 4)
}

joblib.dump(model, 'models/flight_price_model.pkl')
with open('metrics/flight_metrics.json', 'w') as f:
    json.dump(metrics, f)

print(f"Flight model trained! R2: {metrics['r2']}, MAE: {metrics['mae']}")