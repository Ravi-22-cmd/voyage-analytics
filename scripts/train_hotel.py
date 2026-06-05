import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib
import json
import os

os.makedirs('models', exist_ok=True)
os.makedirs('metrics', exist_ok=True)

df = pd.read_csv('data/processed/hotels_processed.csv')

le_place  = LabelEncoder()
le_hotel  = LabelEncoder()
le_gender = LabelEncoder()
le_comp   = LabelEncoder()

df['place_enc']  = le_place.fit_transform(df['place'])
df['hotel_enc']  = le_hotel.fit_transform(df['name_x'])
df['gender_enc'] = le_gender.fit_transform(df['gender'])
df['comp_enc']   = le_comp.fit_transform(df['company'])

X = df[['place_enc', 'days', 'price', 'gender_enc', 'age', 'comp_enc']]
y = df['hotel_enc']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

acc = accuracy_score(y_test, model.predict(X_test))
metrics = {'accuracy': round(acc, 4)}

joblib.dump(model, 'models/hotel_model.pkl')
with open('metrics/hotel_metrics.json', 'w') as f:
    json.dump(metrics, f)

print(f"Hotel model trained! Accuracy: {acc:.4f}")