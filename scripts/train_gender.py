import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib
import json
import os

os.makedirs('models', exist_ok=True)
os.makedirs('metrics', exist_ok=True)

df = pd.read_csv('data/processed/users_processed.csv')

le_company = LabelEncoder()
le_letter  = LabelEncoder()
le_fname   = LabelEncoder()

df['company_enc']  = le_company.fit_transform(df['company'])
df['first_name']   = df['name'].str.split().str[0]
df['name_length']  = df['name'].str.len()
df['fname_length'] = df['first_name'].str.len()
df['lname_length'] = df['name'].str.split().str[-1].str.len()
df['last_letter']  = df['first_name'].str[-1].str.lower()
df['letter_enc']   = le_letter.fit_transform(df['last_letter'])
df['fname_enc']    = le_fname.fit_transform(df['first_name'])

X = df[['age', 'company_enc', 'name_length', 'fname_length', 'lname_length', 'letter_enc', 'fname_enc']]
y = df['gender']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = GradientBoostingClassifier(n_estimators=200, learning_rate=0.1, max_depth=4, random_state=42)
model.fit(X_train, y_train)

acc = accuracy_score(y_test, model.predict(X_test))
metrics = {'accuracy': round(acc, 4)}

joblib.dump(model, 'models/gender_model.pkl')
with open('metrics/gender_metrics.json', 'w') as f:
    json.dump(metrics, f)

print(f"Gender model trained! Accuracy: {acc:.4f}")