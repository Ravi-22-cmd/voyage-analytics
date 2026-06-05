from flask import Flask, request, jsonify, render_template
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
import os

app = Flask(__name__)

# Model load karo
model = joblib.load(r'D:\voyage-analytics\models\flight_price_model.pkl')

# Same encoders jo training mein use kiye
df_ref = pd.read_csv(r'D:\voyage-analytics\flights.csv')

le_from = LabelEncoder().fit(df_ref['from'])
le_to = LabelEncoder().fit(df_ref['to'])
le_type = LabelEncoder().fit(df_ref['flightType'])
le_agency = LabelEncoder().fit(df_ref['agency'])

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        
        # Input encode karo
        from_enc = le_from.transform([data['from']])[0]
        to_enc = le_to.transform([data['to']])[0]
        type_enc = le_type.transform([data['flightType']])[0]
        agency_enc = le_agency.transform([data['agency']])[0]
        
        features = np.array([[
            from_enc,
            to_enc,
            type_enc,
            float(data['time']),
            float(data['distance']),
            agency_enc,
            int(data['month']),
            int(data['dayofweek'])
        ]])
        
        prediction = model.predict(features)[0]
        
        return jsonify({
            'status': 'success',
            'predicted_price': round(float(prediction), 2)
        })
    
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)})

if __name__ == '__main__':
    app.run(debug=True, port=5001)