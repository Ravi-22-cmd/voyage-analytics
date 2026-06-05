import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

def load_data(path):
    df = pd.read_csv(path)
    return df

def preprocess_flights(df):
    # Date se features nikalo
    df['date'] = pd.to_datetime(df['date'])
    df['month'] = df['date'].dt.month
    df['dayofweek'] = df['date'].dt.dayofweek

    # Drop karo jo kaam ke nahi
    df = df.drop(columns=['travelCode', 'userCode', 'date', 'route'], errors='ignore')

    # Label Encoding — text ko number mein badlo
    le = LabelEncoder()
    for col in ['from', 'to', 'flightType', 'agency']:
        df[col] = le.fit_transform(df[col])

    # Features aur Target alag karo
    X = df.drop(columns=['price'])
    y = df['price']

    # Train/Test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print(f"Train size: {X_train.shape}, Test size: {X_test.shape}")
    return X_train, X_test, y_train, y_test