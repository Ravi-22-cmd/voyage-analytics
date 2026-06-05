import pandas as pd
import os

os.makedirs('data/processed', exist_ok=True)

# Flights
flights = pd.read_csv('flights.csv')
flights['date'] = pd.to_datetime(flights['date'])
flights['month'] = flights['date'].dt.month
flights['dayofweek'] = flights['date'].dt.dayofweek
flights = flights.drop(columns=['date'])
flights.to_csv('data/processed/flights_processed.csv', index=False)
print(f"Flights processed: {flights.shape}")

# Hotels + Users merge
hotels = pd.read_csv('hotels.csv')
users = pd.read_csv('users.csv')
merged = hotels.merge(users, left_on='userCode', right_on='code', how='left').dropna()
merged.to_csv('data/processed/hotels_processed.csv', index=False)
print(f"Hotels processed: {merged.shape}")

# Users
users_clean = users[users['gender'] != 'none'].copy()
users_clean.to_csv('data/processed/users_processed.csv', index=False)
print(f"Users processed: {users_clean.shape}")

print("Preprocessing complete!")