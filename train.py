import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
df=pd.read_csv("data/processed/cleaned.csv")
X=df.drop('48', axis=1)
y=df['48']
scaler = joblib.load("models/scaler.pkl")
X_scaled = scaler.transform(X)
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
joblib.dump(model, "models/random_forest.pkl")
print("Model trained and saved!")