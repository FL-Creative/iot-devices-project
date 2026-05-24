import pandas as pd
import joblib
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
df=pd.read_csv("data/processed/cleaned.csv")
X=df.drop('48',axis=1)
y=df['48']
scaler = joblib.load("models/scaler.pkl")
X_scaled = scaler.transform(X)
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
model = joblib.load("models/random_forest.pkl")
predictions = model.predict(X_test)
print(classification_report(y_test, predictions))