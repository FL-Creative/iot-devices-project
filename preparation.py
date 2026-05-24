import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
df=pd.read_csv("data/processed/cleaned.csv")
print(df.columns.tolist())
X = df.drop('48', axis=1)
y = df['48']
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
print("Training set:", X_train.shape)
print("Testing set:", X_test.shape)
joblib.dump(scaler, "models/scaler.pkl")
print("Preparation complete!")