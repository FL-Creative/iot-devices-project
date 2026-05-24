import pandas as pd
from sklearn.preprocessing import LabelEncoder
df=pd.read_csv("data/raw/UNSW-NB15_1.csv", header=None)
df.drop(47, axis=1, inplace=True)
print(df.shape)
for col in df.select_dtypes(include='object').columns:df[col] = LabelEncoder().fit_transform(df[col].astype(str))
print(df.dtypes.value_counts())
df.to_csv("data/processed/cleaned.csv", index=False)
print("Cleaning complete!")