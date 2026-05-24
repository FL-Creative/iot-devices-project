import pandas as pd
df = pd.read_csv("data/raw/UNSW-NB15_1.csv", header=None)
# print(df.shape)
# print(df.columns.tolist())
# print(df.head())
# print(df[48].value_counts())
# print(df.isnull().sum())
print(df.dtypes.value_counts())