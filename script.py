import pandas as pd
from sklearn.preprocessing import MinMaxScaler

df = pd.read_csv('dataset_Tugas (1).csv')
print("Data Sebelum Prapemrosesan:\n", df.head(11))
print("-" * 50)

df = df.drop_duplicates()
df['numerical_1'] = df['numerical_1'].fillna(df['numerical_1'].median())
df['numerical_2'] = df['numerical_2'].fillna(df['numerical_2'].median())
df['categorical_1'] = df['categorical_1'].fillna(df['categorical_1'].mode()[0])
df['categorical_2'] = df['categorical_2'].fillna(df['categorical_2'].mode()[0])
df = pd.get_dummies(df, columns=['categorical_1', 'categorical_2'], dtype=int)

scaler = MinMaxScaler()
kolom_numerik = ['numerical_1', 'numerical_2']
df[kolom_numerik] = scaler.fit_transform(df[kolom_numerik])
print("Data Setelah Prapemrosesan Lengkap:\n", df)