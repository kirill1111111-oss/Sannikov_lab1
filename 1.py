import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score, roc_curve, auc
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import warnings
warnings.filterwarnings('ignore')

# Загрузка данных
df = pd.read_csv('data/Covid Data.csv') # Предполагается, что файл в той же папке

# Первый взгляд на данные
print("Размер датасета:", df.shape)
print("\nПервые 5 строк:")
print(df.head())
print("\nИнформация о данных:")
print(df.info())
print("\nСтатистика по числовым признакам:")
print(df.describe())
print("\nПроверка на пропуски:")
print(df.isnull().sum())

# Для простоты примера, выберем несколько ключевых числовых признаков.
# Мы будем использовать симптомы и возраст для кластеризации.
# Выберем признаки: 'Age', 'Fever', 'Cough', 'Shortness of breath', 'Sore throat'
selected_features = ['Age', 'Fever', 'Cough', 'Shortness of breath', 'Sore throat']

# Создадим новый DataFrame только с этими признаками
df_cluster = df[selected_features].copy()

# Проверим пропуски в выбранных признаках и заполним их, например, медианой или модой.
for col in df_cluster.columns:
    if df_cluster[col].isnull().sum() > 0:
        if df_cluster[col].dtype == 'object':
            df_cluster[col].fillna(df_cluster[col].mode()[0], inplace=True)
        else:
            df_cluster[col].fillna(df_cluster[col].median(), inplace=True)

# Если признаки являются строковыми (например, 'Yes'/'No'), преобразуем их в числовые.
le = LabelEncoder()
for col in df_cluster.columns[1:]: # Предполагаем, что первый признак 'Age' уже числовой
    if df_cluster[col].dtype == 'object':
        df_cluster[col] = le.fit_transform(df_cluster[col])

print("\nДатасет для кластеризации:")
print(df_cluster.head())
print(df_cluster.info())