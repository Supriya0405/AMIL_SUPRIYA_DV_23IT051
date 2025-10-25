import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt

df = pd.read_csv('Mall_Customers.csv')  # Assume a CSV file with email data

df["Gender"] = df["Gender"].map({"Female": 0, "Male": 1})
features = ["Age","Annual Income (k$)","Spending Score (1-100)"]
x = StandardScaler().fit_transform(df[features])

kmeans = KMeans(n_clusters=5, random_state=42)
df['Cluster'] = kmeans.fit_predict(x)

tsne = TSNE(n_components=2, random_state=42)
x_embedded = tsne.fit_transform(x)

plt.scatter(x_embedded[:, 0], x_embedded[:, 1], c=df['Cluster'], cmap='viridis')
plt.title('Customer Segmentation with KMeans and t-SNE')
plt.show( )