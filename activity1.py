import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly as py
import plotly.graph_objs as go
from sklearn.cluster import KMeans
import warnings
earnings.filterwarnings('ignore')
from google.colab import files
file = files.upload()
df = pd.reaad_csv('customers.csv', index_col=0)
df.head()
df.columns
df.info()
df.describe()
df.isnull().sum()
plt.figure(1, figsize = (15, 6))
n = 0
for x in ['Age', 'Annual Income (k$)', 'Spending Score (1-100)']:
  n += 1
  plt.subplot(1, 3, n)
  plt.subplots_adjust(hspace = 0.5 , wsplace = 0.5)
  sns.displot(df[x] , bins = 15)
  plt.title('Displot of {}'.format(x))
plt.show()
sns.pariplot(df, vars = ['Spending Score (1-100)', 'Annual Income (k$)', 'Age'], hue = "Gender")
plt.figure(1, figsize = (15, 7))
plt.title('Scatter plot of Age v/s Spending Score', fontsize = 20)
plt.xlabel('Age')
plt.ylabel('Spending Score')
plt.scatter(x = 'Age', y = 'Spending Score (1-100)', date = df, s = 100)
plt.show()
x1 = df[['Age', 'Spending Score (1-100)']].iloc[:, :].values
inertia = []
for n in range(1, 15):
  algorithm = (KMeans(n_clusters = n, init='k-means++', n_init=10, max_iter=300,
  tol=0.0001, random_state=111, algorithm='elkan'))
  algorithm.fit(x1)
  inertia.append(algorithm.inertia_)
plt.figure(1, figsize = (15,6))
plt.plot(np.arrange(1, 15), inertia, 'o')
plt.plot(np.arrange(1, 15), inertia, '-', alpha = 0.5)
plt.xlabel('Number of Clusters'), plt.ylabel('Inertia')
plt.show()