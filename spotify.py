import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

#Load & Preprocess
df = pd.read_csv("spotify_data.csv")
df = df[['name','acousticness','valence','danceability','energy','instrumentalness',
         'liveness','loudness','speechiness','tempo','popularity']]
df = df.drop_duplicates()

cols = ['acousticness','valence','danceability','energy',
        'instrumentalness','liveness','loudness','speechiness','tempo']

sc = MinMaxScaler()
df[cols] = sc.fit_transform(df[cols])

#Elbow Method
inrt = []
for i in range(1, 11):
    km = KMeans(n_clusters=i, random_state=42)
    km.fit(df[cols])
    inrt.append(km.inertia_)

plt.plot(range(1, 11), inrt, marker='o')
plt.title("Elbow Method")
plt.xlabel("k")
plt.ylabel("Inertia")
plt.grid(True)
plt.show()

#Clustering
k = 3
km = KMeans(n_clusters=k, random_state=42)
df['clust'] = km.fit_predict(df[cols])

#Cluster Evaluation
sil = silhouette_score(df[cols], df['clust'])
dbi = davies_bouldin_score(df[cols], df['clust'])
ch = calinski_harabasz_score(df[cols], df['clust'])

print(f"Silhouette Score: {sil:.3f}")
print(f"Davies-Bouldin Index: {dbi:.3f}")
print(f"Calinski-Harabasz Index: {ch:.3f}")

#PCA Visualization
pca = PCA(n_components=2)
pca_vals = pca.fit_transform(df[cols])

plt.scatter(pca_vals[:, 0], pca_vals[:, 1], c=df['clust'], cmap='Set2')
plt.title("Song Clusters (PCA 2D)")
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.colorbar()
plt.show()

#Tagging Songs
def get_tag(r):
    t = []

    if r['danceability'] > 0.7:
        t.append('Dance')
    elif r['danceability'] < 0.3:
        t.append('NoDance')

    if r['energy'] > 0.7:
        t.append('HighE')
    elif r['energy'] < 0.3:
        t.append('LowE')

    if r['valence'] > 0.7:
        t.append('Happy')
    elif r['valence'] < 0.3:
        t.append('Sad')

    if r['acousticness'] > 0.7:
        t.append('Acoustic')

    if r['instrumentalness'] > 0.7:
        t.append('Instr')

    if r['speechiness'] > 0.2:
        t.append('Talky')

    return "_".join(t) if t else "Mix"

df['tag'] = df.apply(get_tag, axis=1)

#Recommendation Function
def reco(song, df, n=5):
    row = df[df['name'].str.lower() == song.lower()]
    if row.empty:
        return "Not found"

    vec = row[cols].values[0].reshape(1, -1)
    df['dist'] = euclidean_distances(df[cols], vec)
    return df[df['name'].str.lower() != song.lower()].sort_values('dist')[['name', 'dist', 'tag']].head(n)

#Search Function
def find(q, df, top=10):
    q = q.lower()
    res = df[df['name'].str.lower().str.contains(q)]

    if res.empty:
        print("No match. Try these:")
        return df[['name', 'tag', 'popularity']].sample(10)

    return res[['name', 'tag', 'popularity']].head(top)

#Example Usage
print(reco("When We Die", df))
print(find("love", df))
print(find("notfound", df))
