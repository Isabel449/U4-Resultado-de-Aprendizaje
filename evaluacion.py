"""
Unidad 4 - Actividad 3: Métricas de evaluación en clustering
Algoritmo: K-Means | Datos: Iris
"""
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

# Datos (se estandarizan para que todas las variables pesen igual)
iris = load_iris()
X = StandardScaler().fit_transform(iris.data)
print("Dataset: Iris | muestras =", X.shape[0], "| variables =", X.shape[1])

# Probamos K-Means con k de 2 a 10 y guardamos las métricas
resultados = []
for k in range(2, 11):
    km = KMeans(n_clusters=k, n_init=10, random_state=42)
    etiquetas = km.fit_predict(X)
    resultados.append({
        "k": k,
        "Silhouette": silhouette_score(X, etiquetas),
        "Inercia": km.inertia_,
        "Davies-Bouldin": davies_bouldin_score(X, etiquetas),
        "Calinski-Harabasz": calinski_harabasz_score(X, etiquetas),
    })

# Tabla comparativa
df = pd.DataFrame(resultados).round(4)
print("\nTABLA COMPARATIVA DE RESULTADOS")
print(df.to_string(index=False))
df.to_csv("resultados_metricas.csv", index=False)

mejor_sil = int(df.loc[df["Silhouette"].idxmax(), "k"])
mejor_db = int(df.loc[df["Davies-Bouldin"].idxmin(), "k"])
print("\nMejor k según Silhouette (máximo):", mejor_sil)
print("Mejor k según Davies-Bouldin (mínimo):", mejor_db)

# Gráfica 1: métricas vs número de clusters
fig, ax = plt.subplots(1, 3, figsize=(14, 4.5))
graficas = [("Inercia", "Inercia (método del codo)", "tab:blue"),
            ("Silhouette", "Silhouette Score (mayor es mejor)", "tab:green"),
            ("Davies-Bouldin", "Davies-Bouldin (menor es mejor)", "tab:red")]
for a, (col, titulo, color) in zip(ax, graficas):
    a.plot(df["k"], df[col], "o-", color=color)
    a.set_title(titulo)
    a.set_xlabel("Número de clusters (k)")
    a.set_ylabel(col)
    a.set_xticks(df["k"])
    a.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("metricas_vs_k.png", dpi=150)
plt.show()

# Gráfica 2: clusters para k = 2, 3 y 4 (se proyectan a 2 dimensiones con PCA)
pca = PCA(n_components=2, random_state=42)
X2 = pca.fit_transform(X)
fig, ax = plt.subplots(1, 3, figsize=(14, 4.5))
for a, k in zip(ax, [2, 3, 4]):
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
    centros = pca.transform(km.cluster_centers_)
    a.scatter(X2[:, 0], X2[:, 1], c=km.labels_, cmap="viridis", s=30)
    a.scatter(centros[:, 0], centros[:, 1], c="red", marker="X", s=150,
              edgecolor="black", label="Centroides")
    a.set_title(f"K-Means con k = {k}")
    a.set_xlabel("Componente principal 1")
    a.set_ylabel("Componente principal 2")
    a.legend()
    a.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("clusters_pca.png", dpi=150)
plt.show()