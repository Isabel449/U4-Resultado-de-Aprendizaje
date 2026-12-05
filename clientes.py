"""
Unidad 4 - Actividad 1: Algoritmos de agrupación
Algoritmo seleccionado: K-Means
Caso práctico: segmentación de clientes de un centro comercial
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

# ---------------------------------------------------------------
# 1. Datos (simulados): ingreso anual (miles de USD) y puntaje de gasto (1-100)
# ---------------------------------------------------------------
rng = np.random.default_rng(42)

grupos = [
    # (ingreso medio, gasto medio, desviación, cantidad)
    (25, 20, 5, 40),   # ingreso bajo, gasto bajo
    (25, 80, 5, 40),   # ingreso bajo, gasto alto
    (55, 50, 6, 50),   # ingreso medio, gasto medio
    (90, 18, 6, 35),   # ingreso alto, gasto bajo
    (90, 82, 6, 35),   # ingreso alto, gasto alto
]

datos = []
for ing, gas, sd, n in grupos:
    datos.append(rng.normal([ing, gas], sd, size=(n, 2)))
datos = np.vstack(datos)

df = pd.DataFrame(datos, columns=["Ingreso_anual", "Puntaje_gasto"])
print(df.head())
print(f"\nTotal de clientes: {len(df)}")

# ---------------------------------------------------------------
# 2. Escalado de variables (K-Means usa distancias)
# ---------------------------------------------------------------
X = StandardScaler().fit_transform(df)

# ---------------------------------------------------------------
# 3. Elegir K: método del codo y coeficiente de silueta
# ---------------------------------------------------------------
rango_k = range(2, 11)
inercias, siluetas = [], []
for k in rango_k:
    modelo = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
    inercias.append(modelo.inertia_)
    siluetas.append(silhouette_score(X, modelo.labels_))

mejor_k = list(rango_k)[int(np.argmax(siluetas))]
print(f"\nMejor K según silueta: {mejor_k}")

# ---------------------------------------------------------------
# 4. Modelo final
# ---------------------------------------------------------------
kmeans = KMeans(n_clusters=mejor_k, n_init=10, random_state=42)
df["Cluster"] = kmeans.fit_predict(X)

centroides = StandardScaler().fit(df[["Ingreso_anual", "Puntaje_gasto"]]).inverse_transform(
    kmeans.cluster_centers_
)

print("\nClientes por cluster:")
print(df["Cluster"].value_counts().sort_index())
print("\nPromedios por cluster:")
print(df.groupby("Cluster").mean().round(1))

# ---------------------------------------------------------------
# 5. Gráficas
# ---------------------------------------------------------------
fig, ejes = plt.subplots(1, 3, figsize=(18, 5))

# 5a. Método del codo
ejes[0].plot(list(rango_k), inercias, "o-")
ejes[0].set_title("Método del codo")
ejes[0].set_xlabel("Número de clusters (K)")
ejes[0].set_ylabel("Inercia")
ejes[0].axvline(mejor_k, color="red", linestyle="--", label=f"K = {mejor_k}")
ejes[0].legend()

# 5b. Silueta
ejes[1].plot(list(rango_k), siluetas, "s-", color="green")
ejes[1].set_title("Coeficiente de silueta")
ejes[1].set_xlabel("Número de clusters (K)")
ejes[1].set_ylabel("Silueta promedio")
ejes[1].axvline(mejor_k, color="red", linestyle="--", label=f"K = {mejor_k}")
ejes[1].legend()

# 5c. Clusters
scatter = ejes[2].scatter(
    df["Ingreso_anual"], df["Puntaje_gasto"],
    c=df["Cluster"], cmap="viridis", s=50, edgecolor="k", alpha=0.8,
)
ejes[2].scatter(
    centroides[:, 0], centroides[:, 1],
    c="red", marker="X", s=250, edgecolor="black", label="Centroides",
)
ejes[2].set_title(f"Segmentación de clientes con K-Means (K = {mejor_k})")
ejes[2].set_xlabel("Ingreso anual (miles de USD)")
ejes[2].set_ylabel("Puntaje de gasto (1-100)")
ejes[2].legend()
ejes[2].grid(alpha=0.3)

plt.tight_layout()
plt.savefig("kmeans_resultado.png", dpi=150)
plt.show()