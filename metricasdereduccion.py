# -*- coding: utf-8 -*-
"""
Unidad 4 - Actividad 4: Métricas de Reducción de Dimensionalidad
Algoritmo: PCA (el de la actividad de Reducción de Dimensionalidad)
Datos: Wine (178 vinos, 13 características químicas, 3 clases)

PARTE A: código de la actividad anterior (PCA con 2 componentes)
PARTE B: métricas -> Preservación de Varianza, Preservación de Distancias
                     y Reconstrucción del Error
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial.distance import pdist
from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# =====================================================================
# PARTE A - PCA (actividad anterior)
# =====================================================================
# 1) Cargar datos (178 vinos, 13 características químicas, 3 clases)
datos = load_wine()
X = datos.data
y = datos.target
nombres_clases = ["Variedad 1", "Variedad 2", "Variedad 3"]
nombres_vars = [
    "alcohol", "ácido málico", "cenizas", "alcalinidad de cenizas", "magnesio",
    "fenoles totales", "flavonoides", "fenoles no flavonoides", "proantocianinas",
    "intensidad de color", "matiz", "OD280/OD315 (vinos diluidos)", "prolina",
]

print("Forma original de los datos:", X.shape)

# 2) Estandarizar (PCA es sensible a la escala de las variables)
X_esc = StandardScaler().fit_transform(X)

# 3) Aplicar PCA con 2 componentes
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_esc)

print("Forma después de PCA:", X_pca.shape)
print("Varianza explicada por componente:", np.round(pca.explained_variance_ratio_, 4))
print("Varianza total explicada (2 comp.): %.2f%%" %
      (pca.explained_variance_ratio_.sum() * 100))

# 4) Varianza acumulada con todos los componentes
pca_full = PCA().fit(X_esc)
acumulada = np.cumsum(pca_full.explained_variance_ratio_)

# 5) Contribución de cada variable original a los componentes
cargas = pd.DataFrame(pca.components_.T, columns=["PC1", "PC2"], index=nombres_vars)
print("\nCargas (contribución de cada variable):")
print(cargas.round(3))

# 6) Gráficas
colores = ["#d62728", "#2ca02c", "#1f77b4"]
fig, ejes = plt.subplots(1, 3, figsize=(18, 5.5))

# 6a) Proyección 2D
for i, nombre in enumerate(nombres_clases):
    ejes[0].scatter(X_pca[y == i, 0], X_pca[y == i, 1],
                    c=colores[i], label=nombre, alpha=0.8, edgecolor="k", s=45)
ejes[0].set_xlabel("PC1 (%.1f%% varianza)" % (pca.explained_variance_ratio_[0] * 100))
ejes[0].set_ylabel("PC2 (%.1f%% varianza)" % (pca.explained_variance_ratio_[1] * 100))
ejes[0].set_title("Vinos proyectados en 2 componentes principales")
ejes[0].legend(title="Clase")
ejes[0].grid(alpha=0.3)

# 6b) Varianza explicada
n = np.arange(1, len(acumulada) + 1)
ejes[1].bar(n, pca_full.explained_variance_ratio_, alpha=0.7, label="Individual")
ejes[1].step(n, acumulada, where="mid", color="red", label="Acumulada")
ejes[1].axhline(0.95, color="gray", linestyle="--", linewidth=1)
ejes[1].set_xlabel("Número de componentes")
ejes[1].set_ylabel("Proporción de varianza explicada")
ejes[1].set_title("Varianza explicada por componente")
ejes[1].set_xticks(n)
ejes[1].legend()

# 6c) Contribución de variables
for i, var in enumerate(nombres_vars):
    ejes[2].arrow(0, 0, cargas.iloc[i, 0], cargas.iloc[i, 1],
                  color="purple", alpha=0.7, head_width=0.015)
    ejes[2].text(cargas.iloc[i, 0] * 1.12, cargas.iloc[i, 1] * 1.12, var,
                 fontsize=7, ha="center")
ejes[2].set_xlabel("PC1")
ejes[2].set_ylabel("PC2")
ejes[2].set_title("Contribución de variables originales")
ejes[2].axhline(0, color="gray", linewidth=0.5)
ejes[2].axvline(0, color="gray", linewidth=0.5)
ejes[2].set_xlim(-0.6, 0.6)
ejes[2].set_ylim(-0.6, 0.6)
ejes[2].grid(alpha=0.3)

plt.tight_layout()
plt.savefig("resultado_pca.png", dpi=150)
plt.show()

# =====================================================================
# PARTE B - MÉTRICAS DE REDUCCIÓN DE DIMENSIONALIDAD
# =====================================================================
n_muestras, d = X_esc.shape
D_orig = pdist(X_esc)  # distancias por pares en el espacio original


def preservacion_varianza(modelo):
    """Fracción de la varianza total retenida por los k componentes."""
    return float(np.sum(modelo.explained_variance_ratio_))


def preservacion_distancias(D_o, Z):
    """Correlación entre distancias originales y reducidas, y estrés."""
    D_r = pdist(Z)
    corr = float(np.corrcoef(D_o, D_r)[0, 1])
    estres = float(np.sqrt(np.sum((D_o - D_r) ** 2) / np.sum(D_o ** 2)))
    return corr, estres


def error_reconstruccion(X_o, X_rec):
    """Error cuadrático medio entre los datos y su reconstrucción."""
    return float(np.mean((X_o - X_rec) ** 2))


filas = []
for k in range(1, d + 1):
    modelo = PCA(n_components=k).fit(X_esc)
    Z = modelo.transform(X_esc)
    X_rec = modelo.inverse_transform(Z)
    var = preservacion_varianza(modelo)
    corr, estres = preservacion_distancias(D_orig, Z)
    mse = error_reconstruccion(X_esc, X_rec)
    filas.append({"Componentes": k,
                  "Varianza preservada": round(var, 4),
                  "Corr. distancias": round(corr, 4),
                  "Estres": round(estres, 4),
                  "Error reconstruccion (MSE)": round(mse, 4)})

tabla = pd.DataFrame(filas)
print("\n==================== TABLA COMPARATIVA DE RESULTADOS ====================")
print(tabla.to_string(index=False))
tabla.to_csv("tabla_resultados.csv", index=False)

print("\nCONFIGURACIONES SELECCIONADAS")
print(tabla[tabla["Componentes"].isin([2, 3, 5, 8])].to_string(index=False))

print("\nRESULTADO CON TU PCA DE 2 COMPONENTES:")
f2 = tabla[tabla["Componentes"] == 2].iloc[0]
print(f"  Preservación de Varianza   : {f2['Varianza preservada']:.4f}")
print(f"  Preservación de Distancias : corr = {f2['Corr. distancias']:.4f} | estrés = {f2['Estres']:.4f}")
print(f"  Reconstrucción del Error   : MSE = {f2['Error reconstruccion (MSE)']:.4f}")

k90 = int(tabla[tabla["Varianza preservada"] >= 0.90]["Componentes"].min())
print(f"\nPrimer k con >= 90% de varianza preservada: k = {k90}")
chk = np.max(np.abs(tabla["Error reconstruccion (MSE)"] - (1 - tabla["Varianza preservada"])))
print(f"Verificacion MSE = 1 - varianza (max dif.): {chk:.4f}")

# ----- Gráfica 1: métricas vs número de componentes
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
ax[0].plot(tabla["Componentes"], tabla["Varianza preservada"], "o-", color="#1f77b4")
ax[0].axhline(0.90, ls="--", color="gray", lw=1)
ax[0].set_title("Preservación de Varianza")
ax[0].set_ylabel("Varianza acumulada")
ax[1].plot(tabla["Componentes"], tabla["Corr. distancias"], "o-", color="#2ca02c", label="Correlación")
ax[1].plot(tabla["Componentes"], tabla["Estres"], "s--", color="#ff7f0e", label="Estrés")
ax[1].set_title("Preservación de Distancias")
ax[1].legend()
ax[2].plot(tabla["Componentes"], tabla["Error reconstruccion (MSE)"], "o-", color="#d62728")
ax[2].set_title("Reconstrucción del Error (MSE)")
for a in ax:
    a.set_xlabel("Número de componentes (k)")
    a.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("grafica_metricas_vs_k.png", dpi=150)
plt.show()

# ----- Gráfica 2: clusters en el espacio reducido (2 componentes)
km = KMeans(n_clusters=3, n_init=10, random_state=42).fit(X_pca)
fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
for i, nombre in enumerate(nombres_clases):
    ax[0].scatter(X_pca[y == i, 0], X_pca[y == i, 1], c=colores[i], label=nombre,
                  alpha=0.8, edgecolor="k", s=35)
ax[0].set_title("PCA 2D - clases reales")
ax[0].legend()
ax[1].scatter(X_pca[:, 0], X_pca[:, 1], c=km.labels_, cmap="viridis", s=30, edgecolor="k")
ax[1].scatter(*km.cluster_centers_.T, c="red", marker="X", s=150, label="Centroides")
ax[1].set_title("PCA 2D - clusters K-Means (3 clusters)")
ax[1].legend()
for a in ax:
    a.set_xlabel("PC1"); a.set_ylabel("PC2"); a.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("grafica_clusters.png", dpi=150)
plt.show()

# ----- Gráfica 3: silueta vs componentes y vs número de clusters
sil_k = []
for k in range(2, d + 1):
    Zk = PCA(n_components=k).fit_transform(X_esc)
    lab = KMeans(n_clusters=3, n_init=10, random_state=42).fit_predict(Zk)
    sil_k.append(silhouette_score(Zk, lab))
Z5 = PCA(n_components=5).fit_transform(X_esc)
cl_range = range(2, 9)
sil_c = [silhouette_score(Z5, KMeans(n_clusters=c, n_init=10, random_state=42).fit_predict(Z5))
         for c in cl_range]

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(range(2, d + 1), sil_k, "o-", color="#9467bd")
ax[0].set_title("Silueta vs. componentes (3 clusters)")
ax[0].set_xlabel("Número de componentes (k)")
ax[1].plot(list(cl_range), sil_c, "o-", color="#8c564b")
ax[1].set_title("Silueta vs. número de clusters (PCA k=5)")
ax[1].set_xlabel("Número de clusters")
for a in ax:
    a.set_ylabel("Coeficiente de silueta"); a.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("grafica_silueta.png", dpi=150)
plt.show()

print(f"\nSilueta K-Means (3 clusters) en PCA 2D: {silhouette_score(X_pca, km.labels_):.4f}")
print("Mejor numero de clusters (PCA k=5):", list(cl_range)[int(np.argmax(sil_c))],
      f"(silueta={max(sil_c):.4f})")
print("\nArchivos generados: resultado_pca.png, tabla_resultados.csv, "
      "grafica_metricas_vs_k.png, grafica_clusters.png, grafica_silueta.png")