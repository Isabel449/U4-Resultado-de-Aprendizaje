import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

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
print("Varianza total explicada (2 comp.): %.2f%%" % (pca.explained_variance_ratio_.sum() * 100))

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