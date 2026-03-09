import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
#from sklearn.datasets import make_regression

# ============================================================
# GÉNÉRATION DU DATASET (simulation de prix_maisons.csv)
# ============================================================

df = pd.read_csv("C:/Users/Client/Desktop/enseignement/sadok/compte_rendue/prix_maisons.csv")
x_raw = df["surface"].values
y_raw = df["prix"].values

# ============================================================
# PARTIE A — PRISE EN MAIN ET BASELINE
# ============================================================

print("=" * 60)
print("PARTIE A — Lecture et normalisation")
print("=" * 60)

# A1 — Lecture et affichage
print("\n--- 5 premières lignes ---")
print(df.head())
print("\n--- Types des colonnes ---")
print(df.dtypes)
print(f"\n--- Nombre de lignes : {len(df)} ---")

# A1 — Standardisation (moyenne 0, écart-type 1)
mu_x, sigma_x = df["surface"].mean(), df["surface"].std()
mu_y, sigma_y = df["prix"].mean(), df["prix"].std()

x = (df["surface"].values - mu_x) / sigma_x
y = (df["prix"].values - mu_y) / sigma_y

print(f"\nMoyenne surface : {mu_x:.2f}, Écart-type : {sigma_x:.2f}")
print(f"Moyenne prix    : {mu_y:.2f}, Écart-type : {sigma_y:.2f}")
print(f"Vérification — x : moyenne={x.mean():.4f}, std={x.std():.4f}")
print(f"Vérification — y : moyenne={y.mean():.4f}, std={y.std():.4f}")

# A2 — Visualisation du nuage de points
plt.figure(figsize=(8, 5))
plt.scatter(x, y, alpha=0.6, color="steelblue", edgecolors="k", linewidths=0.4)
plt.xlabel("Surface standardisée")
plt.ylabel("Prix standardisé")
plt.title("Nuage de points — Surface vs Prix (données normalisées)")
plt.grid(True, linestyle="--", alpha=0.4)
plt.tight_layout()
plt.savefig("C:/Users/Client/Desktop/enseignement/sadok/compte_rendue/A2_nuage_points.png", dpi=150)
plt.show()
print("\n[Figure A2 sauvegardée]")

# ============================================================
# PARTIE B — MODÈLE QUADRATIQUE
# ============================================================

print("\n" + "=" * 60)
print("PARTIE B — Modèle quadratique")
print("=" * 60)

# B1 — Fonction de prédiction
def quadratic_regression(a, b, c, x):
    """
    Prédiction quadratique : ŷ = ax² + bx + c
    Paramètres : a, b, c (scalaires)
               x : array numpy
    Retourne   : array numpy des prédictions
    """
    return a * x**2 + b * x + c


# B2 — MSE et RMSE
def mse(y_pred, y_true):
    """Mean Squared Error : L = (1/n) * Σ(ŷ_i - y_i)²"""
    return np.mean((y_pred - y_true) ** 2)


def rmse(y_pred, y_true):
    """Root Mean Squared Error : RMSE = √MSE"""
    return np.sqrt(mse(y_pred, y_true))


# Test rapide
a_test, b_test, c_test = 0.1, 0.5, 0.0
y_pred_test = quadratic_regression(a_test, b_test, c_test, x)
print(f"\nTest — MSE  initial : {mse(y_pred_test, y):.4f}")
print(f"Test — RMSE initial : {rmse(y_pred_test, y):.4f}")

# ============================================================
# PARTIE C — GRADIENTS (implémentation)
# ============================================================
# Voir dérivations dans le compte rendu.
# Résumé :
#   e_i = ŷ_i - y_i
#   ∂L/∂a = (2/n) Σ e_i * x_i²
#   ∂L/∂b = (2/n) Σ e_i * x_i
#   ∂L/∂c = (2/n) Σ e_i

# ============================================================
# PARTIE D — BACKPROPAGATION
# ============================================================

print("\n" + "=" * 60)
print("PARTIE D — Backpropagation quadratique")
print("=" * 60)


def backpropagation_quadratic(a, b, c, x, y, learning_rate):
    """
    Une étape de descente de gradient pour le modèle quadratique.

    Paramètres :
        a, b, c       : paramètres actuels du modèle
        x, y          : données (arrays numpy normalisés)
        learning_rate : taux d'apprentissage η

    Retourne :
        a, b, c       : paramètres mis à jour
        y_pred        : prédictions ŷ
        rmse_val      : RMSE de cette étape
    """
    n = len(x)

    # 1. Prédictions
    y_pred = quadratic_regression(a, b, c, x)

    # 2. Erreurs
    errors = y_pred - y  # e_i = ŷ_i - y_i

    # 3. Calcul des gradients
    dL_da = (2 / n) * np.sum(errors * x**2)
    dL_db = (2 / n) * np.sum(errors * x)
    dL_dc = (2 / n) * np.sum(errors)

    # 4. Mise à jour des paramètres
    a = a - learning_rate * dL_da
    b = b - learning_rate * dL_db
    c = c - learning_rate * dL_dc

    # 5. RMSE
    rmse_val = rmse(y_pred, y)

    return a, b, c, y_pred, rmse_val


# ============================================================
# PARTIE E — BOUCLE D'ENTRAÎNEMENT
# ============================================================

print("\n" + "=" * 60)
print("PARTIE E — Gradient Descent quadratique")
print("=" * 60)


def gradient_descent_quadratic(x, y, learning_rate=0.01, epochs=500, seed=42):
    """
    Entraîne le modèle quadratique par descente de gradient.

    Paramètres :
        x, y          : données normalisées
        learning_rate : taux d'apprentissage η
        epochs        : nombre d'itérations
        seed          : graine aléatoire

    Retourne :
        a, b, c       : paramètres optimisés
        history_rmse  : liste des RMSE par epoch
    """
    rng = np.random.default_rng(seed)
    a, b, c = rng.normal(0, 0.1, 3)  # Initialisation aléatoire proche de 0

    history_rmse = []

    for epoch in range(epochs):
        a, b, c, y_pred, rmse_val = backpropagation_quadratic(
            a, b, c, x, y, learning_rate
        )
        history_rmse.append(rmse_val)

        if epoch % 100 == 0:
            print(f"  Epoch {epoch:4d} — RMSE : {rmse_val:.5f}  |  a={a:.4f}  b={b:.4f}  c={c:.4f}")

    return a, b, c, history_rmse


# Entraînement du modèle quadratique
LEARNING_RATE = 0.05
EPOCHS = 1000

print(f"\nEntraînement quadratique (η={LEARNING_RATE}, epochs={EPOCHS})")
a_quad, b_quad, c_quad, history_quad = gradient_descent_quadratic(
    x, y, learning_rate=LEARNING_RATE, epochs=EPOCHS
)

print(f"\nParamètres finaux : a={a_quad:.4f}, b={b_quad:.4f}, c={c_quad:.4f}")
print(f"RMSE finale      : {history_quad[-1]:.5f}")

# ============================================================
# FIGURE 1 — Nuage + courbe quadratique prédite
# ============================================================
x_sorted = np.linspace(x.min(), x.max(), 200)
y_quad_pred = quadratic_regression(a_quad, b_quad, c_quad, x_sorted)

plt.figure(figsize=(9, 5))
plt.scatter(x, y, alpha=0.5, color="steelblue", edgecolors="k",
            linewidths=0.3, label="Données réelles")
plt.plot(x_sorted, y_quad_pred, color="crimson", linewidth=2.5,
         label=f"Régression quadratique\n(a={a_quad:.3f}, b={b_quad:.3f}, c={c_quad:.3f})")
plt.xlabel("Surface standardisée")
plt.ylabel("Prix standardisé")
plt.title("Régression quadratique — Données vs Prédiction")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.4)
plt.tight_layout()
plt.savefig("C:/Users/Client/Desktop/enseignement/sadok/compte_rendue/E1_regression_quadratique.png", dpi=150)
plt.show()
print("\n[Figure 1 sauvegardée : E1_regression_quadratique.png]")

# ============================================================
# FIGURE 2 — RMSE en fonction des epochs
# ============================================================
plt.figure(figsize=(8, 5))
plt.plot(history_quad, color="darkorange", linewidth=2)
plt.xlabel("Epoch")
plt.ylabel("RMSE")
plt.title("RMSE en fonction des epochs — Modèle quadratique")
plt.grid(True, linestyle="--", alpha=0.4)
plt.tight_layout()
plt.savefig("C:/Users/Client/Desktop/enseignement/sadok/compte_rendue/E1_rmse_epochs.png", dpi=150)
plt.show()
print("[Figure 2 sauvegardée : E1_rmse_epochs.png]")

# ============================================================
# PARTIE F — COMPARAISON LINÉAIRE vs QUADRATIQUE
# ============================================================

print("\n" + "=" * 60)
print("PARTIE F — Comparaison Linéaire vs Quadratique")
print("=" * 60)


def backpropagation_linear(a, b, x, y, learning_rate):
    """Une étape de descente de gradient pour le modèle linéaire ŷ = ax + b."""
    n = len(x)
    y_pred = a * x + b
    errors = y_pred - y
    dL_da = (2 / n) * np.sum(errors * x)
    dL_db = (2 / n) * np.sum(errors)
    a = a - learning_rate * dL_da
    b = b - learning_rate * dL_db
    rmse_val = rmse(y_pred, y)
    return a, b, y_pred, rmse_val


def gradient_descent_linear(x, y, learning_rate=0.05, epochs=1000, seed=42):
    """Entraîne le modèle linéaire par descente de gradient."""
    rng = np.random.default_rng(seed)
    a, b = rng.normal(0, 0.1, 2)
    history_rmse = []
    for _ in range(epochs):
        a, b, y_pred, rmse_val = backpropagation_linear(a, b, x, y, learning_rate)
        history_rmse.append(rmse_val)
    return a, b, history_rmse

# Entraînement linéaire
print(f"\nEntraînement linéaire (η={LEARNING_RATE}, epochs={EPOCHS})")
a_lin, b_lin, history_lin = gradient_descent_linear(
    x, y, learning_rate=LEARNING_RATE, epochs=EPOCHS
)
print(f"Paramètres finaux : a={a_lin:.4f}, b={b_lin:.4f}")
print(f"RMSE finale linéaire    : {history_lin[-1]:.5f}")
print(f"RMSE finale quadratique : {history_quad[-1]:.5f}")

# Figure comparative
y_lin_pred = a_lin * x_sorted + b_lin

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Gauche : ajustement des courbes
axes[0].scatter(x, y, alpha=0.5, color="steelblue", edgecolors="k",
                linewidths=0.3, label="Données réelles")
axes[0].plot(x_sorted, y_lin_pred, color="forestgreen", linewidth=2,
             linestyle="--", label=f"Linéaire (RMSE={history_lin[-1]:.4f})")
axes[0].plot(x_sorted, y_quad_pred, color="crimson", linewidth=2,
             label=f"Quadratique (RMSE={history_quad[-1]:.4f})")
axes[0].set_xlabel("Surface standardisée")
axes[0].set_ylabel("Prix standardisé")
axes[0].set_title("Comparaison des modèles")
axes[0].legend()
axes[0].grid(True, linestyle="--", alpha=0.4)

# Droite : convergence RMSE
axes[1].plot(history_lin, color="forestgreen", linewidth=2, linestyle="--",
             label="Linéaire")
axes[1].plot(history_quad, color="crimson", linewidth=2, label="Quadratique")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("RMSE")
axes[1].set_title("Convergence RMSE")
axes[1].legend()
axes[1].grid(True, linestyle="--", alpha=0.4)

plt.suptitle("Régression linéaire vs quadratique", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("C:/Users/Client/Desktop/enseignement/sadok/compte_rendue/F1_comparaison.png", dpi=150)
plt.show()
print("\n[Figure comparative sauvegardée : F1_comparaison.png]")

# ============================================================
# RÉSUMÉ FINAL
# ============================================================
print("\n" + "=" * 60)
print("RÉSUMÉ FINAL")
print("=" * 60)
print(f"{'Modèle':<15} {'RMSE finale':>12}")
print("-" * 30)
print(f"{'Linéaire':<15} {history_lin[-1]:>12.5f}")
print(f"{'Quadratique':<15} {history_quad[-1]:>12.5f}")
amelioration = (history_lin[-1] - history_quad[-1]) / history_lin[-1] * 100
print(f"\nAmélioration du quadratique : {amelioration:.2f}%")
