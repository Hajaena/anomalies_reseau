
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

FEATURES = ['Packets', 'Duration', 'Bytes', 'Rate', 'Connections']


def pretraiter(data):
    print("=" * 60)
    print("ÉTAPE 2 : PRÉTRAITEMENT")
    print("=" * 60)

    X = data[FEATURES].values

    # ── Normalisation ─────────────────────────────────────────────
    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    print("\n✔ Normalisation StandardScaler appliquée")

    # ── Corrélation ───────────────────────────────────────────────
    corr = pd.DataFrame(X_scaled, columns=FEATURES).corr()
    print("\nMatrice de corrélation :")
    print(corr.round(2))

    # ── PCA complète (variance expliquée) ─────────────────────────
    pca_full = PCA()
    pca_full.fit(X_scaled)
    cumvar = np.cumsum(pca_full.explained_variance_ratio_) * 100

    _plot_pretraitement(corr, pca_full, cumvar)

    # ── PCA 2D ────────────────────────────────────────────────────
    pca2  = PCA(n_components=2)
    X_pca = pca2.fit_transform(X_scaled)
    var   = pca2.explained_variance_ratio_ * 100
    print(f"\n✔ PCA 2D — PC1 = {var[0]:.1f}%  |  PC2 = {var[1]:.1f}%  "
          f"|  Total = {sum(var):.1f}%")

    return X_scaled, X_pca, FEATURES


def _plot_pretraitement(corr, pca_full, cumvar):
    """Heatmap de corrélation + graphique de variance PCA."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Étape 2 – Prétraitement", fontsize=14, fontweight='bold')

    # Heatmap
    im = axes[0].imshow(corr.values, cmap='coolwarm', vmin=-1, vmax=1)
    axes[0].set_xticks(range(len(FEATURES)))
    axes[0].set_yticks(range(len(FEATURES)))
    axes[0].set_xticklabels(FEATURES, rotation=45, ha='right')
    axes[0].set_yticklabels(FEATURES)
    for i in range(len(FEATURES)):
        for j in range(len(FEATURES)):
            val   = corr.values[i, j]
            color = 'white' if abs(val) > 0.6 else 'black'
            axes[0].text(j, i, f"{val:.2f}", ha='center', va='center',
                         fontsize=9, color=color)
    plt.colorbar(im, ax=axes[0])
    axes[0].set_title("Corrélation entre variables")

    # Variance PCA
    k = len(FEATURES)
    axes[1].bar(range(1, k + 1), pca_full.explained_variance_ratio_ * 100,
                color='#4C72B0', edgecolor='white', label='Variance par composante')
    axes[1].plot(range(1, k + 1), cumvar, 'o-', color='#C44E52',
                 label='Variance cumulée')
    axes[1].axhline(80, color='gray', linestyle='--', alpha=0.6, label='Seuil 80 %')
    axes[1].set_xlabel("Composante principale")
    axes[1].set_ylabel("Variance expliquée (%)")
    axes[1].set_title("Analyse en Composantes Principales")
    axes[1].legend()
    axes[1].spines[['top', 'right']].set_visible(False)

    plt.tight_layout()
    plt.savefig('etape2_pretraitement.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("→ Graphique sauvegardé : etape2_pretraitement.png")


# ── Test rapide ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    from data_generator import generate_network_data
    df = generate_network_data()
    X_scaled, X_pca, features = pretraiter(df)
