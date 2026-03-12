
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.cluster.hierarchy import dendrogram


PALETTES = {
    'kmeans':       ['#4C72B0', '#DD8452', '#55A868', '#C44E52', '#8172B2'],
    'hierarchical': ['#4C72B0', '#DD8452', '#55A868', '#C44E52', '#8172B2'],
    'dbscan':       ['#888888', '#4C72B0', '#DD8452', '#55A868', '#C44E52'],
}
TITLES = {
    'kmeans':       'K-Means',
    'hierarchical': 'Classification Hiérarchique',
    'dbscan':       'DBSCAN  (gris = bruit)',
}


def visualiser_clusters(X_pca, results, Z):
    print("=" * 60)
    print("ÉTAPE 4 : VISUALISATION DES CLUSTERS")
    print("=" * 60)

    fig = plt.figure(figsize=(16, 12))
    gs  = gridspec.GridSpec(2, 2, figure=fig, hspace=0.4, wspace=0.3)
    fig.suptitle("Étape 4 – Visualisation des clusters",
                 fontsize=15, fontweight='bold')

    positions = [gs[0, 0], gs[0, 1], gs[1, 0]]

    # ── Scatter PCA × 3 méthodes ──────────────────────────────────
    for (method, labels), pos in zip(results.items(), positions):
        ax  = fig.add_subplot(pos)
        pal = PALETTES[method]
        for i, u in enumerate(np.unique(labels)):
            mask = labels == u
            lbl  = (f"Bruit ({mask.sum()})" if u == -1
                    else f"Cluster {u} ({mask.sum()})")
            ax.scatter(X_pca[mask, 0], X_pca[mask, 1],
                       c=pal[i % len(pal)], label=lbl,
                       alpha=0.7, s=20, edgecolors='none')
        ax.set_title(TITLES[method], fontweight='bold')
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.legend(fontsize=7, markerscale=1.5)
        ax.spines[['top', 'right']].set_visible(False)

    # ── Dendrogramme ──────────────────────────────────────────────
    ax_dend = fig.add_subplot(gs[1, 1])
    dendrogram(Z, ax=ax_dend, truncate_mode='lastp', p=20,
               leaf_rotation=90, leaf_font_size=8,
               color_threshold=Z[-3, 2])
    ax_dend.set_title("Dendrogramme (hiérarchique)", fontweight='bold')
    ax_dend.set_xlabel("Flux (fusionnés)")
    ax_dend.set_ylabel("Distance")
    ax_dend.spines[['top', 'right']].set_visible(False)

    plt.savefig('etape4_visualisation.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("→ Graphique sauvegardé : etape4_visualisation.png\n")


# ── Test rapide ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    from data_generator import generate_network_data
    from preprocessing  import pretraiter
    from clustering     import appliquer_clustering
    df = generate_network_data()
    X_scaled, X_pca, _ = pretraiter(df)
    results, Z = appliquer_clustering(X_scaled)
    visualiser_clusters(X_pca, results, Z)
