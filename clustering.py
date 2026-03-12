import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import silhouette_score
from scipy.cluster.hierarchy import linkage, fcluster


def appliquer_clustering(X_scaled):
    print("=" * 60)
    print("ÉTAPE 3 : CLUSTERING")
    print("=" * 60)

    results = {}

    # ── K-Means ───────────────────────────────────────────────────
    results['kmeans'], best_k = _kmeans(X_scaled)

    # ── Classification Hiérarchique ───────────────────────────────
    results['hierarchical'], Z = _hierarchique(X_scaled, best_k)

    # ── DBSCAN ────────────────────────────────────────────────────
    results['dbscan'] = _dbscan(X_scaled)

    # ── Comparaison des silhouettes ───────────────────────────────
    _comparer_silhouettes(X_scaled, results)

    return results, Z


# ─────────────────────────────────────────────────────────────────
# Fonctions internes
# ─────────────────────────────────────────────────────────────────

def _kmeans(X_scaled):
    """Sélection du meilleur k par méthode du coude + silhouette."""
    print("\n— K-Means —")
    inertias, silhouettes = [], []
    k_range = range(2, 9)

    for k in k_range:
        km  = KMeans(n_clusters=k, random_state=42, n_init=10)
        lbl = km.fit_predict(X_scaled)
        inertias.append(km.inertia_)
        silhouettes.append(silhouette_score(X_scaled, lbl))

    _plot_kmeans_selection(k_range, inertias, silhouettes)

    best_k = list(k_range)[np.argmax(silhouettes)]
    print(f"  Meilleur k = {best_k}  (silhouette = {max(silhouettes):.3f})")

    km_final = KMeans(n_clusters=best_k, random_state=42, n_init=10)
    labels   = km_final.fit_predict(X_scaled)
    print(f"  Clusters : {np.unique(labels)}")
    return labels, best_k


def _hierarchique(X_scaled, n_clusters):
    """Clustering hiérarchique (linkage complet)."""
    print("\n— Classification Hiérarchique —")
    Z      = linkage(X_scaled, method='complete')
    labels = fcluster(Z, t=n_clusters, criterion='maxclust') - 1
    print(f"  Clusters : {np.unique(labels)}")
    return labels, Z


def _dbscan(X_scaled):
    """DBSCAN avec eps=1.2, min_samples=5."""
    print("\n— DBSCAN —")
    db     = DBSCAN(eps=1.2, min_samples=5)
    labels = db.fit_predict(X_scaled)
    n_cl   = len(set(labels)) - (1 if -1 in labels else 0)
    n_bruit = np.sum(labels == -1)
    print(f"  Clusters : {n_cl}  |  Points bruit (−1) : {n_bruit}")
    return labels


def _comparer_silhouettes(X_scaled, results):
    """Affiche les scores de silhouette pour chaque méthode."""
    print("\n  Comparaison des silhouettes :")
    for method, lbl in results.items():
        mask = lbl != -1
        if len(np.unique(lbl[mask])) > 1:
            sc = silhouette_score(X_scaled[mask], lbl[mask])
            print(f"    {method:20s} → {sc:.3f}")


def _plot_kmeans_selection(k_range, inertias, silhouettes):
    """Graphique méthode du coude + score de silhouette."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle("Étape 3 – Sélection du k optimal (K-Means)",
                 fontsize=13, fontweight='bold')

    axes[0].plot(k_range, inertias, 'o-', color='#4C72B0')
    axes[0].set_xlabel("Nombre de clusters k")
    axes[0].set_ylabel("Inertie")
    axes[0].set_title("Méthode du coude (Elbow)")
    axes[0].spines[['top', 'right']].set_visible(False)

    axes[1].plot(k_range, silhouettes, 'o-', color='#55A868')
    axes[1].set_xlabel("Nombre de clusters k")
    axes[1].set_ylabel("Score de silhouette")
    axes[1].set_title("Score de silhouette")
    axes[1].spines[['top', 'right']].set_visible(False)

    plt.tight_layout()
    plt.savefig('etape3_kmeans_selection.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("  → Graphique sauvegardé : etape3_kmeans_selection.png")


# ── Test rapide ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    from data_generator  import generate_network_data
    from preprocessing   import pretraiter
    df = generate_network_data()
    X_scaled, X_pca, _ = pretraiter(df)
    results, Z = appliquer_clustering(X_scaled)
