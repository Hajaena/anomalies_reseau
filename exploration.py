"""
exploration.py
──────────────
Étape 1 : Exploration et visualisation des données réseau.
"""

import matplotlib.pyplot as plt


FEATURES = ['Packets', 'Duration', 'Bytes', 'Rate', 'Connections']
COLORS   = ['#4C72B0', '#DD8452', '#55A868', '#C44E52', '#8172B2']


def explorer_donnees(data):
    """
    Affiche les statistiques descriptives et la distribution
    de chaque variable du jeu de données.

    Paramètres
    ----------
    data : DataFrame pandas (colonnes FEATURES + 'Label')
    """
    print("=" * 60)
    print("ÉTAPE 1 : EXPLORATION DES DONNÉES")
    print("=" * 60)

    print(f"\nDimensions : {data.shape[0]} flux × {len(FEATURES)} variables")
    print("\nAperçu des données :")
    print(data[FEATURES].head())

    print("\nStatistiques descriptives :")
    print(data[FEATURES].describe().round(2))

    print("\nRépartition des labels :")
    print(data['Label'].value_counts())

    _plot_distributions(data)


def _plot_distributions(data):
    """Histogrammes de distribution pour chaque variable."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    fig.suptitle("Étape 1 – Distribution des variables réseau",
                 fontsize=15, fontweight='bold')

    for col, ax, c in zip(FEATURES, axes.flat, COLORS):
        ax.hist(data[col], bins=40, color=c, edgecolor='white', alpha=0.85)
        ax.set_title(col, fontweight='bold')
        ax.set_xlabel("Valeur")
        ax.set_ylabel("Fréquence")
        ax.spines[['top', 'right']].set_visible(False)

    axes.flat[-1].axis('off')
    plt.tight_layout()
    plt.savefig('etape1_distributions.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("\n→ Graphique sauvegardé : etape1_distributions.png")


# ── Test rapide ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    from data_generator import generate_network_data
    df = generate_network_data()
    explorer_donnees(df)
