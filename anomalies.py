"""
anomalies.py
────────────
Étape 5 : Détection d'anomalies par vote entre plusieurs méthodes.

Méthodes utilisées :
  1. DBSCAN   – points de bruit (label = −1)
  2. Isolation Forest – score d'anomalie
  3. Z-score  – valeurs extrêmes (|z| > 3)

Un flux est marqué « suspect » si ≥ 2 méthodes le signalent.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from scipy.stats import zscore


FEATURES = ['Packets', 'Duration', 'Bytes', 'Rate', 'Connections']


def detecter_anomalies(data, X_scaled, X_pca, results):
    """
    Identifie les flux suspects par consensus de trois méthodes.

    Paramètres
    ----------
    data     : DataFrame pandas original
    X_scaled : array normalisé
    X_pca    : projection PCA 2D
    results  : dict de labels issu du clustering

    Retourne
    --------
    anomaly_flags : DataFrame avec les colonnes de votes et le flag final
    """
    print("=" * 60)
    print("ÉTAPE 5 : DÉTECTION D'ANOMALIES")
    print("=" * 60)

    flags = pd.DataFrame(index=data.index)

    # ── Méthode 1 : DBSCAN bruit ──────────────────────────────────
    flags['dbscan_noise'] = (results['dbscan'] == -1).astype(int)
    print(f"\n• DBSCAN    – points bruit        : {flags['dbscan_noise'].sum()}")

    # ── Méthode 2 : Isolation Forest ──────────────────────────────
    iso      = IsolationForest(contamination=0.1, random_state=42)
    iso_pred = iso.fit_predict(X_scaled)
    flags['isolation_forest'] = (iso_pred == -1).astype(int)
    print(f"• Isolation Forest – anomalies    : {flags['isolation_forest'].sum()}")

    # ── Méthode 3 : Z-score ───────────────────────────────────────
    z        = np.abs(zscore(X_scaled))
    flags['zscore'] = (z > 3).any(axis=1).astype(int)
    print(f"• Z-score (|z| > 3) – anomalies  : {flags['zscore'].sum()}")

    # ── Consensus ─────────────────────────────────────────────────
    flags['votes']             = flags.sum(axis=1)
    flags['anomaly_consensus'] = (flags['votes'] >= 2).astype(int)
    n_suspects = flags['anomaly_consensus'].sum()
    print(f"\n✔ Suspects (≥ 2 méthodes) : {n_suspects} flux\n")

    # ── Aperçu des flux suspects ───────────────────────────────────
    idx          = flags[flags['anomaly_consensus'] == 1].index
    suspect_data = data.loc[idx, FEATURES + ['Label']].copy()
    suspect_data['Votes'] = flags.loc[idx, 'votes'].values
    print("Aperçu des flux suspects :")
    print(suspect_data.head(10).to_string())

    _plot_anomalies(X_pca, flags)

    return flags


def _plot_anomalies(X_pca, flags):
    """Scatter PCA pour chaque méthode de détection."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle("Étape 5 – Détection d'anomalies",
                 fontsize=14, fontweight='bold')

    methodes = [
        ('dbscan_noise',      'DBSCAN – bruit',       '#DD8452'),
        ('isolation_forest',  'Isolation Forest',     '#C44E52'),
        ('anomaly_consensus', 'Consensus (≥ 2 votes)', '#8B0000'),
    ]

    for ax, (col, title, c_ano) in zip(axes, methodes):
        mask_ok  = flags[col] == 0
        mask_ano = flags[col] == 1

        ax.scatter(X_pca[mask_ok,  0], X_pca[mask_ok,  1],
                   c='#AEC6E8', alpha=0.5, s=15,
                   label=f'Normal ({mask_ok.sum()})', edgecolors='none')
        ax.scatter(X_pca[mask_ano, 0], X_pca[mask_ano, 1],
                   c=c_ano, alpha=0.9, s=45,
                   label=f'Anomalie ({mask_ano.sum()})',
                   edgecolors='black', linewidths=0.4, marker='X')

        ax.set_title(title, fontweight='bold')
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.legend(fontsize=8)
        ax.spines[['top', 'right']].set_visible(False)

    plt.tight_layout()
    plt.savefig('etape5_anomalies.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("\n→ Graphique sauvegardé : etape5_anomalies.png")


# ── Test rapide ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    from data_generator import generate_network_data
    from preprocessing  import pretraiter
    from clustering     import appliquer_clustering
    df = generate_network_data()
    X_scaled, X_pca, _ = pretraiter(df)
    results, _         = appliquer_clustering(X_scaled)
    flags              = detecter_anomalies(df, X_scaled, X_pca, results)
