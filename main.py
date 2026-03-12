"""
main.py
───────
Point d'entrée du projet.

Exécute le pipeline complet dans l'ordre :
  0. Génération des données
  1. Exploration
  2. Prétraitement
  3. Clustering
  4. Visualisation
  5. Détection d'anomalies
  6. Réponses aux questions d'analyse
"""

import numpy as np
import warnings
warnings.filterwarnings('ignore')

from data_generator import generate_network_data
from exploration    import explorer_donnees
from preprocessing  import pretraiter
from clustering     import appliquer_clustering
from visualisation  import visualiser_clusters
from anomalies      import detecter_anomalies


# ─────────────────────────────────────────────────────────────────
def questions_analyse(results, anomaly_flags):
    print("=" * 60)
    print("RÉPONSES AUX QUESTIONS D'ANALYSE")
    print("=" * 60)

    q1_km = len(np.unique(results['kmeans']))
    q1_db = len(set(results['dbscan'])) - (1 if -1 in results['dbscan'] else 0)
    print(f"\n1. Clusters identifiés : K-Means = {q1_km} | "
          f"Hiérarchique ≈ {q1_km} | DBSCAN = {q1_db}")

    print("""
2. Les méthodes donnent-elles les mêmes résultats ?
   ─ K-Means et la classification hiérarchique trouvent des clusters
     sphériques similaires car les données normalisées ont une structure
     compacte et bien séparée.
   ─ DBSCAN identifie en plus des points de bruit (−1) correspondant aux
     anomalies isolées, ce que les deux autres méthodes ne font pas.

3. Quels flux semblent anormaux ?
   ─ Points DBSCAN bruit : faible densité de voisins → comportement atypique.
   ─ Isolation Forest    : score d'anomalie élevé → flux très différents de la
                           masse principale.
   ─ Z-score > 3         : valeurs extrêmes sur au moins une variable
                           (ex. Bytes, Rate ou Connections).
   ─ Le consensus ≥ 2 méthodes renforce la confiance dans la détection.

4. Quelle méthode est la plus adaptée ?
   ─ DBSCAN est la plus adaptée pour la détection d'anomalies réseau car elle
     identifie naturellement les points isolés sans fixer a priori le nombre
     de clusters, et gère bien les formes non sphériques.
   ─ Isolation Forest est un excellent complément pour quantifier le niveau
     d'anomalie de chaque flux individuellement.

5. Comment améliorer la détection ?
   ─ Tuning des hyperparamètres : eps & min_samples (DBSCAN),
     contamination (Isolation Forest).
   ─ Utiliser un jeu de données réel (ex. KDD Cup 99, CICIDS 2017).
   ─ Ajouter des variables temporelles (heure, séquentialité des connexions).
   ─ Passer à un pipeline supervisé si des étiquettes sont disponibles.
   ─ Explorer des autoencodeurs (deep learning) pour la détection d'anomalies.
""")


# ─────────────────────────────────────────────────────────────────
def main():
    print("\n" + "━" * 60)
    print("  MINI-PROJET : DÉTECTION D'ANOMALIES RÉSEAU PAR CLUSTERING")
    print("━" * 60 + "\n")

    # 0. Données
    data = generate_network_data()

    # 1. Exploration
    explorer_donnees(data)

    # 2. Prétraitement
    X_scaled, X_pca, features = pretraiter(data)

    # 3. Clustering
    results, Z = appliquer_clustering(X_scaled)

    # 4. Visualisation
    visualiser_clusters(X_pca, results, Z)

    # 5. Détection d'anomalies
    anomaly_flags = detecter_anomalies(data, X_scaled, X_pca, results)

    # 6. Questions d'analyse
    questions_analyse(results, anomaly_flags)

    print("\n" + "=" * 60)
    print("  FIN DU PROJET — graphiques sauvegardés dans le dossier courant")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
