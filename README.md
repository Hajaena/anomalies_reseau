# Mini-Projet L3 Data Science
## Détection d'anomalies réseau par Clustering

### Structure du projet
```
projet_anomalies_reseau/
├── main.py              # Point d'entrée — lance le pipeline complet
├── data_generator.py    # Génération / chargement des données réseau
├── exploration.py       # Étape 1 — statistiques descriptives & distributions
├── preprocessing.py     # Étape 2 — normalisation, corrélation, PCA
├── clustering.py        # Étape 3 — K-Means, Hiérarchique, DBSCAN
├── visualisation.py     # Étape 4 — scatter PCA & dendrogramme
├── anomalies.py         # Étape 5 — détection par vote (DBSCAN + IF + Z-score)
└── README.md
```

### Installation des dépendances
```bash
pip install numpy pandas matplotlib scikit-learn scipy
```

### Lancement
```bash
python main.py
```

### Graphiques générés
| Fichier | Contenu |
|---|---|
| `etape1_distributions.png` | Histogrammes des 5 variables |
| `etape2_pretraitement.png` | Heatmap corrélation + variance PCA |
| `etape3_kmeans_selection.png` | Méthode du coude + silhouette |
| `etape4_visualisation.png` | Clusters PCA + dendrogramme |
| `etape5_anomalies.png` | Anomalies détectées par 3 méthodes |

### Chaque fichier est testable indépendamment
```bash
python data_generator.py
python exploration.py
python preprocessing.py
python clustering.py
python visualisation.py
python anomalies.py
```
