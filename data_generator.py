import numpy as np
import pandas as pd

def generate_network_data(n_normal=300, n_attack=30, n_anomaly=20, seed=42,
                          save_path='network_flows.csv'):

    np.random.seed(seed)

    # Trafic normal
    normal = pd.DataFrame({
        'Packets':     np.random.normal(50,   10,   n_normal),
        'Duration':    np.random.normal(2.0,  0.5,  n_normal),
        'Bytes':       np.random.normal(5000, 800,  n_normal),
        'Rate':        np.random.normal(100,  20,   n_normal),
        'Connections': np.random.normal(10,   3,    n_normal),
        'Label': 'normal'
    })

    # Trafic d'attaque (DDoS)
    attack = pd.DataFrame({
        'Packets':     np.random.normal(500,   50,   n_attack),
        'Duration':    np.random.normal(0.1,   0.05, n_attack),
        'Bytes':       np.random.normal(50000, 5000, n_attack),
        'Rate':        np.random.normal(1000,  100,  n_attack),
        'Connections': np.random.normal(200,   30,   n_attack),
        'Label': 'attack'
    })

    # Anomalies isolées
    anomaly = pd.DataFrame({
        'Packets':     np.random.uniform(200, 800, n_anomaly),
        'Duration':    np.random.uniform(10,  50,  n_anomaly),
        'Bytes':       np.random.uniform(1e5, 5e5, n_anomaly),
        'Rate':        np.random.uniform(500, 2000, n_anomaly),
        'Connections': np.random.uniform(50,  300,  n_anomaly),
        'Label': 'anomaly'
    })

    df = (pd.concat([normal, attack, anomaly], ignore_index=True)
            .sample(frac=1, random_state=seed)
            .reset_index(drop=True))

    df.to_csv(save_path, index=False)
    print(f"✔ Données générées : {len(df)} flux → '{save_path}'")
    return df


def load_network_data(path='network_flows.csv'):
    """Charge un fichier CSV de flux réseau existant."""
    df = pd.read_csv(path)
    print(f"✔ Données chargées : {df.shape[0]} flux × {df.shape[1]} colonnes")
    return df


# ── Test rapide ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    df = generate_network_data()
    print(df.head())
