import numpy as np
import pandas as pd

def generate_network_data(n_samples: int = 4000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    per_class = n_samples // 4
    frames = []

    # 1. Normal
    frames.append(pd.DataFrame({
        "latency_ms": rng.normal(22, 6, per_class).clip(5, 60),
        "jitter_ms": rng.normal(3, 1.5, per_class).clip(0.5, 12),
        "packet_loss_pct": rng.uniform(0.0, 0.8, per_class),
        "bandwidth_mbps": rng.normal(750, 120, per_class).clip(350, 1000),
        "cpu_load_pct": rng.normal(35, 12, per_class).clip(5, 70),
        "retransmissions": rng.poisson(2, per_class),
        "label": "Normal",
    }))

    # 2. High Latency
    frames.append(pd.DataFrame({
        "latency_ms": rng.normal(185, 45, per_class).clip(100, 400),
        "jitter_ms": rng.normal(38, 12, per_class).clip(15, 90),
        "packet_loss_pct": rng.uniform(0.5, 3.0, per_class),
        "bandwidth_mbps": rng.normal(320, 90, per_class).clip(100, 600),
        "cpu_load_pct": rng.normal(72, 14, per_class).clip(40, 98),
        "retransmissions": rng.poisson(18, per_class),
        "label": "High Latency",
    }))

    # 3. Packet Loss
    frames.append(pd.DataFrame({
        "latency_ms": rng.normal(75, 25, per_class).clip(30, 180),
        "jitter_ms": rng.normal(22, 9, per_class).clip(8, 60),
        "packet_loss_pct": rng.uniform(4.5, 25.0, per_class),
        "bandwidth_mbps": rng.normal(210, 80, per_class).clip(40, 450),
        "cpu_load_pct": rng.normal(60, 15, per_class).clip(25, 95),
        "retransmissions": rng.poisson(65, per_class),
        "label": "Packet Loss",
    }))

    # 4. Network Failure
    frames.append(pd.DataFrame({
        "latency_ms": rng.normal(950, 120, per_class).clip(600, 1500),
        "jitter_ms": rng.normal(140, 40, per_class).clip(60, 300),
        "packet_loss_pct": rng.uniform(60.0, 100.0, per_class),
        "bandwidth_mbps": rng.uniform(0.0, 15.0, per_class),
        "cpu_load_pct": rng.normal(92, 6, per_class).clip(75, 100),
        "retransmissions": rng.poisson(220, per_class),
        "label": "Network Failure",
    }))

    df = pd.concat(frames, ignore_index=True)
    return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

if __name__ == "__main__":
    data = generate_network_data()
    output_path = "data/network_data.csv"
    data.to_csv(output_path, index=False)
    print(f"Dataset généré : {output_path} ({len(data)} lignes)")
    print(data["label"].value_counts())
