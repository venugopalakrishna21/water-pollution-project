"""
generate_data.py — Synthetic wastewater dataset generator
Team Pootugallu (CINTEL & NWC)

Generates 3000 rows (1000 per class) with realistic industrial wastewater ranges.
"""

import numpy as np
import pandas as pd

np.random.seed(42)

N_PER_CLASS = 1000


def generate_safe(n: int) -> pd.DataFrame:
    """Safe water: well within regulatory limits."""
    return pd.DataFrame({
        "pH": np.random.uniform(6.5, 8.5, n),
        "TDS": np.random.uniform(100, 500, n),
        "DO": np.random.uniform(6, 9, n),
        "Temperature": np.random.uniform(20, 28, n),
        "BOD": np.random.uniform(1, 5, n),
        "COD": np.random.uniform(20, 60, n),
        "Label": "Safe",
    })


def generate_moderate(n: int) -> pd.DataFrame:
    """Moderate water: borderline parameters requiring attention."""
    # pH either low-side or high-side of normal
    ph_low = np.random.uniform(5.5, 6.5, n // 2)
    ph_high = np.random.uniform(8.5, 9.5, n - n // 2)
    ph = np.concatenate([ph_low, ph_high])
    np.random.shuffle(ph)

    return pd.DataFrame({
        "pH": ph,
        "TDS": np.random.uniform(500, 1200, n),
        "DO": np.random.uniform(3, 6, n),
        "Temperature": np.random.uniform(28, 36, n),
        "BOD": np.random.uniform(5, 20, n),
        "COD": np.random.uniform(60, 200, n),
        "Label": "Moderate",
    })


def generate_critical(n: int) -> pd.DataFrame:
    """Critical water: dangerous levels requiring immediate treatment."""
    # pH either very acidic or very alkaline
    ph_low = np.random.uniform(2.0, 5.5, n // 2)
    ph_high = np.random.uniform(9.5, 13.0, n - n // 2)
    ph = np.concatenate([ph_low, ph_high])
    np.random.shuffle(ph)

    return pd.DataFrame({
        "pH": ph,
        "TDS": np.random.uniform(1200, 3000, n),
        "DO": np.random.uniform(0.5, 3, n),
        "Temperature": np.random.uniform(36, 50, n),
        "BOD": np.random.uniform(20, 80, n),
        "COD": np.random.uniform(200, 600, n),
        "Label": "Critical",
    })


def main():
    print("[*] Generating synthetic wastewater dataset...")

    df_safe = generate_safe(N_PER_CLASS)
    df_mod = generate_moderate(N_PER_CLASS)
    df_crit = generate_critical(N_PER_CLASS)

    df = pd.concat([df_safe, df_mod, df_crit], ignore_index=True)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)  # shuffle

    # Round for cleaner CSV
    df["pH"] = df["pH"].round(2)
    df["TDS"] = df["TDS"].round(1)
    df["DO"] = df["DO"].round(2)
    df["Temperature"] = df["Temperature"].round(1)
    df["BOD"] = df["BOD"].round(1)
    df["COD"] = df["COD"].round(1)

    df.to_csv("wastewater.csv", index=False)

    print(f"[OK] Dataset saved: wastewater.csv ({len(df)} rows)")
    print(f"\nClass distribution:\n{df['Label'].value_counts().to_string()}")
    print(f"\nSample rows:\n{df.head(10).to_string()}")


if __name__ == "__main__":
    main()
