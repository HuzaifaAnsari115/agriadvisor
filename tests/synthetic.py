"""SYNTHETIC stand-in data for unit tests only (NOT the real dataset, never used for results).
Per-crop means are rough values; rows are Gaussian around them."""
import numpy as np
import pandas as pd

PROFILES = {  # N, P, K, temperature, humidity, ph, rainfall
    "rice": (80, 48, 40, 23.7, 82, 6.4, 236), "maize": (78, 48, 20, 22.4, 65, 6.2, 85),
    "chickpea": (40, 68, 80, 18.9, 17, 7.3, 80), "kidneybeans": (21, 68, 20, 20.1, 22, 5.75, 106),
    "pigeonpeas": (21, 68, 20, 27.7, 48, 5.8, 149), "mothbeans": (21, 48, 20, 28.2, 53, 6.8, 51),
    "mungbean": (21, 48, 20, 28.5, 85, 6.7, 48), "blackgram": (40, 68, 20, 30.0, 65, 7.1, 68),
    "lentil": (19, 68, 20, 24.5, 65, 6.9, 46), "pomegranate": (19, 19, 40, 21.8, 90, 6.4, 108),
    "banana": (100, 82, 50, 27.4, 80, 6.0, 105), "mango": (20, 27, 30, 31.2, 50, 5.8, 95),
    "grapes": (23, 133, 200, 23.8, 82, 6.0, 70), "watermelon": (100, 17, 50, 25.6, 85, 6.5, 50),
    "muskmelon": (100, 17, 50, 28.7, 92, 6.4, 25), "apple": (21, 134, 200, 22.6, 92, 5.9, 113),
    "orange": (20, 10, 10, 22.8, 92, 7.0, 110), "papaya": (50, 59, 50, 33.7, 92, 6.7, 142),
    "coconut": (22, 17, 31, 27.4, 95, 6.0, 175), "cotton": (118, 46, 20, 24.0, 80, 6.9, 80),
    "jute": (78, 47, 40, 25.0, 80, 6.7, 175), "coffee": (101, 29, 30, 25.5, 59, 6.8, 158),
}


def make_synthetic(n_per_crop: int = 100, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for crop, m in PROFILES.items():
        std = np.array([4, 4, 3, 1.5, 3, 0.3, 0.1 * m[6] + 4])
        x = rng.normal(m, std, size=(n_per_crop, 7)).clip(0, None)
        x[:, 4] = x[:, 4].clip(0, 100)
        d = pd.DataFrame(x, columns=["N", "P", "K", "temperature", "humidity", "ph", "rainfall"])
        d[["N", "P", "K"]] = d[["N", "P", "K"]].round().astype(int)
        d["label"] = crop
        rows.append(d)
    return pd.concat(rows, ignore_index=True)
