from __future__ import annotations
import numpy as np


def generate_noise_field(num_vertices: int, max_rounds: int, noise_std: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    field = rng.normal(loc=0.0, scale=noise_std, size=(max_rounds, num_vertices))
    return np.clip(field, -0.9, 3.0)


def realized_consumption(nominal_consumption: float, noise_field: np.ndarray | None,
                          round_idx: int, vertex: int) -> float:

    if noise_field is None:
        return nominal_consumption
    r_idx = min(round_idx, noise_field.shape[0] - 1)  # safety clamp
    frac = noise_field[r_idx, vertex]
    return max(nominal_consumption * (1.0 + frac), 0.0)


if __name__ == "__main__":
    field = generate_noise_field(num_vertices=8, max_rounds=500, noise_std=0.15, seed=7)
    print(f"Noise field shape: {field.shape}")
    print(f"Mean fractional deviation: {field.mean():.4f} (should be close to 0)")
    print(f"Std of fractional deviation: {field.std():.4f} (should be close to 0.15)")
    print(f"Min/Max: {field.min():.3f} / {field.max():.3f}")

    # sanity check realized_consumption()
    print()
    print("realized_consumption(100.0, None, 0, 0) =", realized_consumption(100.0, None, 0, 0))
    print("realized_consumption(100.0, field, 0, 0) =", realized_consumption(100.0, field, 0, 0))
    print("Reproducibility check: same seed -> identical field?",
          np.array_equal(field, generate_noise_field(8, 500, 0.15, seed=7)))