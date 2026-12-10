import numpy as np

rng = np.random.default_rng(42)

def rastrigin(x):
    return 10 * len(x) + np.sum(x ** 2 - 10 * np.cos(2 * np.pi * x))

DIM, LOW, HIGH = 5, -5.12, 5.12

N_WOLVES = 30
ITERATIONS = 300

wolves = rng.uniform(LOW, HIGH, (N_WOLVES, DIM))

def leaders(pack):
    fit = np.array([rastrigin(w) for w in pack])
    order = np.argsort(fit)
    return [pack[i].copy() for i in order[:3]], fit[order[0]]

(alpha, beta, delta), alpha_fit = leaders(wolves)

for it in range(1, ITERATIONS + 1):
    a = 2 - 2 * (it - 1) / ITERATIONS
    new_pos = np.zeros_like(wolves)
    for leader in (alpha, beta, delta):
        r1 = rng.random((N_WOLVES, DIM))
        r2 = rng.random((N_WOLVES, DIM))
        A = 2 * a * r1 - a
        C = 2 * r2
        D = np.abs(C * leader - wolves)
        new_pos += leader - A * D
    wolves = np.clip(new_pos / 3, LOW, HIGH)
    (c_alpha, c_beta, c_delta), c_fit = leaders(np.vstack([wolves, alpha, beta, delta]))
    alpha, beta, delta, alpha_fit = c_alpha, c_beta, c_delta, c_fit
    if it == 1 or it % 30 == 0:
        print(f"Iteration {it:3d}: alpha fitness = {alpha_fit:.6e}")

print("\nBest solution (alpha wolf):")
print("Position =", ", ".join(f"{v:.6e}" for v in alpha))
print(f"Fitness  = {alpha_fit:.6e}")
