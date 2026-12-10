import math
import numpy as np

rng = np.random.default_rng(42)

def sphere(x):
    return np.sum(x ** 2)

DIM, LOW, HIGH = 5, -10.0, 10.0

N_NESTS = 25
PA = 0.25
ITERATIONS = 200
ALPHA = 0.5
LEVY_BETA = 1.5

def levy_flight(size):
    num = math.gamma(1 + LEVY_BETA) * math.sin(math.pi * LEVY_BETA / 2)
    den = math.gamma((1 + LEVY_BETA) / 2) * LEVY_BETA * 2 ** ((LEVY_BETA - 1) / 2)
    sigma = (num / den) ** (1 / LEVY_BETA)
    u = rng.normal(0, sigma, size)
    v = rng.normal(0, 1, size)
    return u / np.abs(v) ** (1 / LEVY_BETA)

nests = rng.uniform(LOW, HIGH, (N_NESTS, DIM))
fit = np.array([sphere(n) for n in nests])
b = np.argmin(fit)
best_nest, best_fit = nests[b].copy(), fit[b]

for it in range(1, ITERATIONS + 1):
    step = ALPHA * levy_flight((N_NESTS, DIM)) * (nests - best_nest)
    new = np.clip(nests + step * rng.normal(size=(N_NESTS, DIM)), LOW, HIGH)
    new_fit = np.array([sphere(n) for n in new])
    j = rng.permutation(N_NESTS)
    better = new_fit < fit[j]
    nests[j[better]], fit[j[better]] = new[better], new_fit[better]
    n_abandon = int(PA * N_NESTS)
    worst = np.argsort(fit)[-n_abandon:]
    nests[worst] = rng.uniform(LOW, HIGH, (n_abandon, DIM))
    fit[worst] = [sphere(n) for n in nests[worst]]
    b = np.argmin(fit)
    if fit[b] < best_fit:
        best_nest, best_fit = nests[b].copy(), fit[b]
    if it == 1 or it % 20 == 0:
        print(f"Iteration {it:3d}: best fitness = {best_fit:.6e}")

print("\nBest solution found:")
print("Position =", np.round(best_nest, 6))
print(f"Fitness  = {best_fit:.6e}")
