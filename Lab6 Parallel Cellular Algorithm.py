import numpy as np

rng = np.random.default_rng(42)

def himmelblau(p):
    x, y = p[..., 0], p[..., 1]
    return (x ** 2 + y - 11) ** 2 + (x + y ** 2 - 7) ** 2

LOW, HIGH = -5.0, 5.0

GRID = 10
ITERATIONS = 50
LEARN = 0.5
NOISE = 0.1
NEIGHBOURS = [(-1, -1), (-1, 0), (-1, 1), (0, -1),
              (0, 1), (1, -1), (1, 0), (1, 1)]

cells = rng.uniform(LOW, HIGH, (GRID, GRID, 2))

def best_neighbour(cells, fit):
    best_pos, best_fit = cells.copy(), np.full(fit.shape, np.inf)
    for dr, dc in NEIGHBOURS:
        n_pos = np.roll(cells, (dr, dc), axis=(0, 1))
        n_fit = np.roll(fit, (dr, dc), axis=(0, 1))
        better = n_fit < best_fit
        best_pos[better], best_fit[better] = n_pos[better], n_fit[better]
    return best_pos

best_val, best_sol = np.inf, None

for it in range(1, ITERATIONS + 1):
    fit = himmelblau(cells)
    k = np.unravel_index(np.argmin(fit), fit.shape)
    if fit[k] < best_val:
        best_val, best_sol = fit[k], cells[k].copy()
    nb = best_neighbour(cells, fit)
    r = rng.random((GRID, GRID, 1))
    trial = cells + LEARN * r * (nb - cells) + NOISE * rng.normal(size=cells.shape)
    trial = np.clip(trial, LOW, HIGH)
    improve = himmelblau(trial) < fit
    cells[improve] = trial[improve]
    if it == 1 or it % 10 == 0:
        print(f"Iteration {it:3d}: best fitness = {best_val:.6e}, "
              f"mean fitness = {fit.mean():.4f}")

fit = himmelblau(cells)
found = {(round(float(x), 1), round(float(y), 1))
         for (x, y), v in zip(cells.reshape(-1, 2), fit.ravel()) if v < 1e-2}

print("\nBest solution found:")
print(f"(x, y) = ({best_sol[0]:.6f}, {best_sol[1]:.6f})")
print(f"f(x, y) = {best_val:.6e}")
print("Minima occupied by cells (rounded):", sorted(found))
