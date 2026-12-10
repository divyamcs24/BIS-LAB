import numpy as np

rng = np.random.default_rng(42)

N_CITIES = 15
cities = rng.uniform(0, 100, (N_CITIES, 2))
dist = np.linalg.norm(cities[:, None, :] - cities[None, :, :], axis=2)
np.fill_diagonal(dist, np.inf)
heuristic = 1.0 / dist

N_ANTS = 20
ALPHA = 1.0
BETA = 5.0
RHO = 0.5
Q = 100.0
TAU0 = 1.0
ITERATIONS = 100
pheromone = np.full((N_CITIES, N_CITIES), TAU0)

def tour_length(tour):
    return sum(dist[tour[i], tour[(i + 1) % N_CITIES]] for i in range(N_CITIES))

def construct_tour():
    tour = [rng.integers(N_CITIES)]
    unvisited = set(range(N_CITIES)) - {tour[0]}
    while unvisited:
        cur = tour[-1]
        cand = np.array(sorted(unvisited))
        w = (pheromone[cur, cand] ** ALPHA) * (heuristic[cur, cand] ** BETA)
        nxt = rng.choice(cand, p=w / w.sum())
        tour.append(nxt)
        unvisited.remove(nxt)
    return tour

best_tour, best_len = None, np.inf

for it in range(1, ITERATIONS + 1):
    tours = [construct_tour() for _ in range(N_ANTS)]
    lengths = [tour_length(t) for t in tours]
    pheromone *= (1 - RHO)
    for t, L in zip(tours, lengths):
        for i in range(N_CITIES):
            a, b = t[i], t[(i + 1) % N_CITIES]
            pheromone[a, b] += Q / L
            pheromone[b, a] += Q / L
    k = int(np.argmin(lengths))
    if lengths[k] < best_len:
        best_len, best_tour = lengths[k], tours[k]
    if it == 1 or it % 10 == 0:
        print(f"Iteration {it:3d}: best tour length = {best_len:.4f}")

print("\nCity coordinates:")
for i, (x, y) in enumerate(cities):
    print(f"  City {i}: ({x:6.2f}, {y:6.2f})")
print("\nBest tour  :", " -> ".join(map(str, best_tour + [best_tour[0]])))
print(f"Tour length: {best_len:.4f}")
