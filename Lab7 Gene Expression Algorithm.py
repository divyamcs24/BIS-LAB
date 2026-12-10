import numpy as np

rng = np.random.default_rng(42)

def f(x, y):
    return 21.5 + x * np.sin(4 * np.pi * x) + y * np.sin(20 * np.pi * y)

BOUNDS = [(-3.0, 12.1), (4.1, 5.8)]

POP_SIZE = 40
GENES_PER_VAR = 6
N_GENES = GENES_PER_VAR * len(BOUNDS)
MUTATION_RATE = 0.05
CROSSOVER_RATE = 0.8
GENERATIONS = 100

def express(genes):
    values = []
    for v, (lo, hi) in enumerate(BOUNDS):
        block = genes[v * GENES_PER_VAR:(v + 1) * GENES_PER_VAR]
        number = int("".join(map(str, block)))
        values.append(lo + (hi - lo) * number / (10 ** GENES_PER_VAR - 1))
    return values

def fitness(pop):
    return np.array([f(*express(g)) for g in pop])

def select(pop, fit):
    p = fit / fit.sum()
    return pop[rng.choice(len(pop), p=p)].copy()

def crossover(a, b):
    if rng.random() < CROSSOVER_RATE:
        i, j = sorted(rng.choice(range(1, N_GENES), 2, replace=False))
        a[i:j], b[i:j] = b[i:j].copy(), a[i:j].copy()
    return a, b

def mutate(g):
    mask = rng.random(N_GENES) < MUTATION_RATE
    g[mask] = rng.integers(0, 10, mask.sum())
    return g

pop = rng.integers(0, 10, (POP_SIZE, N_GENES))
best_genes, best_fit = None, -np.inf

for gen in range(1, GENERATIONS + 1):
    fit = fitness(pop)
    k = np.argmax(fit)
    if fit[k] > best_fit:
        best_fit, best_genes = fit[k], pop[k].copy()
    if gen == 1 or gen % 10 == 0:
        x, y = express(best_genes)
        print(f"Generation {gen:3d}: best f = {best_fit:.6f} at x = {x:.5f}, y = {y:.5f}")
    children = [best_genes.copy()]
    while len(children) < POP_SIZE:
        c1, c2 = crossover(select(pop, fit), select(pop, fit))
        children += [mutate(c1), mutate(c2)]
    pop = np.array(children[:POP_SIZE])

x, y = express(best_genes)
print("\nBest genotype :", "".join(map(str, best_genes)))
print(f"Phenotype     : x = {x:.6f}, y = {y:.6f}")
print(f"Best f(x, y)  : {best_fit:.6f}")
