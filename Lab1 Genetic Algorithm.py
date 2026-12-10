import numpy as np

rng = np.random.default_rng(42)

def f(x):
    return x * np.sin(10 * np.pi * x) + 1.0

LOW, HIGH, BITS = -1.0, 2.0, 22

POP_SIZE = 30
CROSSOVER_RATE = 0.8
MUTATION_RATE = 0.01
GENERATIONS = 100

def decode(chrom):
    value = int("".join(map(str, chrom)), 2)
    return LOW + value * (HIGH - LOW) / (2 ** BITS - 1)

def fitness(pop):
    return np.array([f(decode(c)) for c in pop])

def tournament(pop, fit, k=3):
    idx = rng.choice(len(pop), k, replace=False)
    return pop[idx[np.argmax(fit[idx])]].copy()

def crossover(p1, p2):
    if rng.random() < CROSSOVER_RATE:
        pt = rng.integers(1, BITS)
        return (np.concatenate([p1[:pt], p2[pt:]]),
                np.concatenate([p2[:pt], p1[pt:]]))
    return p1.copy(), p2.copy()

def mutate(chrom):
    mask = rng.random(BITS) < MUTATION_RATE
    chrom[mask] = 1 - chrom[mask]
    return chrom

pop = rng.integers(0, 2, size=(POP_SIZE, BITS))
best_x, best_fit = None, -np.inf

for gen in range(1, GENERATIONS + 1):
    fit = fitness(pop)
    i = np.argmax(fit)
    if fit[i] > best_fit:
        best_fit, best_x = fit[i], decode(pop[i])
    if gen == 1 or gen % 10 == 0:
        print(f"Generation {gen:3d}: best x = {best_x:.6f}, "
              f"best f(x) = {best_fit:.6f}, avg f(x) = {fit.mean():.6f}")
    new_pop = [pop[i].copy()]
    while len(new_pop) < POP_SIZE:
        c1, c2 = crossover(tournament(pop, fit), tournament(pop, fit))
        new_pop.extend([mutate(c1), mutate(c2)])
    pop = np.array(new_pop[:POP_SIZE])

print("\nBest solution found:")
print(f"x = {best_x:.6f}")
print(f"f(x) = {best_fit:.6f}")
