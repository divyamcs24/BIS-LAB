import numpy as np

rng = np.random.default_rng(42)

def rastrigin(x):
    return 10 * len(x) + np.sum(x ** 2 - 10 * np.cos(2 * np.pi * x))

DIM, LOW, HIGH = 2, -5.12, 5.12

N_PARTICLES = 30
W = 0.7
C1 = 1.5
C2 = 1.5
ITERATIONS = 100
V_MAX = 0.2 * (HIGH - LOW)

pos = rng.uniform(LOW, HIGH, (N_PARTICLES, DIM))
vel = rng.uniform(-V_MAX, V_MAX, (N_PARTICLES, DIM))

fit = np.array([rastrigin(p) for p in pos])
pbest_pos, pbest_fit = pos.copy(), fit.copy()
g = np.argmin(pbest_fit)
gbest_pos, gbest_fit = pbest_pos[g].copy(), pbest_fit[g]

for it in range(1, ITERATIONS + 1):
    r1 = rng.random((N_PARTICLES, DIM))
    r2 = rng.random((N_PARTICLES, DIM))
    vel = (W * vel
           + C1 * r1 * (pbest_pos - pos)
           + C2 * r2 * (gbest_pos - pos))
    vel = np.clip(vel, -V_MAX, V_MAX)
    pos = np.clip(pos + vel, LOW, HIGH)
    fit = np.array([rastrigin(p) for p in pos])
    improved = fit < pbest_fit
    pbest_pos[improved] = pos[improved]
    pbest_fit[improved] = fit[improved]
    g = np.argmin(pbest_fit)
    if pbest_fit[g] < gbest_fit:
        gbest_pos, gbest_fit = pbest_pos[g].copy(), pbest_fit[g]
    if it == 1 or it % 10 == 0:
        print(f"Iteration {it:3d}: best fitness = {gbest_fit:.6e}, "
              f"best position = ({gbest_pos[0]:.6f}, {gbest_pos[1]:.6f})")

print("\nBest solution found:")
print(f"Position = ({gbest_pos[0]:.6e}, {gbest_pos[1]:.6e})")
print(f"Fitness  = {gbest_fit:.6e}")
