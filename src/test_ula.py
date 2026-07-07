from ula import ULA

import numpy as np
import matplotlib.pyplot as plt
import scipy.stats

STEP_SIZE = 1e-5
STEPS = 33_000

INITIAL_SAMPLES = 10_000

def score(x):
    """Gradient of log-pdf for N(0, 1)"""
    return -x


# instantiate Langevin integrator
integrator = ULA(1, score, STEP_SIZE)





############################
############################
###                      ###
###          PDF         ###
###                      ###
############################
############################

# Approximate PDF of distribution modeled by Langevin dynamics
initial_samples = np.zeros((INITIAL_SAMPLES, 1))
x = integrator.sample(initial_samples, STEPS)
pdf, edges = np.histogramdd(x, bins=40, density=True)
edges = edges[0]

# Plot PDF
fig, ax = plt.subplots()
ax.bar(edges[:-1], pdf, width=np.diff(edges), edgecolor="black", align="edge")

# Plot actual distribution
xs = np.linspace(-5, 5, 1000)
ax.plot(xs, scipy.stats.norm.pdf(xs))

ax.set_xlabel("X")
ax.set_ylabel("f(X)")
ax.set_title("Probability density function for distribution modeled by Langevin dynamics")

plt.show()
plt.close()









##############################
##############################
###                        ###
###  SURVIVAL PROBABILITY  ###
###                        ###
##############################
##############################

# Calculate survival probability
s_range = [-1, 1] # region of interest
save_steps = np.arange(1_000, STEPS+1, 1_000).tolist() # save samples each 1000 steps

initial_samples = np.zeros((INITIAL_SAMPLES, 1))
x = integrator.sample(initial_samples, STEPS, save_steps=save_steps)

# number of particles inside a region / number of all particles
survival_pr = [np.count_nonzero((x[:, i, 0] > s_range[0]) & (x[:, i, 0] < s_range[1])) / x[:, i, 0].shape[0] for i in range(len(save_steps))]

plt.plot(np.array(save_steps) * STEP_SIZE, survival_pr)

plt.xlabel("t")
plt.ylabel("S(t)")
plt.title(f"Survival probability in range [{s_range[0]}, {s_range[1]}]")

plt.show()
plt.close()
