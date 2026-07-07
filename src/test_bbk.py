from bbk import BBK

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation

STEP_SIZE = 1e-5
STEPS = 500_000

INITIAL_SAMPLES = 10_000

def score(x):
    """Spring force potential"""
    return -5*x


# instantiate Langevin integrator
integrator = BBK(1, score, STEP_SIZE, 1, 1)





############################
############################
###                      ###
###          PDF         ###
###                      ###
############################
############################

# Approximate PDF of distribution modeled by Langevin dynamics
save_steps = np.arange(5_000, STEPS+1, 5_000).tolist() # save samples each 5000 steps

initial_samples = np.zeros((INITIAL_SAMPLES, 1)) + 2 # start not in equilubrium
x = integrator.sample(initial_samples, STEPS, save_steps=save_steps)


fig, ax = plt.subplots()

pdf, edges = np.histogramdd(x[:, 0, 0], bins=30, density=True)
edges = edges[0]

bar = ax.bar(edges[:-1], pdf, width=np.diff(edges), edgecolor="black", align="edge")

ax.set_xlabel("X")
ax.set_ylabel("f(X)")
ax.set_title(f"Probability density function for distribution modeled by Langevin dynamics [t = {0}]")

ax.set_xlim(-5, 5)

def update(frame):
    pdf, edges = np.histogramdd(x[:, frame, 0], bins=30, density=True)
    edges = edges[0]

    ax.set_ylim(0, np.max(pdf) * 1.5)
    ax.set_title(f"Probability density function for distribution modeled by Langevin dynamics [t = {save_steps[frame] * STEP_SIZE:.2f}]")

    for rect, y, l_edge, width in zip(bar, pdf, edges[:-1], np.diff(edges)):
        rect.set_height(y)
        rect.set_x(l_edge)
        rect.set_width(width)


anim = animation.FuncAnimation(fig, update, frames=len(save_steps), interval=100, blit=False)
plt.show()
