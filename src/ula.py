import numpy as np


class ULA:
    """
    Unudjasted Langevin Algorithm used to sample from Overdamped Langevin dynamics

    Based on:
    * https://metaphor.ethz.ch/x/2024/fs/401-4634-24L/lec/Lecture03.pdf
    * https://en.wikipedia.org/wiki/Metropolis-adjusted_Langevin_algorithm
    * https://pints.readthedocs.io/en/stable/mcmc_samplers/mala_mcmc.html#id3
    """
    def __init__(self, size, score_f, step_size) -> None:
        self.size = size
        self.score_f = score_f
        self.step_size = step_size

        self.noise_mean = np.zeros((size,))
        self.noise_cov = np.eye(size)

    def sample_step(self, x_t):
        n_samples = x_t.shape[0]

        noise = np.random.multivariate_normal(self.noise_mean, self.noise_cov, size=(n_samples,)).reshape(n_samples, -1)
        x_tp = x_t - self.step_size * self.score_f(x_t) + np.sqrt(2 * self.step_size) * noise

        return x_tp
    
    def sample(self, x_0, steps, save_steps=None):
        n_samples = x_0.shape[0]

        x = x_0
        trajectories = [] 
        for step in range(1, steps+1):
            x = self.sample_step(x)

            if save_steps is not None and step in save_steps:
                trajectories.append(x.reshape(n_samples, 1, -1))

        if save_steps is not None:
            return np.concatenate(trajectories, axis=1)
        else:
            return x
