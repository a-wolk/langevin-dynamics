import numpy as np
import scipy.linalg


class BBK:
    """
    Brünger-Brooks-Karplus method used to sample from Langevin dynamics.

    Additional assumptions:
    - Mass = 1
    - Initial Velocity = 0
    
    Based on:
    * https://pubs.aip.org/aip/jcp/article/114/5/2090/444536/Langevin-stabilization-of-molecular-dynamics?__cf_chl_f_tk=0cdyEl_mjoFusDQOoYPnXCOpvwK2OakvHgxXoeTAHfw-1783442655-1.0.1.1-NCCljtxy73e6NFFY59iIvaKz8bx3N.N58m_o5mivfFw
    """
    def __init__(self, size, score_f, step_size, gamma, k_B_T) -> None:
        self.size = size
        self.score_f = score_f
        self.step_size = step_size
        self.gamma = gamma
        self.k_B_T = k_B_T
        
        self.M = np.eye(self.size)
        self.M_inv = np.eye(self.size) # np.linalg.inv(self.M)
        self.M_h = scipy.linalg.sqrtm(self.M)

        self.noise_scale = np.sqrt(2 * self.gamma * self.k_B_T / self.step_size)
        self.noise_mean = np.zeros((size,))
        self.noise_cov = np.eye(size)

    def __calculate_r(self, n_samples):
        noise = np.random.multivariate_normal(self.noise_mean, self.noise_cov, size=(n_samples,)).reshape(n_samples, -1)
        return self.noise_scale * self.M_h * noise

    def sample_step(self, x_t, v_t, r_t):
        n_samples = x_t.shape[0]

        # V^{t + 1/2}
        v_th = (1 - 1/2 * self.gamma * self.step_size) * v_t + 1/2 * self.step_size * self.M_inv * (self.score_f(x_t) + r_t)
        
        # X^{t+1}
        x_tp = x_t + self.step_size * v_th

        # R^{t + 1}
        r_tp = self.__calculate_r(n_samples)

        # V^{t+1}
        v_tp = (v_th + 1/2 * self.step_size * self.M_inv * (self.score_f(x_tp) + r_tp)) / (1 + 1/2 * self.gamma * self.step_size)

        return x_tp, v_tp, r_tp
    
    def sample(self, x_0, steps, save_steps=None):
        n_samples = x_0.shape[0]

        x = x_0
        v = np.zeros(x.shape)
        r = self.__calculate_r(n_samples)

        trajectories = [] 
        for step in range(1, steps+1):
            x, v, r = self.sample_step(x, v, r)

            if save_steps is not None and step in save_steps:
                trajectories.append(x.reshape(n_samples, 1, -1))

        if save_steps is not None:
            return np.concatenate(trajectories, axis=1)
        else:
            return x
