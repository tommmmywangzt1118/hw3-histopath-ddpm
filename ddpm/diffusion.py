"""Gaussian diffusion: forward noising, epsilon-prediction loss, and samplers."""
import math

import torch
import torch.nn.functional as F


def make_betas(schedule, T):
    if schedule == "linear":
        return torch.linspace(1e-4, 0.02, T, dtype=torch.float64)
    if schedule == "cosine":  # Nichol & Dhariwal, 2021
        s = 0.008
        steps = torch.arange(T + 1, dtype=torch.float64) / T
        f = torch.cos((steps + s) / (1 + s) * math.pi / 2) ** 2
        return (1 - f[1:] / f[:-1]).clamp(max=0.999)
    raise ValueError(schedule)


class GaussianDiffusion:
    def __init__(self, T=1000, schedule="linear", device="cpu"):
        self.T = T
        betas = make_betas(schedule, T)
        alphas = 1 - betas
        abar = torch.cumprod(alphas, 0)
        abar_prev = torch.cat([torch.ones(1, dtype=torch.float64), abar[:-1]])
        to = lambda x: x.float().to(device)
        self.betas = to(betas)
        self.abar = to(abar)
        self.sqrt_abar = to(abar.sqrt())
        self.sqrt_1m_abar = to((1 - abar).sqrt())
        self.sqrt_recip_abar = to((1 / abar).sqrt())
        self.sqrt_recipm1_abar = to((1 / abar - 1).sqrt())
        # posterior q(x_{t-1} | x_t, x_0)
        post_var = betas * (1 - abar_prev) / (1 - abar)
        # post_var[0] == 0, so clip the log with post_var[1] as in Ho et al.
        self.post_logvar = to(torch.log(torch.cat([post_var[1:2], post_var[1:]])))
        self.post_c0 = to(betas * abar_prev.sqrt() / (1 - abar))
        self.post_ct = to((1 - abar_prev) * alphas.sqrt() / (1 - abar))

    @staticmethod
    def _gather(a, t):
        return a[t][:, None, None, None]

    def q_sample(self, x0, t, noise):
        return self._gather(self.sqrt_abar, t) * x0 + self._gather(self.sqrt_1m_abar, t) * noise

    def loss(self, model, x0):
        t = torch.randint(0, self.T, (x0.shape[0],), device=x0.device)
        noise = torch.randn_like(x0)
        return F.mse_loss(model(self.q_sample(x0, t, noise), t), noise)

    @torch.no_grad()
    def p_sample_loop(self, model, shape, device):
        """Ancestral DDPM sampling over all T steps."""
        x = torch.randn(shape, device=device)
        for i in reversed(range(self.T)):
            t = torch.full((shape[0],), i, device=device, dtype=torch.long)
            eps = model(x, t)
            x0 = (self._gather(self.sqrt_recip_abar, t) * x - self._gather(self.sqrt_recipm1_abar, t) * eps).clamp(-1, 1)
            mean = self._gather(self.post_c0, t) * x0 + self._gather(self.post_ct, t) * x
            if i > 0:
                x = mean + (0.5 * self._gather(self.post_logvar, t)).exp() * torch.randn_like(x)
            else:
                x = mean
        return x

    @torch.no_grad()
    def ddim_sample_loop(self, model, shape, device, steps=100, eta=0.0):
        """DDIM sampling (Song et al., 2021) on a strided subset of timesteps."""
        x = torch.randn(shape, device=device)
        ts = torch.linspace(self.T - 1, 0, steps, device=device).long()
        for j, i in enumerate(ts):
            t = torch.full((shape[0],), int(i), device=device, dtype=torch.long)
            ab = self.abar[i]
            ab_prev = self.abar[ts[j + 1]] if j + 1 < steps else torch.tensor(1.0, device=device)
            eps = model(x, t)
            x0 = ((x - (1 - ab).sqrt() * eps) / ab.sqrt()).clamp(-1, 1)
            eps = (x - ab.sqrt() * x0) / (1 - ab).sqrt()
            sigma = eta * ((1 - ab_prev) / (1 - ab) * (1 - ab / ab_prev)).sqrt()
            x = ab_prev.sqrt() * x0 + (1 - ab_prev - sigma ** 2).clamp(min=0).sqrt() * eps
            if j + 1 < steps:
                x = x + sigma * torch.randn_like(x)
        return x
