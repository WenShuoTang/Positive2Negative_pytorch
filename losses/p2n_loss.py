import torch
import torch.nn as nn


class P2NLoss(nn.Module):
    def __init__(
        self,
        sigma=0.75,
        gamma_start=2.0,
        gamma_end=1.5,
        total_steps=100000,
    ):
        super().__init__()

        self.sigma = sigma
        self.gamma_start = gamma_start
        self.gamma_end = gamma_end
        self.total_steps = total_steps

    def current_gamma(self, step):
        ratio = min(step / self.total_steps, 1.0)

        gamma = (
            self.gamma_start * (1 - ratio)
            + self.gamma_end * ratio
        )

        return gamma

    def sample_sigma(self, shape, device):
        return torch.normal(
            mean=1.0,
            std=self.sigma,
            size=shape,
            device=device,
        )

    def forward(self, model, y, step):
        x_hat = model(y)

        n_hat = y - x_hat

        sigma_p = self.sample_sigma(
            (y.size(0), 1, 1, 1),
            y.device,
        )

        sigma_n = self.sample_sigma(
            (y.size(0), 1, 1, 1),
            y.device,
        )

        y_p = x_hat + sigma_p * n_hat
        y_n = x_hat - sigma_n * n_hat

        x_p = model(y_p)
        x_n = model(y_n)

        gamma = self.current_gamma(step)

        loss = torch.mean(
            (torch.abs(x_p - x_n) + 1e-8) ** gamma
        )

        return loss