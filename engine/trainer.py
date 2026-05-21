import torch
from tqdm import tqdm
from torch.cuda.amp import autocast
from torch.cuda.amp import GradScaler


class Trainer:
    def __init__(
        self,
        model,
        loader,
        optimizer,
        scheduler,
        criterion,
        ema,
        device,
        config,
    ):
        self.model = model
        self.loader = loader
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.criterion = criterion
        self.ema = ema
        self.device = device
        self.config = config

        self.scaler = GradScaler(
            enabled=config["amp"]
        )

        self.global_step = 0

    def train_epoch(self):
        self.model.train()

        pbar = tqdm(self.loader)

        for batch in pbar:
            y = batch.to(self.device)

            self.optimizer.zero_grad(set_to_none=True)

            with autocast(enabled=self.config["amp"]):
                loss = self.criterion(
                    self.model,
                    y,
                    self.global_step,
                )

            self.scaler.scale(loss).backward()

            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                1.0,
            )

            self.scaler.step(self.optimizer)
            self.scaler.update()

            self.scheduler.step()

            if self.ema is not None:
                self.ema.update(self.model)

            self.global_step += 1

            pbar.set_description(
                f"loss={loss.item():.6f}"
            )