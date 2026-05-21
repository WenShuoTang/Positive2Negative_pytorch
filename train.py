import yaml
import torch

from torch.utils.data import DataLoader

from datasets.image_dataset import ImageDataset
from losses.p2n_loss import P2NLoss
from engine.trainer import Trainer
from engine.ema import EMA


from models.nafnet import NAFNet


def main():
    with open("configs/p2n.yaml", "r") as f:
        config = yaml.safe_load(f)

    device = "cuda"

    dataset = ImageDataset(
        config["dataset"]["train_dir"],
        config["train"]["patch_size"],
    )

    loader = DataLoader(
        dataset,
        batch_size=config["train"]["batch_size"],
        shuffle=True,
        num_workers=config["train"]["num_workers"],
        pin_memory=True,
        drop_last=True,
    )

    model = NAFNet().to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["optimizer"]["lr"],
        weight_decay=config["optimizer"]["weight_decay"],
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=len(loader) * config["train"]["epochs"],
        eta_min=config["scheduler"]["min_lr"],
    )

    criterion = P2NLoss(
        sigma=config["p2n"]["sigma"],
        gamma_start=config["p2n"]["gamma_start"],
        gamma_end=config["p2n"]["gamma_end"],
        total_steps=len(loader) * config["train"]["epochs"],
    )

    ema = EMA(model)

    trainer = Trainer(
        model,
        loader,
        optimizer,
        scheduler,
        criterion,
        ema,
        device,
        config,
    )

    for epoch in range(config["train"]["epochs"]):
        trainer.train_epoch()

        torch.save(
            {
                "model": model.state_dict(),
                "ema": ema.shadow.state_dict(),
            },
            f"checkpoints/checkpoint_{epoch}.pth",
        )


if __name__ == "__main__":
    main()