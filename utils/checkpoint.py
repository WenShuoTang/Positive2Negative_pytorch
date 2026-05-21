import torch



def save_checkpoint(
    model,
    optimizer,
    scheduler,
    epoch,
    path,
    ema=None,
):
    state = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "epoch": epoch,
    }

    if ema is not None:
        state["ema"] = ema.shadow.state_dict()

    torch.save(state, path)



def load_checkpoint(
    path,
    model,
    optimizer=None,
    scheduler=None,
    ema=None,
):
    ckpt = torch.load(path, map_location="cpu")

    model.load_state_dict(ckpt["model"])

    if optimizer is not None:
        optimizer.load_state_dict(ckpt["optimizer"])

    if scheduler is not None:
        scheduler.load_state_dict(ckpt["scheduler"])

    if ema is not None and "ema" in ckpt:
        ema.shadow.load_state_dict(ckpt["ema"])

    return ckpt.get("epoch", 0)