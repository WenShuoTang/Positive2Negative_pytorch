from models.nafnet import NAFNet



def build_model(config):
    model_type = config["model"]["type"]

    if model_type == "nafnet":
        return NAFNet(
            img_channel=config["model"]["in_channels"],
            width=config["model"]["width"],
        )

    raise ValueError(f"Unknown model type: {model_type}")