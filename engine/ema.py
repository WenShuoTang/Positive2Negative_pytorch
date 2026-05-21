import copy
import torch


class EMA:
    def __init__(self, model, decay=0.999):
        self.decay = decay

        self.shadow = copy.deepcopy(model).eval()

        for p in self.shadow.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def update(self, model):
        msd = model.state_dict()

        for k, v in self.shadow.state_dict().items():
            if k in msd:
                v.copy_(
                    v * self.decay
                    + msd[k] * (1 - self.decay)
                )