import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleGate(nn.Module):
    def forward(self, x):
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2


class LayerNorm2d(nn.Module):
    def __init__(self, channels, eps=1e-6):
        super().__init__()

        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, x):
        mean = x.mean(1, keepdim=True)
        var = (x - mean).pow(2).mean(1, keepdim=True)

        x = (x - mean) / torch.sqrt(var + self.eps)

        return x * self.weight[:, None, None] + self.bias[:, None, None]


class NAFBlock(nn.Module):
    def __init__(self, c):
        super().__init__()

        dw_channel = c * 2

        self.norm1 = LayerNorm2d(c)

        self.conv1 = nn.Conv2d(c, dw_channel, 1)

        self.conv2 = nn.Conv2d(
            dw_channel,
            dw_channel,
            3,
            padding=1,
            groups=dw_channel,
        )

        self.sg = SimpleGate()

        self.sca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dw_channel // 2, dw_channel // 2, 1),
        )

        self.conv3 = nn.Conv2d(dw_channel // 2, c, 1)

        self.beta = nn.Parameter(torch.zeros((1, c, 1, 1)))

        ffn_channel = c * 2

        self.norm2 = LayerNorm2d(c)

        self.conv4 = nn.Conv2d(c, ffn_channel, 1)

        self.conv5 = nn.Conv2d(ffn_channel // 2, c, 1)

        self.gamma = nn.Parameter(torch.zeros((1, c, 1, 1)))

    def forward(self, inp):
        x = inp

        x = self.norm1(x)

        x = self.conv1(x)
        x = self.conv2(x)
        x = self.sg(x)

        x = x * self.sca(x)

        x = self.conv3(x)

        y = inp + x * self.beta

        x = self.conv4(self.norm2(y))

        x = self.sg(x)

        x = self.conv5(x)

        return y + x * self.gamma


class NAFNet(nn.Module):
    def __init__(
        self,
        img_channel=3,
        width=32,
        middle_blk_num=1,
        enc_blk_nums=[1, 1, 1, 28],
        dec_blk_nums=[1, 1, 1, 1],
    ):
        super().__init__()

        self.intro = nn.Conv2d(img_channel, width, 3, padding=1)

        self.ending = nn.Conv2d(width, img_channel, 3, padding=1)

        self.encoders = nn.ModuleList()
        self.decoders = nn.ModuleList()
        self.ups = nn.ModuleList()
        self.downs = nn.ModuleList()

        chan = width

        for num in enc_blk_nums:
            self.encoders.append(
                nn.Sequential(*[NAFBlock(chan) for _ in range(num)])
            )

            self.downs.append(
                nn.Conv2d(chan, chan * 2, 2, stride=2)
            )

            chan *= 2

        self.middle_blks = nn.Sequential(
            *[NAFBlock(chan) for _ in range(middle_blk_num)]
        )

        for num in dec_blk_nums:
            self.ups.append(
                nn.Sequential(
                    nn.Conv2d(chan, chan * 2, 1),
                    nn.PixelShuffle(2),
                )
            )

            chan //= 2

            self.decoders.append(
                nn.Sequential(*[NAFBlock(chan) for _ in range(num)])
            )

    def forward(self, inp):
        B, C, H, W = inp.shape

        inp = self.check_image_size(inp)

        x = self.intro(inp)

        encs = []

        for encoder, down in zip(self.encoders, self.downs):
            x = encoder(x)
            encs.append(x)
            x = down(x)

        x = self.middle_blks(x)

        for decoder, up, enc_skip in zip(
            self.decoders,
            self.ups,
            encs[::-1],
        ):
            x = up(x)
            x = x + enc_skip
            x = decoder(x)

        x = self.ending(x)

        x = x + inp

        return x[:, :, :H, :W]

    def check_image_size(self, x):
        _, _, h, w = x.size()

        pad_h = (2 ** len(self.encoders) - h % (2 ** len(self.encoders))) % (2 ** len(self.encoders))
        pad_w = (2 ** len(self.encoders) - w % (2 ** len(self.encoders))) % (2 ** len(self.encoders))

        x = F.pad(x, (0, pad_w, 0, pad_h))

        return x