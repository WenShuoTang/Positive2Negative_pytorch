import cv2
import torch
import numpy as np

from datasets.image_dataset import read_image_as_3ch
from models.nafnet import NAFNet


def is_grayscale(path):
    """
    判断原图是否为灰度图
    """

    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)

    if img is None:
        raise ValueError(f"Cannot read image: {path}")

    # 单通道
    if len(img.shape) == 2:
        return True

    # 3通道但RGB完全相同
    if len(img.shape) == 3:
        if img.shape[2] == 1:
            return True

        b, g, r = cv2.split(img)

        if np.array_equal(b, g) and np.array_equal(g, r):
            return True

    return False


@torch.no_grad()
def inference(model, path):
    # -------------------------
    # 判断是否灰度图
    # -------------------------
    gray_flag = is_grayscale(path)

    # -------------------------
    # 读取3通道图像
    # -------------------------
    img = read_image_as_3ch(path)

    x = torch.from_numpy(img).unsqueeze(0).cuda()

    # -------------------------
    # 推理
    # -------------------------
    out = model(x)

    out = out.squeeze(0).cpu().numpy()

    # CHW -> HWC
    out = np.transpose(out, (1, 2, 0))

    out = np.clip(out, 0, 1)

    out = (out * 255).astype(np.uint8)

    # -------------------------
    # 如果原图是灰度图
    # 则恢复灰度
    # -------------------------
    if gray_flag:
        out = cv2.cvtColor(out, cv2.COLOR_RGB2GRAY)

    else:
        # RGB -> BGR
        out = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)

    return out


def main():
    model = NAFNet().cuda()

    ckpt = torch.load(
        "checkpoints/checkpoint_15.pth",
        map_location="cuda"
    )

    model.load_state_dict(ckpt["ema"])

    model.eval()

    input_path = "dataset/BSD68/test/test051.png"

    out = inference(model, input_path)

    cv2.imwrite("result.png", out)

    print("Saved: result.png")


if __name__ == "__main__":
    main()