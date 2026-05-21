import numpy as np



def calculate_psnr(img1, img2):
    mse = np.mean((img1 - img2) ** 2)

    if mse == 0:
        return 100

    return 20 * np.log10(1.0 / np.sqrt(mse))