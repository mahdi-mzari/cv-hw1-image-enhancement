import numpy as np
from skimage.metrics import structural_similarity


def psnr(original, result):
    mse = np.mean((original.astype(float) - result.astype(float)) ** 2)
    return 10 * np.log10(255 ** 2 / mse)


def ssim(original, result):
    return structural_similarity(original, result, channel_axis=2, data_range=255)
