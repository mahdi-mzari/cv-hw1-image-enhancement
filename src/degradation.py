import numpy as np


# lower the contrast and add gaussian noise
def degrade(img, rng):
    noise = rng.normal(0, 8, img.shape)
    out = 0.5 * img + 40 + noise
    return np.clip(out, 0, 255).round().astype(np.uint8)
