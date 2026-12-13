import cv2
import numpy as np

METHODS = ["baseline", "stretching", "equalization", "denoise_stretch"]


def stretch(channel):
    low, high = np.percentile(channel, (1, 99))
    out = (channel - low) * 255 / (high - low)
    return np.clip(out, 0, 255).round().astype(np.uint8)


# apply a function only on the L (lightness) channel, so a and b stay the same
def on_lightness(img, function):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = function(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def enhance(img, method):
    if method == "stretching":
        return on_lightness(img, stretch)
    if method == "equalization":
        return on_lightness(img, cv2.equalizeHist)
    if method == "denoise_stretch":
        # denoise first, otherwise stretching makes the noise bigger
        clean = cv2.fastNlMeansDenoisingColored(img, None, 6, 6, 7, 21)
        return on_lightness(clean, stretch)
    return img
