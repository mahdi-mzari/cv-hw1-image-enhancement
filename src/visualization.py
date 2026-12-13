import cv2
import numpy as np


def add_title(img, title):
    bar = np.full((34, img.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, title, (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 1, cv2.LINE_AA)
    return np.vstack([bar, img])


def side_by_side(images, titles):
    parts = []
    for img, title in zip(images, titles):
        part = add_title(img, title)
        gap = np.full((part.shape[0], 6, 3), 255, np.uint8)
        parts += [part, gap]
    return np.hstack(parts[:-1])


# enlarged center of the image, to see noise and details
def zoom(img):
    h, w = img.shape[:2]
    crop = img[h // 3:2 * h // 3, w // 3:2 * w // 3]
    return cv2.resize(crop, (w, h), interpolation=cv2.INTER_NEAREST)
