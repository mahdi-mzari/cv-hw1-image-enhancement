import csv
import os

import cv2
import numpy as np

from src.degradation import degrade
from src.enhancement import METHODS, enhance
from src.metrics import psnr, ssim
from src.visualization import side_by_side, zoom

IMAGES = ["astronaut", "chelsea", "coffee", "rocket"]


def main():
    rng = np.random.default_rng(42)  # fixed seed
    os.makedirs("data/degraded", exist_ok=True)
    os.makedirs("results/comparisons", exist_ok=True)

    rows = []
    for name in IMAGES:
        original = cv2.imread(f"data/original/{name}.png")
        degraded = degrade(original, rng)
        cv2.imwrite(f"data/degraded/{name}.png", degraded)

        results = []
        for method in METHODS:
            result = enhance(degraded, method)
            results.append(result)

            os.makedirs(f"results/enhanced/{method}", exist_ok=True)
            cv2.imwrite(f"results/enhanced/{method}/{name}.png", result)
            comparison = side_by_side([original, degraded, result], ["original", "degraded", method])
            cv2.imwrite(f"results/comparisons/{name}_{method}.png", comparison)

            rows.append([name, method, psnr(original, result), ssim(original, result)])

        # all methods together, with a zoom row
        images = [original] + results
        top = side_by_side(images, ["original", "degraded"] + METHODS[1:])
        bottom = side_by_side([zoom(img) for img in images], ["zoom"] * len(images))
        cv2.imwrite(f"results/comparisons/{name}_all.png", np.vstack([top, bottom]))

    for method in METHODS:
        scores = [row[2:] for row in rows if row[1] == method]
        mean_psnr, mean_ssim = np.mean(scores, axis=0)
        rows.append(["AVERAGE", method, mean_psnr, mean_ssim])

    with open("results/metrics.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "method", "psnr_db", "ssim"])
        for name, method, p, s in rows:
            writer.writerow([name, method, f"{p:.2f}", f"{s:.3f}"])
            print(f"{name:10} {method:16} PSNR={p:.2f} SSIM={s:.3f}")


if __name__ == "__main__":
    main()
