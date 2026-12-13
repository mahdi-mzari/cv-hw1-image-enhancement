# Homework 1 - Image Enhancement (Computer Vision, Fall 2026)

Classical enhancement of low-contrast, noisy color images, compared with PSNR and SSIM.

## Requirements
Python 3.13 (tested with 3.13.5), OpenCV, NumPy, scikit-image (only for SSIM).

## How to run
Run these commands from the project folder.
```
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

## Files
```
main.py                    runs the whole pipeline
requirements.txt           dependencies
src/degradation.py         low contrast + Gaussian noise
src/enhancement.py         the methods
src/metrics.py             PSNR and SSIM
src/visualization.py       comparison figures
data/original/             4 input photos (reference images)
data/degraded/             degraded versions (created by main.py)
results/enhanced/<method>/ processed images
results/comparisons/       original | degraded | result, plus <image>_all.png with a zoom
results/metrics.csv        PSNR and SSIM for each image and method, plus averages
report/homework1_report.pdf  the report
```

## Parameters
- Degradation: `0.5 * image + 40`, then Gaussian noise with sigma = 8, random seed 42.
- Stretching: 1st and 99th percentiles of the L channel (CIE-Lab).
- Equalization: `cv2.equalizeHist` on the L channel.
- Denoise + stretch: `fastNlMeansDenoisingColored` (h = 6, hColor = 6, windows 7 and 21), then stretching.

## Image sources and licenses
The photos are the sample images of scikit-image (`skimage.data`), see
https://scikit-image.org/docs/stable/api/skimage.data.html

| File | Author / source | License |
|---|---|---|
| astronaut.png | NASA (portrait of Eileen Collins) | public domain |
| chelsea.png | Stefan van der Walt | CC0 |
| coffee.png | Rachel Michetti (Pikolo Espresso Bar) | CC0 |
| rocket.png | SpaceX (DSCOVR launch) | public domain |
