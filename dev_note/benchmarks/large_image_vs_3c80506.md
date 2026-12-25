# UELer before/after — 3c80506 vs working tree

macOS-26.7.3-arm64-arm-64bit · 12 CPUs · 18.0 GB RAM · Python 3.10.20 · matplotlib 3.10.9 · ipympl 0.10.0
Median of 3 runs per version, interleaved. Latency = kernel time from the user's input until the PNG showing the correct image is sent; network transfer and browser decode come on top.

## 3 FOVs, 8192×8192 px, 10 channels, 192,000 cells/FOV · 3 of 10 channels shown · canvas 600 CSS px × 1 = 600 px

| Operation | Before (ms) | After (ms) | Change | Frames until correct image, before → after | KB sent until correct, before → after |
| --- | --- | --- | --- | --- | --- |
| Pan, one step (whole FOV in view) | 672 | 39 | -94 % | 2 → 1 | 439 → 388 |
| Pan, one step (zoomed in 4×) | 496 | 38 | -92 % | 2 → 1 | 814 → 360 |
| Pan, one step (mask outlines shown) | 1175 | 337 | -71 % | 2 → 1 | 913 → 601 |
| Pan, sharp frame after letting go (whole FOV) | 43 | 52 | +20 % | 1 → 1 | 1 → 430 |
| Zoom to a rectangle | 598 | 48 | -92 % | 2 → 1 | 867 → 406 |
| Add a marker channel | 1494 | 644 | -57 % | 1 → 1 | 420 → 420 |
| Show mask outlines | 1110 | 392 | -65 % | 1 → 1 | 930 → 842 |
| Switch FOV (first visit) | 1787 | 1573 | -12 % | 1 → 1 | 439 → 440 |
| Switch FOV while zoomed in (first visit) | 6520 | 1829 | -72 % | 2 → 1 | 896 → 427 |
| Switch FOV (visited before) | 618 | 59 | -90 % | 1 → 1 | 439 → 440 |
| Open the viewer (construction) | 2219 ms | 1784 ms | -20 % | — | — |
| First frame after opening | 316 ms | 187 ms | -41 % | — | — |
| Peak memory of the process | 3607 MB | 2127 MB | -41 % | — | — |

## 3 FOVs, 8192×8192 px, 10 channels, 192,000 cells/FOV · all 10 channels shown · canvas 600 CSS px × 1 = 600 px

| Operation | Before (ms) | After (ms) | Change | Frames until correct image, before → after | KB sent until correct, before → after |
| --- | --- | --- | --- | --- | --- |
| Pan, one step (whole FOV in view) | 1901 | 38 | -98 % | 2 → 1 | 452 → 398 |
| Pan, one step (zoomed in 4×) | 1426 | 36 | -97 % | 2 → 1 | 715 → 332 |
| Pan, one step (mask outlines shown) | 2378 | 293 | -88 % | 2 → 1 | 927 → 658 |
| Pan, sharp frame after letting go (whole FOV) | 44 | 60 | +35 % | 1 → 1 | 1 → 448 |
| Zoom to a rectangle | 1712 | 50 | -97 % | 2 → 1 | 821 → 399 |
| Add a marker channel | 2802 | 649 | -77 % | 1 → 1 | 452 → 453 |
| Show mask outlines | 2407 | 385 | -84 % | 1 → 1 | 946 → 914 |
| Switch FOV (first visit) | 7931 | 5108 | -36 % | 1 → 1 | 450 → 452 |
| Switch FOV while zoomed in (first visit) | 16782 | 5730 | -66 % | 2 → 1 | 932 → 455 |
| Switch FOV (visited before) | 1966 | 76 | -96 % | 1 → 1 | 448 → 450 |
| Open the viewer (construction) | 2209 ms | 1800 ms | -19 % | — | — |
| First frame after opening | 310 ms | 182 ms | -41 % | — | — |
| Peak memory of the process | 3900 MB | 2453 MB | -37 % | — | — |

## 3 FOVs, 8192×8192 px, 10 channels, 192,000 cells/FOV · 3 of 10 channels shown · canvas 600 CSS px × 2 = 1200 px

| Operation | Before (ms) | After (ms) | Change | Frames until correct image, before → after | KB sent until correct, before → after |
| --- | --- | --- | --- | --- | --- |
| Pan, one step (whole FOV in view) | 770 | 32 | -96 % | 2 → 1 | 1658 → 177 |
| Pan, one step (zoomed in 4×) | 663 | 32 | -95 % | 2 → 1 | 2898 → 174 |
| Pan, one step (mask outlines shown) | 1229 | 323 | -74 % | 2 → 1 | 3737 → 114 |
| Pan, sharp frame after letting go (whole FOV) | 54 | 196 | +262 % | 1 → 1 | 6 → 1623 |
| Zoom to a rectangle | 777 | 182 | -77 % | 2 → 1 | 3021 → 1416 |
| Add a marker channel | 1512 | 784 | -48 % | 1 → 1 | 1567 → 1561 |
| Show mask outlines | 1187 | 594 | -50 % | 1 → 1 | 3837 → 3826 |
| Switch FOV (first visit) | 1898 | 1706 | -10 % | 1 → 1 | 1659 → 1659 |
| Switch FOV while zoomed in (first visit) | 6517 | 1940 | -70 % | 2 → 1 | 3355 → 1586 |
| Switch FOV (visited before) | 706 | 219 | -69 % | 1 → 1 | 1664 → 1664 |
| Open the viewer (construction) | 2222 ms | 1782 ms | -20 % | — | — |
| First frame after opening | 411 ms | 202 ms | -51 % | — | — |
| Peak memory of the process | 3467 MB | 2388 MB | -31 % | — | — |

## 3 FOVs, 8192×8192 px, 10 channels, 192,000 cells/FOV · all 10 channels shown · canvas 600 CSS px × 2 = 1200 px

| Operation | Before (ms) | After (ms) | Change | Frames until correct image, before → after | KB sent until correct, before → after |
| --- | --- | --- | --- | --- | --- |
| Pan, one step (whole FOV in view) | 2043 | 37 | -98 % | 2 → 1 | 1695 → 175 |
| Pan, one step (zoomed in 4×) | 1565 | 36 | -98 % | 2 → 1 | 2168 → 154 |
| Pan, one step (mask outlines shown) | 2548 | 302 | -88 % | 2 → 1 | 3666 → 142 |
| Pan, sharp frame after letting go (whole FOV) | 55 | 212 | +286 % | 1 → 1 | 6 → 1656 |
| Zoom to a rectangle | 1850 | 180 | -90 % | 2 → 1 | 2604 → 1311 |
| Add a marker channel | 2907 | 765 | -74 % | 1 → 1 | 1738 → 1739 |
| Show mask outlines | 2448 | 660 | -73 % | 1 → 1 | 3736 → 3736 |
| Switch FOV (first visit) | 7985 | 5301 | -34 % | 1 → 1 | 1683 → 1683 |
| Switch FOV while zoomed in (first visit) | 16710 | 5859 | -65 % | 2 → 1 | 3507 → 1723 |
| Switch FOV (visited before) | 2025 | 247 | -88 % | 1 → 1 | 1670 → 1670 |
| Open the viewer (construction) | 2194 ms | 1790 ms | -18 % | — | — |
| First frame after opening | 422 ms | 202 ms | -52 % | — | — |
| Peak memory of the process | 4030 MB | 2762 MB | -31 % | — | — |

## Across datasets, before → after

| Dataset | Shown | Add a channel (ms) | Pan step (ms) | Switch FOV, first visit (ms) | Open the viewer (ms) | Peak memory (MB) |
| --- | --- | --- | --- | --- | --- | --- |
| 3 FOVs, 8192×8192 px, 10 channels, 192,000 cells/FOV | 3 of 10 channels shown | 1494 → 644 | 672 → 39 | 1787 → 1573 | 2219 → 1784 | 3607 → 2127 |
| 3 FOVs, 8192×8192 px, 10 channels, 192,000 cells/FOV | all 10 channels shown | 2802 → 649 | 1901 → 38 | 7931 → 5108 | 2209 → 1800 | 3900 → 2453 |
| 3 FOVs, 8192×8192 px, 10 channels, 192,000 cells/FOV | 3 of 10 channels shown | 1512 → 784 | 770 → 32 | 1898 → 1706 | 2222 → 1782 | 3467 → 2388 |
| 3 FOVs, 8192×8192 px, 10 channels, 192,000 cells/FOV | all 10 channels shown | 2907 → 765 | 2043 → 37 | 7985 → 5301 | 2194 → 1790 | 4030 → 2762 |

