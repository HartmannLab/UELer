# UELer before/after — 3c80506 vs working tree

macOS-26.7.3-arm64-arm-64bit · 12 CPUs · 18.0 GB RAM · Python 3.10.20 · matplotlib 3.10.9 · ipympl 0.10.0
Median of 3 runs per version, interleaved. Latency = kernel time from the user's input until the PNG showing the correct image is sent; network transfer and browser decode come on top.

## 4 FOVs, 1024×1024 px, 5 channels, 3,000 cells/FOV · 3 of 5 channels shown · canvas 600 CSS px × 1 = 600 px

| Operation | Before (ms) | After (ms) | Change | Frames until correct image, before → after | KB sent until correct, before → after |
| --- | --- | --- | --- | --- | --- |
| Pan, one step (whole FOV in view) | 102 | 34 | -67 % | 2 → 1 | 348 → 313 |
| Pan, one step (zoomed in 4×) | 74 | 32 | -57 % | 2 → 1 | 565 → 273 |
| Pan, one step (mask outlines shown) | 128 | 39 | -70 % | 2 → 1 | 686 → 584 |
| Pan, sharp frame after letting go (whole FOV) | 15 | 49 | +216 % | 1 → 1 | 1 → 341 |
| Zoom to a rectangle | 66 | 38 | -43 % | 2 → 1 | 286 → 279 |
| Add a marker channel | 135 | 68 | -49 % | 1 → 1 | 285 → 283 |
| Show mask outlines | 103 | 66 | -36 % | 1 → 1 | 555 → 554 |
| Switch FOV (first visit) | 128 | 97 | -24 % | 1 → 1 | 316 → 316 |
| Switch FOV while zoomed in (first visit) | 190 | 95 | -50 % | 2 → 1 | 319 → 318 |
| Switch FOV (visited before) | 94 | 58 | -38 % | 1 → 1 | 316 → 316 |
| Open the viewer (construction) | 1166 ms | 1087 ms | -7 % | — | — |
| First frame after opening | 87 ms | 57 ms | -35 % | — | — |
| Peak memory of the process | 598 MB | 534 MB | -11 % | — | — |

## 4 FOVs, 1024×1024 px, 5 channels, 3,000 cells/FOV · all 5 channels shown · canvas 600 CSS px × 1 = 600 px

| Operation | Before (ms) | After (ms) | Change | Frames until correct image, before → after | KB sent until correct, before → after |
| --- | --- | --- | --- | --- | --- |
| Pan, one step (whole FOV in view) | 127 | 35 | -72 % | 2 → 1 | 357 → 328 |
| Pan, one step (zoomed in 4×) | 82 | 33 | -59 % | 2 → 1 | 581 → 282 |
| Pan, one step (mask outlines shown) | 155 | 39 | -75 % | 2 → 1 | 690 → 589 |
| Pan, sharp frame after letting go (whole FOV) | 16 | 52 | +233 % | 1 → 1 | 1 → 354 |
| Zoom to a rectangle | 75 | 37 | -50 % | 2 → 1 | 291 → 288 |
| Add a marker channel | 159 | 72 | -55 % | 1 → 1 | 308 → 305 |
| Show mask outlines | 128 | 70 | -46 % | 1 → 1 | 553 → 554 |
| Switch FOV (first visit) | 176 | 128 | -27 % | 1 → 1 | 332 → 332 |
| Switch FOV while zoomed in (first visit) | 265 | 126 | -53 % | 2 → 1 | 332 → 330 |
| Switch FOV (visited before) | 121 | 62 | -49 % | 1 → 1 | 332 → 332 |
| Open the viewer (construction) | 1107 ms | 1072 ms | -3 % | — | — |
| First frame after opening | 83 ms | 56 ms | -33 % | — | — |
| Peak memory of the process | 591 MB | 548 MB | -7 % | — | — |

## 4 FOVs, 1024×1024 px, 10 channels, 3,000 cells/FOV · 3 of 10 channels shown · canvas 600 CSS px × 1 = 600 px

| Operation | Before (ms) | After (ms) | Change | Frames until correct image, before → after | KB sent until correct, before → after |
| --- | --- | --- | --- | --- | --- |
| Pan, one step (whole FOV in view) | 100 | 34 | -66 % | 2 → 1 | 348 → 313 |
| Pan, one step (zoomed in 4×) | 72 | 32 | -56 % | 2 → 1 | 565 → 273 |
| Pan, one step (mask outlines shown) | 126 | 39 | -69 % | 2 → 1 | 686 → 584 |
| Pan, sharp frame after letting go (whole FOV) | 15 | 49 | +225 % | 1 → 1 | 1 → 341 |
| Zoom to a rectangle | 64 | 36 | -44 % | 2 → 1 | 286 → 279 |
| Add a marker channel | 129 | 68 | -47 % | 1 → 1 | 285 → 283 |
| Show mask outlines | 102 | 66 | -35 % | 1 → 1 | 555 → 554 |
| Switch FOV (first visit) | 123 | 97 | -22 % | 1 → 1 | 313 → 313 |
| Switch FOV while zoomed in (first visit) | 189 | 97 | -49 % | 2 → 1 | 323 → 321 |
| Switch FOV (visited before) | 93 | 56 | -39 % | 1 → 1 | 313 → 313 |
| Open the viewer (construction) | 1104 ms | 1073 ms | -3 % | — | — |
| First frame after opening | 85 ms | 55 ms | -35 % | — | — |
| Peak memory of the process | 593 MB | 538 MB | -9 % | — | — |

## 4 FOVs, 1024×1024 px, 10 channels, 3,000 cells/FOV · all 10 channels shown · canvas 600 CSS px × 1 = 600 px

| Operation | Before (ms) | After (ms) | Change | Frames until correct image, before → after | KB sent until correct, before → after |
| --- | --- | --- | --- | --- | --- |
| Pan, one step (whole FOV in view) | 190 | 34 | -82 % | 2 → 1 | 309 → 290 |
| Pan, one step (zoomed in 4×) | 94 | 30 | -68 % | 2 → 1 | 441 → 216 |
| Pan, one step (mask outlines shown) | 221 | 40 | -82 % | 2 → 1 | 630 → 559 |
| Pan, sharp frame after letting go (whole FOV) | 17 | 55 | +231 % | 1 → 1 | 1 → 309 |
| Zoom to a rectangle | 98 | 35 | -64 % | 2 → 1 | 246 → 243 |
| Add a marker channel | 222 | 77 | -65 % | 1 → 1 | 315 → 314 |
| Show mask outlines | 190 | 77 | -60 % | 1 → 1 | 475 → 475 |
| Switch FOV (first visit) | 435 | 194 | -55 % | 1 → 1 | 301 → 301 |
| Switch FOV while zoomed in (first visit) | 454 | 189 | -58 % | 2 → 1 | 260 → 258 |
| Switch FOV (visited before) | 191 | 71 | -63 % | 1 → 1 | 302 → 302 |
| Open the viewer (construction) | 1110 ms | 1068 ms | -4 % | — | — |
| First frame after opening | 82 ms | 56 ms | -31 % | — | — |
| Peak memory of the process | 611 MB | 562 MB | -8 % | — | — |

## 4 FOVs, 1024×1024 px, 20 channels, 3,000 cells/FOV · 3 of 20 channels shown · canvas 600 CSS px × 1 = 600 px

| Operation | Before (ms) | After (ms) | Change | Frames until correct image, before → after | KB sent until correct, before → after |
| --- | --- | --- | --- | --- | --- |
| Pan, one step (whole FOV in view) | 100 | 35 | -65 % | 2 → 1 | 348 → 313 |
| Pan, one step (zoomed in 4×) | 73 | 33 | -54 % | 2 → 1 | 565 → 273 |
| Pan, one step (mask outlines shown) | 127 | 38 | -70 % | 2 → 1 | 686 → 584 |
| Pan, sharp frame after letting go (whole FOV) | 15 | 50 | +236 % | 1 → 1 | 1 → 341 |
| Zoom to a rectangle | 64 | 38 | -41 % | 2 → 1 | 286 → 279 |
| Add a marker channel | 131 | 69 | -48 % | 1 → 1 | 285 → 283 |
| Show mask outlines | 100 | 66 | -34 % | 1 → 1 | 555 → 554 |
| Switch FOV (first visit) | 128 | 96 | -25 % | 1 → 1 | 319 → 319 |
| Switch FOV while zoomed in (first visit) | 185 | 95 | -49 % | 2 → 1 | 300 → 299 |
| Switch FOV (visited before) | 94 | 58 | -38 % | 1 → 1 | 320 → 320 |
| Open the viewer (construction) | 1111 ms | 1068 ms | -4 % | — | — |
| First frame after opening | 83 ms | 55 ms | -34 % | — | — |
| Peak memory of the process | 606 MB | 533 MB | -12 % | — | — |

## 4 FOVs, 1024×1024 px, 20 channels, 3,000 cells/FOV · all 20 channels shown · canvas 600 CSS px × 1 = 600 px

| Operation | Before (ms) | After (ms) | Change | Frames until correct image, before → after | KB sent until correct, before → after |
| --- | --- | --- | --- | --- | --- |
| Pan, one step (whole FOV in view) | 317 | 30 | -91 % | 2 → 1 | 206 → 201 |
| Pan, one step (zoomed in 4×) | 125 | 26 | -79 % | 2 → 1 | 254 → 126 |
| Pan, one step (mask outlines shown) | 352 | 44 | -88 % | 2 → 1 | 534 → 505 |
| Pan, sharp frame after letting go (whole FOV) | 19 | 62 | +225 % | 1 → 1 | 1 → 207 |
| Zoom to a rectangle | 144 | 32 | -78 % | 2 → 1 | 168 → 166 |
| Add a marker channel | 355 | 86 | -76 % | 1 → 1 | 273 → 275 |
| Show mask outlines | 325 | 90 | -72 % | 1 → 1 | 372 → 372 |
| Switch FOV (first visit) | 812 | 365 | -55 % | 1 → 1 | 219 → 219 |
| Switch FOV while zoomed in (first visit) | 819 | 312 | -62 % | 2 → 1 | 204 → 202 |
| Switch FOV (visited before) | 365 | 87 | -76 % | 1 → 1 | 219 → 219 |
| Open the viewer (construction) | 1117 ms | 1089 ms | -2 % | — | — |
| First frame after opening | 83 ms | 55 ms | -33 % | — | — |
| Peak memory of the process | 608 MB | 605 MB | -0 % | — | — |

## 4 FOVs, 1024×1024 px, 40 channels, 3,000 cells/FOV · 3 of 40 channels shown · canvas 600 CSS px × 1 = 600 px

| Operation | Before (ms) | After (ms) | Change | Frames until correct image, before → after | KB sent until correct, before → after |
| --- | --- | --- | --- | --- | --- |
| Pan, one step (whole FOV in view) | 102 | 34 | -66 % | 2 → 1 | 348 → 313 |
| Pan, one step (zoomed in 4×) | 74 | 33 | -56 % | 2 → 1 | 565 → 273 |
| Pan, one step (mask outlines shown) | 127 | 38 | -70 % | 2 → 1 | 686 → 584 |
| Pan, sharp frame after letting go (whole FOV) | 15 | 49 | +231 % | 1 → 1 | 1 → 341 |
| Zoom to a rectangle | 66 | 37 | -44 % | 2 → 1 | 286 → 279 |
| Add a marker channel | 131 | 70 | -47 % | 1 → 1 | 285 → 283 |
| Show mask outlines | 101 | 67 | -34 % | 1 → 1 | 555 → 554 |
| Switch FOV (first visit) | 127 | 95 | -25 % | 1 → 1 | 321 → 321 |
| Switch FOV while zoomed in (first visit) | 185 | 94 | -49 % | 2 → 1 | 329 → 328 |
| Switch FOV (visited before) | 95 | 58 | -39 % | 1 → 1 | 319 → 319 |
| Open the viewer (construction) | 1129 ms | 1074 ms | -5 % | — | — |
| First frame after opening | 82 ms | 57 ms | -31 % | — | — |
| Peak memory of the process | 596 MB | 524 MB | -12 % | — | — |

## 4 FOVs, 1024×1024 px, 40 channels, 3,000 cells/FOV · all 40 channels shown · canvas 600 CSS px × 1 = 600 px

| Operation | Before (ms) | After (ms) | Change | Frames until correct image, before → after | KB sent until correct, before → after |
| --- | --- | --- | --- | --- | --- |
| Pan, one step (whole FOV in view) | 594 | 36 | -94 % | 2 → 1 | 172 → 164 |
| Pan, one step (zoomed in 4×) | 211 | 32 | -85 % | 2 → 1 | 202 → 101 |
| Pan, one step (mask outlines shown) | 643 | 52 | -92 % | 2 → 1 | 494 → 466 |
| Pan, sharp frame after letting go (whole FOV) | 24 | 86 | +263 % | 1 → 1 | 1 → 171 |
| Zoom to a rectangle | 254 | 40 | -84 % | 2 → 1 | 148 → 144 |
| Add a marker channel | 641 | 103 | -84 % | 1 → 1 | 191 → 190 |
| Show mask outlines | 592 | 121 | -80 % | 1 → 1 | 341 → 341 |
| Switch FOV (first visit) | 1564 | 634 | -59 % | 1 → 1 | 185 → 185 |
| Switch FOV while zoomed in (first visit) | 1675 | 600 | -64 % | 2 → 1 | 170 → 169 |
| Switch FOV (visited before) | 624 | 132 | -79 % | 1 → 1 | 182 → 182 |
| Open the viewer (construction) | 1125 ms | 1080 ms | -4 % | — | — |
| First frame after opening | 84 ms | 58 ms | -32 % | — | — |
| Peak memory of the process | 655 MB | 728 MB | +11 % | — | — |

## 4 FOVs, 1024×1024 px, 80 channels, 3,000 cells/FOV · 3 of 80 channels shown · canvas 600 CSS px × 1 = 600 px

| Operation | Before (ms) | After (ms) | Change | Frames until correct image, before → after | KB sent until correct, before → after |
| --- | --- | --- | --- | --- | --- |
| Pan, one step (whole FOV in view) | 107 | 36 | -67 % | 2 → 1 | 348 → 313 |
| Pan, one step (zoomed in 4×) | 77 | 34 | -56 % | 2 → 1 | 565 → 273 |
| Pan, one step (mask outlines shown) | 138 | 40 | -71 % | 2 → 1 | 686 → 584 |
| Pan, sharp frame after letting go (whole FOV) | 15 | 52 | +242 % | 1 → 1 | 1 → 341 |
| Zoom to a rectangle | 68 | 38 | -43 % | 2 → 1 | 286 → 279 |
| Add a marker channel | 143 | 73 | -49 % | 1 → 1 | 285 → 283 |
| Show mask outlines | 106 | 68 | -36 % | 1 → 1 | 555 → 554 |
| Switch FOV (first visit) | 134 | 100 | -26 % | 1 → 1 | 318 → 317 |
| Switch FOV while zoomed in (first visit) | 204 | 102 | -50 % | 2 → 1 | 327 → 326 |
| Switch FOV (visited before) | 97 | 59 | -39 % | 1 → 1 | 316 → 316 |
| Open the viewer (construction) | 1164 ms | 1112 ms | -4 % | — | — |
| First frame after opening | 86 ms | 58 ms | -33 % | — | — |
| Peak memory of the process | 615 MB | 557 MB | -9 % | — | — |

## 4 FOVs, 1024×1024 px, 80 channels, 3,000 cells/FOV · all 80 channels shown · canvas 600 CSS px × 1 = 600 px

| Operation | Before (ms) | After (ms) | Change | Frames until correct image, before → after | KB sent until correct, before → after |
| --- | --- | --- | --- | --- | --- |
| Pan, one step (whole FOV in view) | 1138 | 49 | -96 % | 2 → 1 | 95 → 77 |
| Pan, one step (zoomed in 4×) | 394 | 45 | -89 % | 2 → 1 | 105 → 54 |
| Pan, one step (mask outlines shown) | 1213 | 68 | -94 % | 2 → 1 | 404 → 388 |
| Pan, sharp frame after letting go (whole FOV) | 33 | 134 | +302 % | 1 → 1 | 1 → 92 |
| Zoom to a rectangle | 479 | 56 | -88 % | 2 → 1 | 91 → 87 |
| Add a marker channel | 1211 | 149 | -88 % | 1 → 1 | 146 → 146 |
| Show mask outlines | 1137 | 169 | -85 % | 1 → 1 | 314 → 314 |
| Switch FOV (first visit) | 3135 | 1173 | -63 % | 1 → 1 | 109 → 109 |
| Switch FOV while zoomed in (first visit) | 3241 | 1167 | -64 % | 2 → 1 | 91 → 90 |
| Switch FOV (visited before) | 1219 | 226 | -81 % | 1 → 1 | 106 → 106 |
| Open the viewer (construction) | 1136 ms | 1095 ms | -4 % | — | — |
| First frame after opening | 85 ms | 58 ms | -32 % | — | — |
| Peak memory of the process | 866 MB | 1101 MB | +27 % | — | — |

## Across datasets, before → after

| Dataset | Shown | Add a channel (ms) | Pan step (ms) | Switch FOV, first visit (ms) | Open the viewer (ms) | Peak memory (MB) |
| --- | --- | --- | --- | --- | --- | --- |
| 4 FOVs, 1024×1024 px, 5 channels, 3,000 cells/FOV | 3 of 5 channels shown | 135 → 68 | 102 → 34 | 128 → 97 | 1166 → 1087 | 598 → 534 |
| 4 FOVs, 1024×1024 px, 5 channels, 3,000 cells/FOV | all 5 channels shown | 159 → 72 | 127 → 35 | 176 → 128 | 1107 → 1072 | 591 → 548 |
| 4 FOVs, 1024×1024 px, 10 channels, 3,000 cells/FOV | 3 of 10 channels shown | 129 → 68 | 100 → 34 | 123 → 97 | 1104 → 1073 | 593 → 538 |
| 4 FOVs, 1024×1024 px, 10 channels, 3,000 cells/FOV | all 10 channels shown | 222 → 77 | 190 → 34 | 435 → 194 | 1110 → 1068 | 611 → 562 |
| 4 FOVs, 1024×1024 px, 20 channels, 3,000 cells/FOV | 3 of 20 channels shown | 131 → 69 | 100 → 35 | 128 → 96 | 1111 → 1068 | 606 → 533 |
| 4 FOVs, 1024×1024 px, 20 channels, 3,000 cells/FOV | all 20 channels shown | 355 → 86 | 317 → 30 | 812 → 365 | 1117 → 1089 | 608 → 605 |
| 4 FOVs, 1024×1024 px, 40 channels, 3,000 cells/FOV | 3 of 40 channels shown | 131 → 70 | 102 → 34 | 127 → 95 | 1129 → 1074 | 596 → 524 |
| 4 FOVs, 1024×1024 px, 40 channels, 3,000 cells/FOV | all 40 channels shown | 641 → 103 | 594 → 36 | 1564 → 634 | 1125 → 1080 | 655 → 728 |
| 4 FOVs, 1024×1024 px, 80 channels, 3,000 cells/FOV | 3 of 80 channels shown | 143 → 73 | 107 → 36 | 134 → 100 | 1164 → 1112 | 615 → 557 |
| 4 FOVs, 1024×1024 px, 80 channels, 3,000 cells/FOV | all 80 channels shown | 1211 → 149 | 1138 → 49 | 3135 → 1173 | 1136 → 1095 | 866 → 1101 |

