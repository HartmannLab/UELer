# UELer before/after — 3c80506 vs working tree

macOS-26.7.3-arm64-arm-64bit · 12 CPUs · 18.0 GB RAM · Python 3.10.20 · matplotlib 3.10.9 · ipympl 0.10.0
Median of 3 runs per version, interleaved. Latency = kernel time from the user's input until the PNG showing the correct image is sent; network transfer and browser decode come on top.

## 4 FOVs, 1024×1024 px, 10 channels, 3,000 cells/FOV · canvas 600 CSS px × 1 = 600 px

| Operation | Before (ms) | After (ms) | Change | Frames until correct image, before → after | KB sent until correct, before → after |
| --- | --- | --- | --- | --- | --- |
| Pan, one step (whole FOV in view) | 194 | 33 | -83 % | 2 → 1 | 309 → 290 |
| Pan, one step (zoomed in 4×) | 96 | 30 | -69 % | 2 → 1 | 441 → 216 |
| Pan, one step (mask outlines shown) | 227 | 40 | -82 % | 2 → 1 | 630 → 559 |
| Pan, sharp frame after letting go (whole FOV) | 17 | 56 | +229 % | 1 → 1 | 1 → 309 |
| Zoom to a rectangle | 100 | 35 | -65 % | 2 → 1 | 246 → 243 |
| Add a marker channel | 228 | 78 | -66 % | 1 → 1 | 315 → 314 |
| Show mask outlines | 203 | 79 | -61 % | 1 → 1 | 475 → 475 |
| Switch FOV (first visit) | 439 | 197 | -55 % | 1 → 1 | 301 → 301 |
| Switch FOV while zoomed in (first visit) | 466 | 189 | -59 % | 2 → 1 | 260 → 258 |
| Switch FOV (visited before) | 192 | 70 | -64 % | 1 → 1 | 302 → 302 |

## 4 FOVs, 1024×1024 px, 10 channels, 3,000 cells/FOV · canvas 600 CSS px × 2 = 1200 px

| Operation | Before (ms) | After (ms) | Change | Frames until correct image, before → after | KB sent until correct, before → after |
| --- | --- | --- | --- | --- | --- |
| Pan, one step (whole FOV in view) | 276 | 36 | -87 % | 2 → 1 | 1013 → 149 |
| Pan, one step (zoomed in 4×) | 102 | 33 | -68 % | 2 → 1 | 175 → 123 |
| Pan, one step (mask outlines shown) | 309 | 45 | -85 % | 2 → 1 | 1739 → 150 |
| Pan, sharp frame after letting go (whole FOV) | 30 | 122 | +315 % | 1 → 1 | 6 → 1006 |
| Zoom to a rectangle | 189 | 102 | -46 % | 2 → 1 | 712 → 698 |
| Add a marker channel | 319 | 169 | -47 % | 1 → 1 | 1118 → 1105 |
| Show mask outlines | 235 | 119 | -50 % | 1 → 1 | 979 → 979 |
| Switch FOV (first visit) | 509 | 268 | -47 % | 1 → 1 | 966 → 966 |
| Switch FOV while zoomed in (first visit) | 528 | 252 | -52 % | 2 → 1 | 800 → 794 |
| Switch FOV (visited before) | 262 | 142 | -46 % | 1 → 1 | 966 → 966 |

## 50 FOVs, 1024×1024 px, 10 channels, 5,000 cells/FOV · canvas 600 CSS px × 1 = 600 px

| Operation | Before (ms) | After (ms) | Change | Frames until correct image, before → after | KB sent until correct, before → after |
| --- | --- | --- | --- | --- | --- |
| Pan, one step (whole FOV in view) | 195 | 35 | -82 % | 2 → 1 | 323 → 305 |
| Pan, one step (zoomed in 4×) | 96 | 30 | -68 % | 2 → 1 | 442 → 215 |
| Pan, one step (mask outlines shown) | 232 | 42 | -82 % | 2 → 1 | 676 → 550 |
| Pan, sharp frame after letting go (whole FOV) | 17 | 57 | +236 % | 1 → 1 | 1 → 324 |
| Zoom to a rectangle | 100 | 36 | -64 % | 2 → 1 | 253 → 250 |
| Add a marker channel | 227 | 80 | -65 % | 1 → 1 | 326 → 327 |
| Show mask outlines | 200 | 82 | -59 % | 1 → 1 | 595 → 595 |
| Switch FOV (first visit) | 442 | 190 | -57 % | 1 → 1 | 287 → 287 |
| Switch FOV while zoomed in (first visit) | 458 | 188 | -59 % | 2 → 1 | 289 → 287 |
| Switch FOV (visited before) | 194 | 70 | -64 % | 1 → 1 | 288 → 288 |

## 50 FOVs, 1024×1024 px, 10 channels, 5,000 cells/FOV · canvas 600 CSS px × 2 = 1200 px

| Operation | Before (ms) | After (ms) | Change | Frames until correct image, before → after | KB sent until correct, before → after |
| --- | --- | --- | --- | --- | --- |
| Pan, one step (whole FOV in view) | 284 | 36 | -87 % | 2 → 1 | 1048 → 155 |
| Pan, one step (zoomed in 4×) | 103 | 33 | -68 % | 2 → 1 | 170 → 121 |
| Pan, one step (mask outlines shown) | 320 | 48 | -85 % | 2 → 1 | 1861 → 149 |
| Pan, sharp frame after letting go (whole FOV) | 30 | 126 | +322 % | 1 → 1 | 6 → 1042 |
| Zoom to a rectangle | 195 | 105 | -46 % | 2 → 1 | 732 → 717 |
| Add a marker channel | 326 | 172 | -47 % | 1 → 1 | 1128 → 1118 |
| Show mask outlines | 249 | 125 | -50 % | 1 → 1 | 1201 → 1201 |
| Switch FOV (first visit) | 507 | 260 | -49 % | 1 → 1 | 859 → 859 |
| Switch FOV while zoomed in (first visit) | 548 | 255 | -53 % | 2 → 1 | 882 → 877 |
| Switch FOV (visited before) | 262 | 134 | -49 % | 1 → 1 | 862 → 862 |

## 500 FOVs, 512×512 px, 10 channels, 2,000 cells/FOV · canvas 600 CSS px × 1 = 600 px

| Operation | Before (ms) | After (ms) | Change | Frames until correct image, before → after | KB sent until correct, before → after |
| --- | --- | --- | --- | --- | --- |
| Pan, one step (whole FOV in view) | 91 | 31 | -66 % | 2 → 1 | 257 → 242 |
| Pan, one step (zoomed in 4×) | 48 | 12 | -75 % | 2 → 1 | 35 → 32 |
| Pan, one step (mask outlines shown) | 103 | 38 | -63 % | 2 → 1 | 486 → 481 |
| Pan, sharp frame after letting go (whole FOV) | 10 | 34 | +244 % | 1 → 1 | 1 → 261 |
| Zoom to a rectangle | 69 | 29 | -57 % | 2 → 1 | 178 → 176 |
| Add a marker channel | 114 | 58 | -49 % | 1 → 1 | 297 → 294 |
| Show mask outlines | 84 | 39 | -53 % | 1 → 1 | 330 → 330 |
| Switch FOV (first visit) | 202 | 122 | -40 % | 1 → 1 | 250 → 250 |
| Switch FOV while zoomed in (first visit) | 244 | 120 | -51 % | 2 → 1 | 247 → 246 |
| Switch FOV (visited before) | 95 | 49 | -48 % | 1 → 1 | 250 → 250 |

## 500 FOVs, 512×512 px, 10 channels, 2,000 cells/FOV · canvas 600 CSS px × 2 = 1200 px

| Operation | Before (ms) | After (ms) | Change | Frames until correct image, before → after | KB sent until correct, before → after |
| --- | --- | --- | --- | --- | --- |
| Pan, one step (whole FOV in view) | 174 | 34 | -80 % | 2 → 1 | 764 → 130 |
| Pan, one step (zoomed in 4×) | 78 | 28 | -64 % | 2 → 1 | 57 → 48 |
| Pan, one step (mask outlines shown) | 188 | 42 | -78 % | 2 → 1 | 1415 → 142 |
| Pan, sharp frame after letting go (whole FOV) | 25 | 98 | +289 % | 1 → 1 | 6 → 805 |
| Zoom to a rectangle | 90 | 41 | -55 % | 2 → 1 | 132 → 125 |
| Add a marker channel | 198 | 142 | -28 % | 1 → 1 | 888 → 894 |
| Show mask outlines | 128 | 84 | -34 % | 1 → 1 | 980 → 980 |
| Switch FOV (first visit) | 266 | 187 | -30 % | 1 → 1 | 722 → 722 |
| Switch FOV while zoomed in (first visit) | 319 | 184 | -42 % | 2 → 1 | 714 → 709 |
| Switch FOV (visited before) | 158 | 114 | -28 % | 1 → 1 | 722 → 722 |

