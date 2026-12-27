# UELer image size — 3c80506 vs working tree

macOS-26.7.3-arm64-arm-64bit · 12 CPUs · 18.0 GB RAM · Python 3.10.20 · storage {'mountpoint': '/', 'fstype': 'apfs'}
3 FOVs per step, 10 channels, 2,861 cells per megapixel. Memory cap 12.0 GB, time limit 1800 s per run, *too slow* above 10 s per interactive operation. Kernel times in ms, median of the runs (pan: 1 pan(s) of 10 steps per run). Bold: slower than the limit.

## 3 of 10 channels shown

| Image edge (px) | Version | Outcome | Runs | Open the viewer, to the first image | Add a channel | Pan, first step | Pan, one step | Pan, release to sharp image | Pan, 10 steps, press to sharp image | Pan with mask outlines, one step | Pan with mask outlines, 10 steps, press to sharp image | Zoom to a rectangle | Switch FOV, first visit | Switch FOV, visited before | Show mask outlines | Peak memory (GB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2,048 | before | ok | 3 | 1,572 | 405 | 293 | 288 | 43 | 2,920 | 384 | 3,888 | 127 | 354 | 257 | 352 | 0.91 |
| 2,048 | after | ok | 3 | 1,235 | 94 | 38 | 36 | 51 | 427 | 47 | 587 | 48 | 171 | 54 | 88 | 0.79 |
| 4,096 | before | ok | 3 | 1,791 | 623 | 379 | 364 | 42 | 3,671 | 522 | 5,299 | 304 | 727 | 335 | 480 | 1.85 |
| 4,096 | after | ok | 3 | 1,466 | 236 | 40 | 39 | 53 | 444 | 93 | 1,069 | 49 | 536 | 58 | 139 | 1.16 |
| 8,192 | before | ok | 3 | 2,543 | 1,456 | 636 | 658 | 42 | 6,670 | 1,119 | 11,200 | 617 | 1,807 | 626 | 1,137 | 3.19 |
| 8,192 | after | ok | 3 | 1,986 | 641 | 443 | 39 | 50 | 846 | 322 | 3,614 | 308 | 1,547 | 55 | 389 | 2.03 |
| 16,384 | before | ok | 1 | 6,596 | 4,924 | 2,176 | 2,154 | 43 | 21,700 | 3,753 | 37,591 | 2,136 | 8,065 | 1,979 | 3,949 | 3.73 |
| 16,384 | after | ok | 1 | 4,507 | 2,189 | 1,770 | 39 | 54 | 2,178 | 1,322 | 14,522 | 1,110 | 7,304 | 57 | 1,434 | 3.88 |
| 32,768 | before | too slow | 1 | **20,392** | **18,953** | 7,514 | 7,372 | 43 | 73,811 | **13,776** | 138,741 | 6,935 | **29,869** | 7,254 | **14,158** | 8.32 |
| 32,768 | after | too slow | 1 | **13,074** | 9,062 | 6,781 | 39 | 52 | 7,184 | 4,759 | 52,726 | 4,506 | **29,027** | 58 | 6,666 | 9.00 |

## all of 10 channels shown

| Image edge (px) | Version | Outcome | Runs | Open the viewer, to the first image | Add a channel | Pan, first step | Pan, one step | Pan, release to sharp image | Pan, 10 steps, press to sharp image | Pan with mask outlines, one step | Pan with mask outlines, 10 steps, press to sharp image | Zoom to a rectangle | Switch FOV, first visit | Switch FOV, visited before | Show mask outlines | Peak memory (GB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2,048 | before | ok | 3 | 1,575 | 775 | 654 | 640 | 45 | 6,447 | 745 | 7,553 | 243 | 1,483 | 626 | 716 | 0.92 |
| 2,048 | after | ok | 3 | 1,347 | 97 | 37 | 35 | 56 | 408 | 51 | 608 | 48 | 436 | 62 | 101 | 0.95 |
| 4,096 | before | ok | 3 | 1,777 | 1,105 | 858 | 850 | 44 | 8,562 | 1,014 | 10,220 | 692 | 2,793 | 856 | 974 | 1.76 |
| 4,096 | after | ok | 3 | 1,470 | 216 | 41 | 39 | 63 | 452 | 96 | 1,124 | 51 | 1,534 | 67 | 155 | 1.67 |
| 8,192 | before | ok | 3 | 2,528 | 2,740 | 1,887 | 1,894 | 45 | 18,970 | 2,325 | 23,445 | 1,623 | 7,863 | 1,867 | 2,351 | 3.88 |
| 8,192 | after | ok | 3 | 2,010 | 606 | 1,278 | 38 | 60 | 1,682 | 308 | 3,530 | 1,172 | 5,214 | 63 | 359 | 2.34 |
| 16,384 | before | too slow | 1 | 6,590 | **10,574** | 7,477 | 7,529 | 44 | 74,934 | 8,989 | 89,941 | 6,974 | **31,802** | 6,390 | 8,774 | 4.29 |
| 16,384 | after | too slow | 1 | 4,590 | 2,483 | 6,441 | 40 | 62 | 6,864 | 1,119 | 12,383 | 4,670 | **22,058** | 64 | 1,332 | 3.77 |
| 32,768 | before | not run (stopped at a smaller size) | |  |  |  |  |  |  |  |  |  |  |  |  | |
| 32,768 | after | not run (stopped at a smaller size) | |  |  |  |  |  |  |  |  |  |  |  |  | |
