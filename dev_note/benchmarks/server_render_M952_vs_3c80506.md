# UELer on the remote server, kernel side, in the browser sessions' setup — before/after

Headless `compare.py` run in a terminal on the cluster node of the remote browser sessions (`remote_vs_3c80506.md`), on the same dataset (preset M: 50 FOVs, 1024² px, 10 channels) and canvas (952 device px, pixel ratio 1) as those sessions, the working tree sending JPEG frames and 3c80506 PNG. Server: 2 × AMD EPYC 7763, 128 cores / 256 threads, 2 TB RAM, data on NFS v4 network storage, shared with other users' jobs. Command: `compare.py --data <M> --dpr 1 --canvas-px 952 --runs 3 --frame-format jpeg`, 2026-12-25. The column headers say "PNG" for both versions, as `compare.py` writes them.

The frames match the browser sessions: a widget change sends 190–195 KB here and 190.8 KB was measured in the browser (3c80506: 638–942 KB here, 835 KB in the browser).

# UELer before/after — 3c80506 vs working tree

Linux-6.1.0-59-amd64-x86_64-with-glibc2.36 · 256 CPUs · 2003.6 GB RAM · Python 3.10.19 · matplotlib 3.10.7 · ipympl 0.9.8
Median of 3 runs per version, interleaved. Latency = kernel time from the user's input until the PNG showing the correct image is sent; network transfer and browser decode come on top.

## 50 FOVs, 1024×1024 px, 10 channels, 5,000 cells/FOV · canvas 952 CSS px × 1 = 952 px

| Operation | Before (ms) | After (ms) | Change | Frames until correct image, before → after | KB sent until correct, before → after |
| --- | --- | --- | --- | --- | --- |
| Pan, one step (whole FOV in view) | 612 | 82 | -87 % | 2 → 1 | 758 → 141 |
| Pan, one step (zoomed in 4×) | 194 | 35 | -82 % | 2 → 1 | 135 → 111 |
| Pan, one step (mask outlines shown) | 657 | 102 | -84 % | 2 → 1 | 1374 → 127 |
| Pan, sharp frame after letting go (whole FOV) | 63 | 82 | +30 % | 1 → 1 | 4 → 195 |
| Zoom to a rectangle | 383 | 57 | -85 % | 2 → 1 | 545 → 118 |
| Add a marker channel | 707 | 134 | -81 % | 1 → 1 | 808 → 190 |
| Show mask outlines | 446 | 141 | -69 % | 1 → 1 | 942 → 542 |
| Switch FOV (first visit) | 978 | 410 | -58 % | 1 → 1 | 638 → 195 |
| Switch FOV while zoomed in (first visit) | 1098 | 427 | -61 % | 2 → 1 | 650 → 197 |
| Switch FOV (visited before) | 535 | 114 | -79 % | 1 → 1 | 640 → 195 |
| Open the viewer (construction) | 2788 ms | 3498 ms | +25 % | — | — |
| First frame after opening | 371 ms | 291 ms | -22 % | — | — |
| Peak memory of the process | 430 MB | 521 MB | +21 % | — | — |
