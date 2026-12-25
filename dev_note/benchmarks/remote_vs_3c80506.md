# UELer from a browser, on a remote server — before/after

Browser side: from the input until the frame is decoded on screen, as `LatencyTimer`'s browser panel measures it. Median over sessions.

Kernel and data on a cluster node (Linux x86_64, 2 × AMD EPYC 7763, 128 cores / 256 threads, 2 TB RAM, data on NFS v4 network storage, Python 3.10, matplotlib 3.10.7; shared with other users' jobs), browser in VS Code 1.150 on Windows over the office network. Synthetic dataset, preset M (50 FOVs, 1024² px, 10 channels). Canvas 952 × 952 device px, pixel ratio 1. The same three channels at the start and the same three added in every session. 3c80506 sends PNG; the working tree was set to JPEG (Advanced Settings → Frame format). Three sessions per version, alternating; each interaction three times per session (`tools/benchmark/remote_session.ipynb`), 2026-12-24.

## cluster JupyterHub, office network, VS Code

| Measure | 3c80506, png (3 sessions) | working tree, jpeg (3 sessions) | Change |
| --- | --- | --- | --- |
| Drag: frame interval while dragging | 788.4 ms | 300.4 ms | -62 % |
| Drag: input → frame on screen while dragging | 612.7 ms | 269.8 ms | -56 % |
| Drag: frame size while dragging | 538.7 KB | 134.6 KB | -75 % |
| Drag: release → sharp frame on screen | 1400.7 ms | 354.5 ms | -75 % |
| Drag: sharp frame size | 732.8 KB | 151.5 KB | -79 % |
| Widget change: input → first frame on screen | 1164.8 ms | 983.4 ms | -16 % |
| Widget change: input → full frame on screen | 1164.8 ms | 983.4 ms | -16 % |
| Widget change: full frame size | 835 KB | 190.8 KB | -77 % |
| Scroll: input → full frame on screen | 881.4 ms | – | — |
| Browser decode per frame | 47.2 ms | 62 ms | +31 % |
| Link: round trip, throughput (kernel → browser) | 65.0 ms, 13.5 Mbit/s | 61.0 ms, 13.3 Mbit/s | — |

The scroll row comes from stray mouse-wheel events (wheel zoom is not in the interaction list) and is not part of the comparison.
