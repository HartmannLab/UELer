# UELer cell-table operations, before/after — 3c80506 vs working tree

macOS-26.7.3-arm64-arm-64bit · 12 CPUs · 18.0 GB RAM · Python 3.10.20 · pandas 2.3.3 · anndata 0.11.4
Storage: {'mountpoint': '/', 'fstype': 'apfs'}
Median of 3 runs per version, interleaved, one process per run. Wall time in the kernel; peak RSS is the process's peak over the whole run (viewer, table, plugins). KB to the browser: the main canvas's frames plus every other widget message.
Transfer = the KB sent at 13.4 Mbit/s plus one round trip of 63 ms: what a remote user waits for on top of the kernel time.


## 3 FOVs, 8192×8192 px, 10 channels, 192,000 cells/FOV · table as csv

| Operation | Before (ms) | After (ms) | Change | KB to the browser, before → after | Transfer (ms), before → after |
| --- | --- | --- | --- | --- | --- |
| Load the cell table | 1541 | 990 | -36 % | 13 → 14 | 71 → 71 |
| Show the viewer with the table (plugins built) | 453 | 426 | -6 % | 186 → 203 | 177 → 187 |
| Lasso around the central quarter | 51902 | 508 | -99 % | 9 → 190 | 69 → 179 |
| Cell Gallery, 20 tiles | 6614 | 607 | -91 % | 522 → 538 | 382 → 392 |
| Cell Gallery, 100 tiles | 33520 | 761 | -98 % | 2633 → 2638 | 1673 → 1676 |
| Write the table back as h5ad | 481 | 464 | -4 % | 8 → 8 | 68 → 68 |
| Peak memory (MB) | 2904.6 | 2412.1 | — | — | — |

