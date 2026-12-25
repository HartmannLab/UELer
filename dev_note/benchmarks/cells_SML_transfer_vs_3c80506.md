# UELer cell-table operations, before/after — 3c80506 vs working tree

macOS-26.7.3-arm64-arm-64bit · 12 CPUs · 18.0 GB RAM · Python 3.10.20 · pandas 2.3.3 · anndata 0.11.4
Storage: {'mountpoint': '/', 'fstype': 'apfs'}
Median of 3 runs per version, interleaved, one process per run. Wall time in the kernel; peak RSS is the process's peak over the whole run (viewer, table, plugins). KB to the browser: the main canvas's frames plus every other widget message.
Transfer = the KB sent at 13.4 Mbit/s plus one round trip of 63 ms: what a remote user waits for on top of the kernel time.


## 4 FOVs, 1024×1024 px, 10 channels, 3,000 cells/FOV · table as csv

| Operation | Before (ms) | After (ms) | Change | KB to the browser, before → after | Transfer (ms), before → after |
| --- | --- | --- | --- | --- | --- |
| Load the cell table | 97 | 62 | -37 % | 13 → 14 | 71 → 71 |
| Show the viewer with the table (plugins built) | 362 | 377 | +4 % | 186 → 203 | 177 → 187 |
| Lasso around the central quarter | 237 | 76 | -68 % | 9 → 153 | 69 → 156 |
| Cell Gallery, 20 tiles | 172 | 48 | -72 % | 494 → 526 | 365 → 385 |
| Cell Gallery, 100 tiles | 845 | 200 | -76 % | 2524 → 2505 | 1606 → 1595 |
| Write the table back as h5ad | 192 | 196 | +2 % | 8 → 8 | 68 → 68 |
| Peak memory (MB) | 512.9 | 511.8 | — | — | — |

## 50 FOVs, 1024×1024 px, 10 channels, 5,000 cells/FOV · table as csv

| Operation | Before (ms) | After (ms) | Change | KB to the browser, before → after | Transfer (ms), before → after |
| --- | --- | --- | --- | --- | --- |
| Load the cell table | 483 | 455 | -6 % | 13 → 14 | 71 → 71 |
| Show the viewer with the table (plugins built) | 384 | 399 | +4 % | 187 → 204 | 177 → 188 |
| Lasso around the central quarter | 358 | 78 | -78 % | 9 → 156 | 69 → 158 |
| Cell Gallery, 20 tiles | 174 | 49 | -72 % | 479 → 511 | 356 → 376 |
| Cell Gallery, 100 tiles | 841 | 201 | -76 % | 2439 → 2422 | 1554 → 1544 |
| Write the table back as h5ad | 294 | 295 | +1 % | 8 → 8 | 68 → 68 |
| Peak memory (MB) | 637.2 | 611.4 | — | — | — |

## 500 FOVs, 512×512 px, 10 channels, 2,000 cells/FOV · table as csv

| Operation | Before (ms) | After (ms) | Change | KB to the browser, before → after | Transfer (ms), before → after |
| --- | --- | --- | --- | --- | --- |
| Load the cell table | 1666 | 1658 | -1 % | 13 → 14 | 71 → 71 |
| Show the viewer with the table (plugins built) | 399 | 413 | +4 % | 197 → 214 | 183 → 194 |
| Lasso around the central quarter | 53 | 32 | -39 % | 9 → 106 | 69 → 128 |
| Cell Gallery, 20 tiles | 135 | 45 | -67 % | 497 → 516 | 367 → 378 |
| Cell Gallery, 100 tiles | 667 | 192 | -71 % | 2494 → 2495 | 1588 → 1588 |
| Write the table back as h5ad | 633 | 641 | +1 % | 8 → 8 | 68 → 68 |
| Peak memory (MB) | 1154.1 | 1075.4 | — | — | — |

