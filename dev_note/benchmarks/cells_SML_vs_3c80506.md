# UELer cell-table operations, before/after — 3c80506 vs working tree

macOS-26.7.3-arm64-arm-64bit · 12 CPUs · 18.0 GB RAM · Python 3.10.20 · pandas 2.3.3 · anndata 0.11.4
Storage: {'mountpoint': '/', 'fstype': 'apfs'}
Median of 3 runs per version, interleaved, one process per run. Wall time in the kernel; peak RSS is the process's peak over the whole run (viewer, table, plugins).

## 4 FOVs, 1024×1024 px, 10 channels, 3,000 cells/FOV · table as csv

| Operation | Before (ms) | After (ms) | Change |
| --- | --- | --- | --- |
| Load the cell table | 100 | 61 | -39 % |
| Show the viewer with the table (plugins built) | 396 | 380 | -4 % |
| Lasso around the central quarter | 231 | 245 | +6 % |
| Cell Gallery, 20 tiles | 184 | 172 | -7 % |
| Cell Gallery, 100 tiles | 884 | 858 | -3 % |
| Write the table back as h5ad | 196 | 200 | +2 % |
| Peak memory (MB) | 517.6 | 528.1 | — |

## 4 FOVs, 1024×1024 px, 10 channels, 3,000 cells/FOV · table as parquet

| Operation | Before (ms) | After (ms) | Change |
| --- | --- | --- | --- |
| Load the cell table | 116 | 81 | -30 % |
| Show the viewer with the table (plugins built) | 358 | 374 | +5 % |
| Lasso around the central quarter | 228 | 243 | +7 % |
| Cell Gallery, 20 tiles | 178 | 173 | -3 % |
| Cell Gallery, 100 tiles | 861 | 824 | -4 % |
| Write the table back as h5ad | 197 | 204 | +4 % |
| Peak memory (MB) | 529.4 | 515.7 | — |

## 4 FOVs, 1024×1024 px, 10 channels, 3,000 cells/FOV · table as h5ad

| Operation | Before (ms) | After (ms) | Change |
| --- | --- | --- | --- |
| Load the cell table | 266 | 259 | -3 % |
| Show the viewer with the table (plugins built) | 367 | 354 | -3 % |
| Lasso around the central quarter | 227 | 256 | +13 % |
| Cell Gallery, 20 tiles | 175 | 176 | +1 % |
| Cell Gallery, 100 tiles | 851 | 827 | -3 % |
| Write the table back as h5ad | 7 | 7 | +3 % |
| Peak memory (MB) | 523.3 | 516.4 | — |

## 50 FOVs, 1024×1024 px, 10 channels, 5,000 cells/FOV · table as csv

| Operation | Before (ms) | After (ms) | Change |
| --- | --- | --- | --- |
| Load the cell table | 481 | 451 | -6 % |
| Show the viewer with the table (plugins built) | 383 | 401 | +5 % |
| Lasso around the central quarter | 347 | 364 | +5 % |
| Cell Gallery, 20 tiles | 174 | 172 | -1 % |
| Cell Gallery, 100 tiles | 894 | 836 | -6 % |
| Write the table back as h5ad | 292 | 291 | -0 % |
| Peak memory (MB) | 639.8 | 649.7 | — |

## 50 FOVs, 1024×1024 px, 10 channels, 5,000 cells/FOV · table as parquet

| Operation | Before (ms) | After (ms) | Change |
| --- | --- | --- | --- |
| Load the cell table | 117 | 88 | -24 % |
| Show the viewer with the table (plugins built) | 379 | 397 | +5 % |
| Lasso around the central quarter | 359 | 376 | +5 % |
| Cell Gallery, 20 tiles | 175 | 172 | -1 % |
| Cell Gallery, 100 tiles | 854 | 822 | -4 % |
| Write the table back as h5ad | 318 | 306 | -4 % |
| Peak memory (MB) | 685.0 | 661.1 | — |

## 50 FOVs, 1024×1024 px, 10 channels, 5,000 cells/FOV · table as h5ad

| Operation | Before (ms) | After (ms) | Change |
| --- | --- | --- | --- |
| Load the cell table | 349 | 347 | -1 % |
| Show the viewer with the table (plugins built) | 386 | 373 | -3 % |
| Lasso around the central quarter | 349 | 366 | +5 % |
| Cell Gallery, 20 tiles | 170 | 170 | +0 % |
| Cell Gallery, 100 tiles | 848 | 821 | -3 % |
| Write the table back as h5ad | 67 | 61 | -9 % |
| Peak memory (MB) | 619.8 | 620.5 | — |

## 500 FOVs, 512×512 px, 10 channels, 2,000 cells/FOV · table as csv

| Operation | Before (ms) | After (ms) | Change |
| --- | --- | --- | --- |
| Load the cell table | 1688 | 1685 | -0 % |
| Show the viewer with the table (plugins built) | 399 | 416 | +4 % |
| Lasso around the central quarter | 54 | 62 | +14 % |
| Cell Gallery, 20 tiles | 128 | 125 | -3 % |
| Cell Gallery, 100 tiles | 629 | 604 | -4 % |
| Write the table back as h5ad | 664 | 647 | -3 % |
| Peak memory (MB) | 1103.2 | 1079.5 | — |

## 500 FOVs, 512×512 px, 10 channels, 2,000 cells/FOV · table as parquet

| Operation | Before (ms) | After (ms) | Change |
| --- | --- | --- | --- |
| Load the cell table | 92 | 100 | +8 % |
| Show the viewer with the table (plugins built) | 396 | 412 | +4 % |
| Lasso around the central quarter | 53 | 62 | +16 % |
| Cell Gallery, 20 tiles | 126 | 123 | -2 % |
| Cell Gallery, 100 tiles | 614 | 588 | -4 % |
| Write the table back as h5ad | 721 | 713 | -1 % |
| Peak memory (MB) | 1166.4 | 1212.0 | — |

## 500 FOVs, 512×512 px, 10 channels, 2,000 cells/FOV · table as h5ad

| Operation | Before (ms) | After (ms) | Change |
| --- | --- | --- | --- |
| Load the cell table | 654 | 674 | +3 % |
| Show the viewer with the table (plugins built) | 402 | 390 | -3 % |
| Lasso around the central quarter | 53 | 61 | +15 % |
| Cell Gallery, 20 tiles | 126 | 122 | -4 % |
| Cell Gallery, 100 tiles | 609 | 586 | -4 % |
| Write the table back as h5ad | 263 | 272 | +3 % |
| Peak memory (MB) | 827.5 | 819.9 | — |

