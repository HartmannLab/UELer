# UELer cell-table operations on the remote server, kernel side — before/after

Headless `compare.py --suite cells` run in a terminal on the cluster node used for the remote browser sessions (`remote_vs_3c80506.md`): 2 × AMD EPYC 7763, 128 cores / 256 threads, 2 TB RAM, data on NFS v4 network storage, shared with other users' jobs. Command: `compare.py --suite cells --data <S> --runs 3 --link 13.4 63`, 2026-12-25; the link is the one measured in the remote sessions.

The dataset was generated on the server with 5 channels, not the 10 of the local preset S in `cells_SML_transfer_vs_3c80506.md`. The "500 cells selected, which exceeds the maximum number of cells to display" lines printed by 3c80506 during the run are its own notice for a selection larger than its display limit; they do not affect the timings.

# UELer cell-table operations, before/after — 3c80506 vs working tree

Linux-6.1.0-59-amd64-x86_64-with-glibc2.36 · 256 CPUs · 2003.6 GB RAM · Python 3.10.19 · pandas 2.3.3 · anndata 0.11.4
Storage: nfs4
Median of 3 runs per version, interleaved, one process per run. Wall time in the kernel; peak RSS is the process's peak over the whole run (viewer, table, plugins). KB to the browser: the main canvas's frames plus every other widget message.
Transfer = the KB sent at 13.4 Mbit/s plus one round trip of 63 ms: what a remote user waits for on top of the kernel time.

## 4 FOVs, 1024×1024 px, 5 channels, 3,000 cells/FOV · table as csv

| Operation | Before (ms) | After (ms) | Change | KB to the browser, before → after | Transfer (ms), before → after |
| --- | --- | --- | --- | --- | --- |
| Load the cell table | 175 | 116 | -34 % | 13 → 13 | 71 → 71 |
| Show the viewer with the table (plugins built) | 922 | 972 | +6 % | 186 → 203 | 177 → 187 |
| Lasso around the central quarter | 322 | 156 | -51 % | 9 → 152 | 69 → 156 |
| Cell Gallery, 20 tiles | 457 | 173 | -62 % | 499 → 532 | 368 → 388 |
| Cell Gallery, 100 tiles | 2395 | 785 | -67 % | 2549 → 2532 | 1621 → 1611 |
| Write the table back as h5ad | 235 | 231 | -2 % | 8 → 8 | 68 → 68 |
| Peak memory (MB) | 430.8 | 443.1 | — | — | — |
