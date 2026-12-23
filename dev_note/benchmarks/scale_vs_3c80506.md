# UELer scaling — 3c80506 vs working tree

macOS-26.7.3-arm64-arm-64bit · 12 CPUs · 18.0 GB RAM · Python 3.10.20 · storage {'mountpoint': '/', 'fstype': 'apfs'}
Memory cap 12.0 GB, time limit 1800.0 s per run, *too slow* above 10.0 s per operation. Table loaded as csv. One run per step and version.

| Step | Version | Outcome | Open the dataset (s) | Load the cell table (s) | Show the viewer (plugins) (s) | Lasso (s) | Gallery, 20 tiles (s) | Gallery, 100 tiles (s) | Write back as h5ad (s) | Peak memory (GB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 125 FOVs, 250,000 cells | before | ok | 1.1 | 0.3 | 0.4 | 0.0 | 0.1 | 0.4 | 0.3 | 0.49 |
| 125 FOVs, 250,000 cells | after | ok | 1.1 | 0.3 | 0.4 | 0.0 | 0.1 | 0.4 | 0.3 | 0.50 |
| 250 FOVs, 500,000 cells | before | ok | 1.1 | 0.6 | 0.4 | 0.0 | 0.1 | 0.4 | 0.4 | 0.59 |
| 250 FOVs, 500,000 cells | after | ok | 1.1 | 0.6 | 0.4 | 0.0 | 0.1 | 0.4 | 0.4 | 0.66 |
| 500 FOVs, 1,000,000 cells | before | ok | 1.1 | 1.1 | 0.4 | 0.0 | 0.1 | 0.4 | 0.6 | 0.92 |
| 500 FOVs, 1,000,000 cells | after | ok | 1.1 | 1.1 | 0.4 | 0.0 | 0.1 | 0.4 | 0.6 | 0.93 |
| 1,000 FOVs, 2,000,000 cells | before | ok | 1.1 | 2.3 | 0.4 | 0.0 | 0.1 | 0.5 | 1.2 | 1.27 |
| 1,000 FOVs, 2,000,000 cells | after | ok | 1.2 | 2.3 | 0.5 | 0.0 | 0.1 | 0.4 | 1.2 | 1.37 |
| 2,000 FOVs, 4,000,000 cells | before | ok | 1.2 | 4.6 | 0.5 | 0.0 | 0.1 | 0.5 | 2.5 | 1.89 |
| 2,000 FOVs, 4,000,000 cells | after | ok | 1.2 | 4.5 | 0.6 | 0.0 | 0.1 | 0.5 | 2.5 | 2.20 |
| 4,000 FOVs, 8,000,000 cells | before | ok | 2.0 | 9.5 | 0.8 | 0.0 | 0.1 | 0.5 | 5.3 | 3.31 |
| 4,000 FOVs, 8,000,000 cells | after | ok | 1.5 | 8.9 | 0.8 | 0.0 | 0.1 | 0.4 | 5.3 | 3.34 |
| 8,000 FOVs, 16,000,000 cells | before | too slow | 2.7 | **18.3** | 1.1 | 0.0 | 0.1 | 0.4 | 9.9 | 6.02 |
| 8,000 FOVs, 16,000,000 cells | after | too slow | 1.8 | **18.2** | 1.1 | 0.0 | 0.1 | 0.5 | 9.9 | 6.38 |
