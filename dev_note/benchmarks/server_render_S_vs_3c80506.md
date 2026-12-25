# UELer on the remote server, kernel side — before/after

Headless `compare.py` run in a terminal on the cluster node used for the remote browser sessions (`remote_vs_3c80506.md`): 2 × AMD EPYC 7763, 128 cores / 256 threads, 2 TB RAM, data on NFS v4 network storage, shared with other users' jobs. Command: `compare.py --data <S> --dpr 1 --runs 3 --frame-format jpeg`, 2026-12-25.

Notes on reading it:

- The dataset was generated on the server with `synth.py --fovs 4 --size 1024 --channels 5 --cells 3000` (the README's quick-start line, given by mistake in place of `--preset S`), so it has **5 channels**, not the 10 of the local preset S in `render_SML_vs_3c80506.md`; the two tables are not like for like. `server_render_M952_vs_3c80506.md` repeats the run in the browser sessions' setup.
- The working tree encodes JPEG frames (`--frame-format jpeg`); 3c80506 has no such setting and sends PNG. The column headers say "PNG" for both, as `compare.py` writes them.
- This run has no opening and peak-memory rows: it ran on a checkout from before they were added (the cell-table run, `server_cells_S_vs_3c80506.md`, ran after the checkout was updated).

# UELer before/after — 3c80506 vs working tree

Linux-6.1.0-59-amd64-x86_64-with-glibc2.36 · 256 CPUs · 2003.6 GB RAM · Python 3.10.19 · matplotlib 3.10.7 · ipympl 0.9.8
Median of 3 runs per version, interleaved. Latency = kernel time from the user's input until the PNG showing the correct image is sent; network transfer and browser decode come on top.

## 4 FOVs, 1024×1024 px, 5 channels, 3,000 cells/FOV · canvas 600 CSS px × 1 = 600 px

| Operation | Before (ms) | After (ms) | Change | Frames until correct image, before → after | KB sent until correct, before → after |
| --- | --- | --- | --- | --- | --- |
| Pan, one step (whole FOV in view) | 313 | 126 | -60 % | 2 → 1 | 383 → 351 |
| Pan, one step (zoomed in 4×) | 272 | 22 | -92 % | 2 → 1 | 624 → 51 |
| Pan, one step (mask outlines shown) | 354 | 143 | -60 % | 2 → 1 | 714 → 628 |
| Pan, sharp frame after letting go (whole FOV) | 39 | 56 | +43 % | 1 → 1 | 1 → 91 |
| Zoom to a rectangle | 200 | 27 | -86 % | 2 → 1 | 309 → 61 |
| Add a marker channel | 360 | 105 | -71 % | 1 → 1 | 333 → 84 |
| Show mask outlines | 254 | 115 | -55 % | 1 → 1 | 563 → 210 |
| Switch FOV (first visit) | 410 | 244 | -40 % | 1 → 1 | 358 → 97 |
| Switch FOV while zoomed in (first visit) | 689 | 231 | -66 % | 2 → 1 | 358 → 98 |
| Switch FOV (visited before) | 287 | 69 | -76 % | 1 → 1 | 359 → 97 |
