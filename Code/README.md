# Code, in run order

`py run_all.py` runs S01 to S31 in order (`py run_all.py S01 S06` runs a part). Python 3.13; packages in `requirements.txt`.
Inputs are read from `../07_Data` (or `M2_DATA`); outputs go to `work/` and `figures/` (or to `M2_OUT`).
`RUN_ORDER.csv` lists every step, its content and the original file name used in the registration.

`py verify_package.py` checks the files, the registered scripts, the differences from them and the data window; `py verify_package.py <M2_OUT>` also compares every number of the result files with a re-run.

* `common.py`, `m2lib.py`, `closure.py`, `forcing.py`: shared code (paths and constants; numerical kernels; stochastic closure; ERA5 forcing).
* `S00_companion_preprocessing/`: scripts of the companion study that make the files in D1-D4 from the raw station exports and ERA5 downloads. For reference; not run by `run_all.py`.
* S01-S03 fit the model; S04 diagnostics; S05 bootstrap; S06-S11 assessment at the site; S12-S13 national illustration; S14-S17 transfer tests; S18 Sobol; S19-S25 checks and sensitivity; S26-S31 figures.
* S15 downloads the external-site data and is skipped by default, because the data are in D5.
* The scripts differ from the registered originals (`06_Supplementary/registered_files`) only in file names and paths. The originals are the files whose SHA-256 is in `prospective_lock.json`.
* The steps that need the station record (D1) cannot be run without it; S26 and S31 partly, and all tables, can be rebuilt from `D6_results`.
