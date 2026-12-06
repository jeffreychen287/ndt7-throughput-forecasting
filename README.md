# When Does Smoothing Help Inside a Speed Test?

Jeffrey Chen · Advanced Computer Networks · The University of Texas at Austin

Code for comparing the latest observed interval, a trailing mean, a random forest and a Transformer when predicting next-second throughput in Measurement Lab NDT7 speed tests. The primary metric averages absolute prediction errors within each test, then across tests. The follow-up studies examine departures from the recent mean, past-snapshot thinning, matched TCP features, transfer to uploads and offline stopping policies.

## Code map

- `ACN_Project/` contains the BigQuery SQL and collector, network selection, parsing, chronological splitting, model evaluation, and a forecast-boundary check.
- `ndt-predict/ndtpred/` contains the snapshot cleaner and learned model implementations.
- `followup/` contains the ablations, mechanism analysis, upload SQL and evaluation, stopping-policy replay, and figure code.
- `scripts/` contains scoring checks and annual figure generation.

## Verify the code locally

Set up a Python environment using the recorded dependencies and run the fixture-based tests and forecast-boundary check from the repository root:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m pytest -q ACN_Project
python ACN_Project/check_boundary.py
```

These checks run locally without measurement downloads or cloud authentication. The boundary check compares historical features and encodings before and after truncating or perturbing later observations.

## Analysis entry points

With the original daily extraction partitions in the paths specified by `ACN_Project/year_windows.py` and `followup/transfer.py`, the core pipeline is:

```sh
python ACN_Project/year_windows.py
python ACN_Project/year_study.py
python scripts/verify_scores.py
python followup/mechanism.py
python followup/tcp.py
python followup/control.py
python followup/replay.py
python followup/transfer.py
```

This repository distributes source code. Data-dependent commands require the corresponding inputs and write outputs in the project tree. The public measurement source is [Measurement Lab NDT](https://www.measurementlab.net/tests/ndt/). The BigQuery collector is a separate entry point; live queries can incur charges.
