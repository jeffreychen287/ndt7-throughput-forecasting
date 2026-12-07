# When Does Smoothing Help Inside a Speed Test?

Jeffrey Chen · Advanced Computer Networks · The University of Texas at Austin

Code for comparing the latest observed interval, a trailing mean, a random forest and a Transformer when predicting next-second throughput in Measurement Lab NDT7 speed tests. The primary metric averages absolute prediction errors within each test, then across tests. The follow-up studies examine departures from the recent mean, past-snapshot thinning, matched TCP features, transfer to uploads and offline stopping policies.

## Reproduce the submitted report

From a checkout of the [v1.0-report release](https://github.com/jeffreychen287/ndt7-throughput-forecasting/releases/tag/v1.0-report), install NumPy, pandas, PyArrow and Matplotlib (the study versions are in `requirements-lock.txt`). Save the release asset beside this README and run:

```sh
curl -fL -o report-data.zip https://github.com/jeffreychen287/ndt7-throughput-forecasting/releases/download/v1.0-report/report-data.zip
python reproduce_report.py
```

The command checks the archive SHA-256, prints the eight headline scores, and writes the three report tables, three reconstructed figure PNGs, thinning and departure contrasts, and paired date-bootstrap results to `reproduced/`. It uses saved observations and predictions and runs offline after the download.

| Report item | Release input | Readable summary in this repository |
| --- | --- | --- |
| Figure 1, illustrated forecast at 6.623043 s | `example/figure1.csv`, with origin and join key in `example/figure1.json` | The script computes both baselines and target from counter differences. The trace was the lexicographically first forecasting-eligible original download ID on November 1, and the marked spike was selected for illustration. |
| Table 1, download errors; upload comparison | `downloads.parquet`, `uploads.parquet` | `ACN_Project/year/metrics.csv`, `followup/transfer_scores.csv`, `followup/strata.csv` |
| Figure 2, departures; fixed-target thinning | `downloads.parquet`, `thinning.parquet` | `followup/departures.csv`, `followup/thinning.csv` |
| Table 2, matched TCP measurements | `tcp.parquet` | `followup/incremental.csv` |
| Table 3 and Figure 3, stopping replay | `policies.parquet` | `followup/policies.csv` |
| Bootstrap uncertainty | Test errors from the download and upload Parquets | Annual date-level error sums and counts in `ACN_Project/year/days.csv`; reference intervals in `final/paired_day_intervals.csv` and `followup/upload_paired.csv` |

### Data definitions and scope

The M-Lab NDT Data Set, sampled dates January 1–December 31, 2025, BigQuery table `measurement-lab.ndt.ndt7`. Measurement Lab releases its public test data under CC0 1.0. See the [NDT dataset](https://www.measurementlab.net/tests/ndt/) and [M-Lab data catalog and attribution guidance](https://www.measurementlab.net/data/). Model predictions, derived errors and analysis are from this project.

- All five Parquets use release-local integer test identifiers. IDs join across the download, thinning, TCP, stopping and Figure 1 records. Original UUIDs, client IPs, precise wall-clock timestamps and billing records are omitted. The processed records retain the collection date, client ASN where applicable and within-test elapsed times needed for the analyses.
- The two forecast cohorts contain 113,228 download windows (6,577 tests) and 233,087 upload windows (9,527 tests). `t_anchor` is elapsed seconds; `target` is the next-second average in Mbps. `last` and `persistence` use the most recent interval; `mean` is the trailing second. Downloads use sender-acknowledged bytes and uploads use receiver-observed bytes.
- TCP variants share 46,063 windows. `cv` is past rate volatility; `masked_rate` is the fixed-width control, `rtt` adds RTT and variation, `retrans` adds retransmissions, and `both` adds both. `rate` is the original smaller encoder. Thinning has 90,863 matched origins; join `anchor` to download `t_anchor`. Targets remain fixed.
- The 126,000 stopping rows cover nine settings per test across 4,000 development and 10,000 evaluation tests. Fixed settings are seconds; other settings are fractional tolerances. `ae` is absolute Mbps error; `relative_error` and `fraction_saved` are fractions. `never` records reaching the final observation. Table 3 settings are chosen using September outcomes.
- The Figure 1 CSV contains original server elapsed time (microseconds) and cumulative BytesAcked (bytes) from one illustrative download. The raw full collection and fitted checkpoints are outside this release. Secondary horizon/seed and calibration results are supplied as summaries. `followup/FREEZE.md` records follow-up definitions and `ACN_Project/year/freeze.sha256` identifies the annual frozen implementation.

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

Full-pipeline data-dependent commands require the original extraction partitions and write outputs in the project tree. The public measurement source is [Measurement Lab NDT](https://www.measurementlab.net/tests/ndt/). The BigQuery collector is a separate entry point; live queries can incur charges.
