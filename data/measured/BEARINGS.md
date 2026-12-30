# ForgeMind | Bearing degradation research • v1

Derived from the six complete PRONOSTIA Learning_set experiments, IEEE PHM 2012 challenge. Physical bearings degraded under accelerated laboratory loads. No simulated signals, interpolated missing samples or replicated test prefixes. Test_set and Full_Test_Set were excluded. This is a research benchmark. The public mirror does not establish permission for commercial redistribution. Confirm rights with the data owner before commercial use or redistribution.

Source and protocol: https://github.com/Lucky-Loek/ieee-phm-2012-data-challenge-dataset/blob/master/IEEEPHM2012-Challenge-Details.pdf
Credit: Patrick Nectoux, Rafael Gouriveau, Kamal Medjaher, Emmanuel Ramasso, Brigitte Morello, Nourredine Zerhouni and Christophe Varnier, PRONOSTIA: An Experimental Platform for Bearings Accelerated Life Test, IEEE International Conference on Prognostics and Health Management, 2012.

## Data contract

The included bearings.parquet can also be regenerated with a CSV copy. Each row represents one 0.1 second acquisition sampled at 25.6 kHz, containing 2,560 samples per axis. Snapshot i maps to Learning_set/<bearing_id>/acc_<i padded to five digits>.csv. Horizontal and vertical accelerations are summarised separately. RMS, absolute peak, population standard deviation and peak-to-peak range are in g. Crest factor (absolute peak divided by RMS) and Pearson kurtosis (normal reference 3) are unitless. rpm and load_n are the documented test settings, not instantaneous sensor readings.

The target nominal_seconds_to_last equals the number of remaining numbered snapshots multiplied by the nominal ten-second interval. It is derived after observing the run, not a measured clock interval or guaranteed lifetime. The protocol specifies a 20 g vibration stopping criterion. The exact crossing may not appear in a recorded snapshot. Do not translate accelerated time into factory hours.

## Evaluation

Use only bearing_schema.json features. Never include the target, split, bearing ID, snapshot number, total run length or statistics calculated from future observations. Train on four bearings, validate on Bearing1_2 and reserve Bearing2_2 for testing. Set windows within a bearing in increasing snapshot order, using only current and preceding measurements. Fit scaling on training bearings. Report absolute errors in nominal seconds by bearing. Six bearings are too few for reliable field confidence intervals. No model is deployed.

## Rebuild

Install the repository root requirements.txt using Python 3.12. Download the original mirror archive as b.zip in this folder and run python bearings.py. The script checks the archive commit and snapshot sequence, dimensions, finite values, duplicate feature vectors and Parquet round-trip.
https://codeload.github.com/Lucky-Loek/ieee-phm-2012-data-challenge-dataset/zip/refs/heads/master
558876e6ea76a803265a744a94e67f67cad7a1ea2c799e6ec42665187e6789d1  b.zip
