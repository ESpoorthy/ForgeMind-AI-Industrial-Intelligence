# Industrial field records

This collection is separate from the [three measured training tables](../measured). The dashboard does not load it. The [file manifest](manifest.csv) lists all 28 archive members, byte sizes, source links and SHA-256 digests.

## Retrieve the files

From the repository root, run the following command with Python 3.11 or newer. No packages, account or network connection are needed after checkout.

```sh
python data/field/restore.py
```

Open the two ZIPs in `data/field/local/`. Each includes a README with source details and caveats. The numbered files in `archives/` are consecutive byte ranges of those ZIPs, with a maximum of 6,000,000 bytes each. Keep all parts together. To verify both SHA-256 digests and every ZIP member without keeping a local copy, run `python data/field/restore.py --check`. A mismatched existing file is never overwritten.

| Archive | Parts | Contents |
| --- | ---: | --- |
| ForgeMind-Industrial-Field-Data.zip | 11 | Centrifuge telemetry, press records, factory stoppages, excavator work orders, packaging alarms, meteorological mast readings, Polish turbine data and incident references |
| ForgeMind-EDP-Field-Logs.zip | 15 | Four EDP turbine signal histories, two operational event logs and one component logbook |

## Evidence and limits

* **Arab Potash Company.** D. A. Alqaraleh's [Sulzer centrifuge export](https://doi.org/10.5281/zenodo.17885723) includes 525,600 minute readings in two formats. CSV and XLSX cover the same observations. There is no confirmed failure log for this machine.
* **Hydraulic presses.** Afandi and Lokajaya's [PT Elang Jagad study](https://doi.org/10.30813/jiems.v16i2.4760) reports four dated pump failures and component downtime. The two CSV transcriptions use ISO dates and decimal points. The first unknown interval is blank. Anapa, Güzel and Yozgatligil's [H2 operating series](https://doi.org/10.5281/zenodo.19001598) comes from a different plant.
* **Manufacturing.** P. Ntoas's [brick production line](https://doi.org/10.5281/zenodo.17855209) has 1,175 populated stop records, including a conveyor drive belt stoppage. Dalle Pezze et al.'s [ALPI](https://doi.org/10.17632/4nhx2x67cd.1) contains 444,834 packaging machine alarms. Neither alarms nor scheduled stops establish equipment failure.
* **Excavators.** The original [NIST Nestor v0.3 release](https://github.com/usnistgov/nestor/tree/v0.3/nestor/datasets) contains 5,485 work-order rows for five excavators with expenses in AUD. The archive includes NIST's notice and provenance. See the [field definitions](https://pages.nist.gov/nestor/nestor/datasets/).
* **Wind.** Kijanowski et al.'s [EDP release](https://doi.org/10.17632/zjxjnjp3xs.2) provides publisher-filtered F99 readings. Seven of 28 logbook entries refer to T09, which has no corresponding sensor file. The remaining 21 match by turbine ID only. The [Polish turbine](https://doi.org/10.17632/3sys4562ny.2) from Barszcz et al. is a separate asset.
* **Incidents.** The field archive includes references for two Indian National Green Tribunal reactor investigations and 22 selected BARPI cases. An incident report supplies context. Linking it to unrelated telemetry would create a false label.

No simulated readings, deliberately induced faults or generated labels were added to this collection. The source records do not provide a single shared asset history linking all measurements, failures, work orders, downtime and costs. Preserve the individual source terms and attribution. The repository licence covers code. The Zenodo and Mendeley datasets linked above are listed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Review original rights before redistribution.

## Optional BARPI reference

[BARPI's ARIA export](https://www.data.gouv.fr/datasets/mise-a-disposition-de-lintegralite-de-la-base-aria-analyse-recherche-et-information-sur-les-accidents-du-barpi) is separate and excluded from Git. BARPI requires attribution and limits reuse to non-commercial purposes. The export requests prior agreement for modification or incorporation into other products. Keep it out of training and public repositories.

For permitted non-commercial reference, `python data/field/restore.py --barpi` downloads the unchanged October 2026 CSV from the French government and verifies its SHA-256 hash. It stays under the ignored `local/` directory. The first seven lines are publisher notices and metadata. Use Windows-1252 encoding and a semicolon delimiter.
