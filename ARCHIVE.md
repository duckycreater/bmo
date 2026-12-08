## Pi 5 source archive

The root contains the source deployed in the Pi 5 release `20261101-bmo-e2e-v2-09-identity-protocol`. `release-diffs/` holds source files from earlier Pi 5 releases where they differ from the active release. These directories are partial snapshots, not complete deployments.

`benchmark-summary.json` contains aggregate measurements from saved image-classification benchmark runs. It does not measure the complete badge, disposal and scoring workflow.

The separate local backup contains the original Raspberry Pi user files, model weights, database, snapshots, logs, benchmarks and deployment configuration. Set up a fresh virtual environment and local configuration using `.env.example` when reinstalling from this repository.
