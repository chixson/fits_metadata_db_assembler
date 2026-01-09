# fits_metadata_db_assembler

Assemble a local SQLite metadata index for ZTF image products using IRSA metadata queries via `ztfquery`. The index is idempotent (deduped by `meta_id`) and includes a HEALPix pre-index for fast spatial matching.

## Features

- Polite, windowed ingestion from IRSA metadata API
- Deduplication by `meta_id`
- HEALPix pre-index for fast spatial prefiltering
- Nightly feed mode based on `ipac_pub_date`
- Backfill from now to a stop date

## Install

```bash
pip install ztfquery astropy healpy shapely pandas
```

## Credentials

Create a `.irsa` file in the repo root with:

```
<username>
<password>
```

The script writes a local `.ztfquery` config (ignored by git).

## Usage

```bash
# Backwards ingest by obsjd (from start date or now)
python ztf_irsa_indexer.py build --db ztf_irsa.db --window-days 7 --stop-date 2019-01-01

# Nightly feed (forward, by publish date)
python ztf_irsa_indexer.py nightly --db ztf_irsa.db --since-days 2 --window-days 1 --timeout 60

# Nightly backfill (from now backwards, by publish date)
python ztf_irsa_indexer.py nightly-backfill --db ztf_irsa.db --stop-date 2018-01-01 --window-days 0.05 --timeout 60

# Query a moving-object track
python ztf_irsa_indexer.py query --db ztf_irsa.db --track my_track.csv --time-tol 600 --nside 128
```

## Notes

- Use small `--window-days` when IRSA responses are large.
- `--timeout` sets a per-request read timeout in seconds.
- The database and credentials files are ignored by default.

## License

GPL-3.0-only. See `LICENSE`.
