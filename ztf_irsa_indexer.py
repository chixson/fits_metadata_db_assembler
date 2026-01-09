#!/usr/bin/env python3
"""
ztf_irsa_indexer.py

Polite, backwards ingestion of ZTF science-image metadata from IRSA using ztfquery.

Example (build index for the last 30 days, backwards from now, 7-day windows):
  python ztf_irsa_indexer.py build --db ztf_irsa.db --window-days 7 --stop-days 30 --nside 128

Example (run until a date):
  python ztf_irsa_indexer.py build --db ztf_irsa.db --window-days 7 --stop-date 2019-01-01

Nightly feed (ingest by publish date for last 2 days):
  python ztf_irsa_indexer.py nightly --db ztf_irsa.db --since-days 2 --window-days 1

Nightly backfill (from now back to a stop date):
  python ztf_irsa_indexer.py nightly-backfill --db ztf_irsa.db --stop-date 2018-01-01 --window-days 1 --timeout 60

Query a CSV track (columns: time,ra,dec where time is MJD or ISO):
  python ztf_irsa_indexer.py query --db ztf_irsa.db --track my_track.csv --time-tol 600 --nside 128
"""

import argparse
import json
import os
import sqlite3
import time
from configparser import ConfigParser
from datetime import datetime, timedelta, timezone

import healpy as hp
import numpy as np
import pandas as pd
from astropy.time import Time
from shapely.geometry import Point, Polygon

# ztfquery provides a friendly wrapper of the IRSA metadata API
try:
    from ztfquery.query import get_metadata
except Exception as e:
    raise RuntimeError("ztfquery is required. Install with: pip install ztfquery") from e

# -------------------------
# DB helpers
# -------------------------

def init_db(db_path):
    conn = sqlite3.connect(db_path)
    c = conn.cursor()
    c.execute(
        """
    CREATE TABLE IF NOT EXISTS images (
        meta_id INTEGER PRIMARY KEY,       -- unique metadata id from IRSA
        ipac_gid INTEGER,
        ipac_pub_date TEXT,
        obsjd REAL,                        -- Julian Date
        mjd REAL,                          -- Modified Julian Date (for convenience)
        obsdate TEXT,
        ra_center REAL,
        dec_center REAL,
        filtercode TEXT,
        exptime REAL,
        field INTEGER,
        ccdid INTEGER,
        qid INTEGER,
        filefracday TEXT,
        ra1 REAL, dec1 REAL,
        ra2 REAL, dec2 REAL,
        ra3 REAL, dec3 REAL,
        ra4 REAL, dec4 REAL,
        corners_json TEXT,
        hdr_json TEXT                       -- optional place for extra header-like info (kept small)
    );
    """
    )
    c.execute("PRAGMA table_info(images);")
    cols = {row[1] for row in c.fetchall()}
    if "ipac_pub_date" not in cols:
        c.execute("ALTER TABLE images ADD COLUMN ipac_pub_date TEXT;")
    c.execute("CREATE INDEX IF NOT EXISTS idx_images_mjd ON images(mjd);")
    c.execute("CREATE INDEX IF NOT EXISTS idx_images_ipac_gid ON images(ipac_gid);")
    c.execute("CREATE INDEX IF NOT EXISTS idx_images_ipac_pub_date ON images(ipac_pub_date);")
    c.execute(
        """
    CREATE TABLE IF NOT EXISTS image_healpix (
        image_id INTEGER,
        healpix INTEGER,
        PRIMARY KEY (image_id, healpix)
    );
    """
    )
    c.execute("CREATE INDEX IF NOT EXISTS idx_healpix ON image_healpix(healpix);")
    conn.commit()
    return conn


def ensure_irsa_credentials():
    irsa_path = os.path.join(os.getcwd(), ".irsa")
    if not os.path.isfile(irsa_path):
        return

    config_path = os.path.join(os.getcwd(), ".ztfquery")
    try:
        from ztfquery import io as zio

        zio._ENCRYPT_FILE = config_path
    except Exception as e:
        print(f"Warning: failed to configure ztfquery config path: {e}")

    config = ConfigParser()
    if os.path.exists(config_path):
        config.read(config_path)
        if "irsa" in config.sections():
            return

    with open(irsa_path, "r", encoding="utf-8") as fh:
        lines = [line.strip() for line in fh if line.strip()]
    if len(lines) < 2:
        print("Warning: .irsa file format invalid; expected username and password on separate lines.")
        return

    username, password = lines[0], lines[1]
    try:
        from ztfquery import io as zio

        zio._ENCRYPT_FILE = config_path
        zio.set_account("irsa", username=username, password=password, test=False, force=True)
        print("Loaded IRSA credentials from .irsa into .ztfquery.")
    except Exception as e:
        print(f"Warning: failed to load .irsa credentials into ztfquery config: {e}")


def configure_irsa_timeout(timeout):
    if timeout is None:
        return
    try:
        import ztfquery.metasearch as ms

        if not hasattr(ms, "_requests_get_original"):
            ms._requests_get_original = ms.requests.get

        def _get(url, **kwargs):
            if "timeout" not in kwargs:
                kwargs["timeout"] = timeout
            return ms._requests_get_original(url, **kwargs)

        ms.requests.get = _get
        print(f"Set IRSA request timeout to {timeout}s.")
    except Exception as e:
        print(f"Warning: failed to set IRSA request timeout: {e}")


def _to_datetime_utc(value):
    if value is None:
        return None
    if isinstance(value, datetime):
        dt = value
    else:
        try:
            dt = datetime.fromisoformat(str(value))
        except Exception:
            dt = Time(value).to_datetime(timezone=timezone.utc)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _format_ipac_date(dt):
    return dt.strftime("%Y-%m-%d %H:%M:%S")


def insert_image_and_healpix(conn, meta_row, healpix_list):
    """
    Insert metadata row into images table if not present (meta_id as primary key).
    `meta_row` is a dict with keys aligned to images columns.
    """
    c = conn.cursor()
    corners_json = json.dumps(meta_row.get("corners")) if meta_row.get("corners") else None
    hdr_json = json.dumps(meta_row.get("hdr_small", {}))
    # Use INSERT OR IGNORE style to avoid duplicates
    c.execute(
        """
    INSERT OR IGNORE INTO images (meta_id, ipac_gid, ipac_pub_date, obsjd, mjd, obsdate, ra_center, dec_center,
                                 filtercode, exptime, field, ccdid, qid, filefracday,
                                 ra1,dec1,ra2,dec2,ra3,dec3,ra4,dec4, corners_json, hdr_json)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """,
        (
            meta_row.get("meta_id"),
            meta_row.get("ipac_gid"),
            meta_row.get("ipac_pub_date"),
            meta_row.get("obsjd"),
            meta_row.get("mjd"),
            meta_row.get("obsdate"),
            meta_row.get("ra"),
            meta_row.get("dec"),
            meta_row.get("filtercode"),
            meta_row.get("exptime"),
            meta_row.get("field"),
            meta_row.get("ccdid"),
            meta_row.get("qid"),
            meta_row.get("filefracday"),
            meta_row.get("ra1"),
            meta_row.get("dec1"),
            meta_row.get("ra2"),
            meta_row.get("dec2"),
            meta_row.get("ra3"),
            meta_row.get("dec3"),
            meta_row.get("ra4"),
            meta_row.get("dec4"),
            corners_json,
            hdr_json,
        ),
    )
    conn.commit()
    # If inserted (i.e., newly present), attach healpix rows
    c.execute("SELECT rowid FROM images WHERE meta_id = ?", (meta_row.get("meta_id"),))
    r = c.fetchone()
    if r:
        image_rowid = r[0]
        rows = [(image_rowid, int(h)) for h in set(healpix_list)]
        c.executemany(
            "INSERT OR IGNORE INTO image_healpix (image_id, healpix) VALUES (?, ?)", rows
        )
        conn.commit()


# -------------------------
# HEALPix helpers
# -------------------------

def healpix_for_image_sampling(corners, nside=128, sample_n=20):
    """
    Sample a grid inside the image (bilinear interpolation of corner coords)
    and compute unique healpix cells.
    corners: list of 4 [ra,dec] floats in order ra1..ra4
    """
    if not corners or corners[0][0] is None:
        return []
    c00 = np.array(corners[0])
    c10 = np.array(corners[1])
    c11 = np.array(corners[2])
    c01 = np.array(corners[3])
    us = np.linspace(0, 1, sample_n)
    vs = np.linspace(0, 1, sample_n)
    ras = []
    decs = []
    for u in us:
        for v in vs:
            p = (1 - u) * (1 - v) * c00 + u * (1 - v) * c10 + u * v * c11 + (1 - u) * v * c01
            ras.append(p[0])
            decs.append(p[1])
    ras = np.array(ras)
    decs = np.array(decs)
    theta = np.deg2rad(90.0 - decs)
    phi = np.deg2rad(ras % 360.0)
    pix = hp.ang2pix(nside, theta, phi, nest=False)
    return np.unique(pix).tolist()


# -------------------------
# Polite backwards ingestion
# -------------------------

def build_irsa_index(
    db_path,
    window_days=7,
    step_sleep=1.0,
    nside=128,
    sample_n=20,
    start_date=None,
    stop_date=None,
    stop_days=None,
    kind="sci",
    colnames=None,
    retry_attempts=3,
    timeout=None,
):
    """
    window_days: size of JD window to request at once (days).
    step_sleep: seconds to sleep between successive IRSA queries (politeness).
    stop_date: ISO date string to stop at (earliest date), optional.
    stop_days: alternative to stop_date; stop after going back stop_days into the past.
    kind: 'sci' (science images) by default.
    colnames: list or comma-separated string of columns to request from IRSA. If None a sensible set is used.
    """
    conn = init_db(db_path)
    ensure_irsa_credentials()
    configure_irsa_timeout(timeout)
    # default columns include corners (ra1..dec4) and identifiers
    if colnames is None:
        colnames = ",".join(
            [
                "meta_id",
                "ipac_gid",
                "ipac_pub_date",
                "obsjd",
                "obsdate",
                "ra",
                "dec",
                "ra1",
                "dec1",
                "ra2",
                "dec2",
                "ra3",
                "dec3",
                "ra4",
                "dec4",
                "filtercode",
                "exptime",
                "field",
                "ccdid",
                "qid",
                "filefracday",
            ]
        )
    # compute JD now and stop JD
    if start_date:
        end_jd = float(Time(start_date).jd)
    else:
        end_jd = float(Time(datetime.now(timezone.utc)).jd)
    if stop_date:
        stop_jd = float(Time(stop_date).jd)
    elif stop_days is not None:
        stop_jd = now_jd - float(stop_days)
    else:
        # default: go to start of survey (2018-03-xx). Set a generous default, or let user pass stop_days.
        stop_jd = 2458200.0  # ~2018-05-ish; adjust if you want full history
    print(
        f"Starting gentle backwards ingestion from JD {end_jd:.5f} to stop JD {stop_jd:.5f} (window {window_days} d)"
    )

    # loop backwards
    while end_jd > stop_jd:
        start_jd = max(stop_jd, end_jd - window_days)
        sql = f"obsjd BETWEEN {start_jd} AND {end_jd}"
        success = False
        for attempt in range(retry_attempts):
            try:
                # ztfquery.get_metadata returns a pandas DataFrame
                df = get_metadata(kind=kind, sql_query=sql, colnames=colnames)
                success = True
                break
            except Exception as e:
                wait = 2.0 * (attempt + 1)
                print(
                    f"IRSA query failed (attempt {attempt + 1}/{retry_attempts}), retrying in {wait}s: {e}"
                )
                time.sleep(wait)
        if not success:
            print(
                f"Skipping window JD {start_jd:.5f}-{end_jd:.5f} after {retry_attempts} failed attempts."
            )
            end_jd = start_jd  # move the window back to avoid infinite loop
            time.sleep(step_sleep)
            continue

        nrows = 0
        newrows = 0
        if df is None or len(df) == 0:
            print(f"No results for JD window {start_jd:.5f}-{end_jd:.5f}")
        else:
            # iterate rows
            for _, r in df.iterrows():
                nrows += 1
                try:
                    meta = {
                        k: (r[k] if k in r.index else None)
                        for k in [
                            "meta_id",
                            "ipac_gid",
                            "ipac_pub_date",
                            "obsjd",
                            "obsdate",
                            "ra",
                            "dec",
                            "ra1",
                            "dec1",
                            "ra2",
                            "dec2",
                            "ra3",
                            "dec3",
                            "ra4",
                            "dec4",
                            "filtercode",
                            "exptime",
                            "field",
                            "ccdid",
                            "qid",
                            "filefracday",
                        ]
                    }
                    # if corners are present
                    corners = None
                    if not pd.isna(meta.get("ra1")):
                        corners = [
                            [float(meta["ra1"]), float(meta["dec1"])],
                            [float(meta["ra2"]), float(meta["dec2"])],
                            [float(meta["ra3"]), float(meta["dec3"])],
                            [float(meta["ra4"]), float(meta["dec4"])],
                        ]
                        meta["corners"] = corners
                    else:
                        meta["corners"] = None
                    # compute MJD for convenience
                    if meta.get("obsjd") is not None:
                        meta["mjd"] = float(meta["obsjd"]) - 2400000.5
                    else:
                        meta["mjd"] = None
                    # small hdr-like summary (kept small)
                    meta["hdr_small"] = {
                        "filtercode": meta.get("filtercode"),
                        "exptime": meta.get("exptime"),
                    }
                    # compute healpix cells
                    hps = healpix_for_image_sampling(
                        meta.get("corners"), nside=nside, sample_n=sample_n
                    )
                    # insert (INSERT OR IGNORE on meta_id)
                    # check if meta_id exists to detect new insertion
                    c = conn.cursor()
                    c.execute("SELECT 1 FROM images WHERE meta_id = ?", (meta.get("meta_id"),))
                    if c.fetchone():
                        # already present -> skip insertion for this image
                        continue
                    insert_image_and_healpix(conn, meta, hps)
                    newrows += 1
                except Exception as e:
                    # don't crash the run on a single bad row
                    print(
                        f"Warning: failed to ingest row meta_id={r.get('meta_id', 'NA')}: {e}"
                    )
                    continue
        print(f"Window JD {start_jd:.5f}-{end_jd:.5f}: rows found={nrows}, new inserted={newrows}")
        # polite wait
        time.sleep(step_sleep)
        # move the window backwards
        end_jd = start_jd

    conn.close()
    print("Index build complete.")


def build_irsa_index_by_pubdate(
    db_path,
    window_days=1,
    step_sleep=1.0,
    nside=128,
    sample_n=20,
    since_date=None,
    since_days=None,
    until_date=None,
    kind="sci",
    colnames=None,
    retry_attempts=3,
    timeout=None,
):
    """
    Ingest metadata using ipac_pub_date windows (nightly feed).
    """
    conn = init_db(db_path)
    ensure_irsa_credentials()
    configure_irsa_timeout(timeout)
    if colnames is None:
        colnames = ",".join(
            [
                "meta_id",
                "ipac_gid",
                "ipac_pub_date",
                "obsjd",
                "obsdate",
                "ra",
                "dec",
                "ra1",
                "dec1",
                "ra2",
                "dec2",
                "ra3",
                "dec3",
                "ra4",
                "dec4",
                "filtercode",
                "exptime",
                "field",
                "ccdid",
                "qid",
                "filefracday",
            ]
        )

    end_dt = _to_datetime_utc(until_date) or datetime.now(timezone.utc)
    if since_date:
        start_dt = _to_datetime_utc(since_date)
    elif since_days is not None:
        start_dt = end_dt - timedelta(days=float(since_days))
    else:
        start_dt = end_dt - timedelta(days=1)

    print(
        f"Starting nightly ingestion from {start_dt.isoformat()} to {end_dt.isoformat()} (window {window_days} d)"
    )

    while start_dt < end_dt:
        window_end = min(end_dt, start_dt + timedelta(days=float(window_days)))
        sql = (
            "ipac_pub_date BETWEEN "
            f"'{_format_ipac_date(start_dt)}' AND '{_format_ipac_date(window_end)}'"
        )
        success = False
        for attempt in range(retry_attempts):
            try:
                df = get_metadata(kind=kind, sql_query=sql, colnames=colnames)
                success = True
                break
            except Exception as e:
                wait = 2.0 * (attempt + 1)
                print(
                    f"IRSA query failed (attempt {attempt + 1}/{retry_attempts}), retrying in {wait}s: {e}"
                )
                time.sleep(wait)
        if not success:
            print(
                f"Skipping window {start_dt.isoformat()}-{window_end.isoformat()} after {retry_attempts} failed attempts."
            )
            start_dt = window_end
            time.sleep(step_sleep)
            continue

        nrows = 0
        newrows = 0
        if df is None or len(df) == 0:
            print(
                f"No results for pub_date window {start_dt.isoformat()}-{window_end.isoformat()}"
            )
        else:
            for _, r in df.iterrows():
                nrows += 1
                try:
                    meta = {
                        k: (r[k] if k in r.index else None)
                        for k in [
                            "meta_id",
                            "ipac_gid",
                            "ipac_pub_date",
                            "obsjd",
                            "obsdate",
                            "ra",
                            "dec",
                            "ra1",
                            "dec1",
                            "ra2",
                            "dec2",
                            "ra3",
                            "dec3",
                            "ra4",
                            "dec4",
                            "filtercode",
                            "exptime",
                            "field",
                            "ccdid",
                            "qid",
                            "filefracday",
                        ]
                    }
                    corners = None
                    if not pd.isna(meta.get("ra1")):
                        corners = [
                            [float(meta["ra1"]), float(meta["dec1"])],
                            [float(meta["ra2"]), float(meta["dec2"])],
                            [float(meta["ra3"]), float(meta["dec3"])],
                            [float(meta["ra4"]), float(meta["dec4"])],
                        ]
                        meta["corners"] = corners
                    else:
                        meta["corners"] = None
                    if meta.get("obsjd") is not None:
                        meta["mjd"] = float(meta["obsjd"]) - 2400000.5
                    else:
                        meta["mjd"] = None
                    meta["hdr_small"] = {
                        "filtercode": meta.get("filtercode"),
                        "exptime": meta.get("exptime"),
                    }
                    hps = healpix_for_image_sampling(
                        meta.get("corners"), nside=nside, sample_n=sample_n
                    )
                    c = conn.cursor()
                    c.execute(
                        "SELECT 1 FROM images WHERE meta_id = ?", (meta.get("meta_id"),)
                    )
                    if c.fetchone():
                        continue
                    insert_image_and_healpix(conn, meta, hps)
                    newrows += 1
                except Exception as e:
                    print(
                        f"Warning: failed to ingest row meta_id={r.get('meta_id', 'NA')}: {e}"
                    )
                    continue
        print(
            f"Window {start_dt.isoformat()}-{window_end.isoformat()}: rows found={nrows}, new inserted={newrows}"
        )
        time.sleep(step_sleep)
        start_dt = window_end

    conn.close()
    print("Nightly ingestion complete.")


def build_irsa_index_by_pubdate_backfill(
    db_path,
    window_days=1,
    step_sleep=1.0,
    nside=128,
    sample_n=20,
    start_date=None,
    stop_date=None,
    stop_days=None,
    kind="sci",
    colnames=None,
    retry_attempts=3,
    timeout=None,
):
    """
    Backfill metadata using ipac_pub_date windows from start_date backwards.
    """
    conn = init_db(db_path)
    ensure_irsa_credentials()
    configure_irsa_timeout(timeout)
    if colnames is None:
        colnames = ",".join(
            [
                "meta_id",
                "ipac_gid",
                "ipac_pub_date",
                "obsjd",
                "obsdate",
                "ra",
                "dec",
                "ra1",
                "dec1",
                "ra2",
                "dec2",
                "ra3",
                "dec3",
                "ra4",
                "dec4",
                "filtercode",
                "exptime",
                "field",
                "ccdid",
                "qid",
                "filefracday",
            ]
        )

    end_dt = _to_datetime_utc(start_date) or datetime.now(timezone.utc)
    if stop_date:
        stop_dt = _to_datetime_utc(stop_date)
    elif stop_days is not None:
        stop_dt = end_dt - timedelta(days=float(stop_days))
    else:
        stop_dt = datetime(2018, 1, 1, tzinfo=timezone.utc)

    print(
        f"Starting nightly backfill from {end_dt.isoformat()} to {stop_dt.isoformat()} (window {window_days} d)"
    )

    while end_dt > stop_dt:
        start_dt = max(stop_dt, end_dt - timedelta(days=float(window_days)))
        sql = (
            "ipac_pub_date BETWEEN "
            f"'{_format_ipac_date(start_dt)}' AND '{_format_ipac_date(end_dt)}'"
        )
        success = False
        for attempt in range(retry_attempts):
            try:
                df = get_metadata(kind=kind, sql_query=sql, colnames=colnames)
                success = True
                break
            except Exception as e:
                wait = 2.0 * (attempt + 1)
                print(
                    f"IRSA query failed (attempt {attempt + 1}/{retry_attempts}), retrying in {wait}s: {e}"
                )
                time.sleep(wait)
        if not success:
            print(
                f"Skipping window {start_dt.isoformat()}-{end_dt.isoformat()} after {retry_attempts} failed attempts."
            )
            end_dt = start_dt
            time.sleep(step_sleep)
            continue

        nrows = 0
        newrows = 0
        if df is None or len(df) == 0:
            print(
                f"No results for pub_date window {start_dt.isoformat()}-{end_dt.isoformat()}"
            )
        else:
            for _, r in df.iterrows():
                nrows += 1
                try:
                    meta = {
                        k: (r[k] if k in r.index else None)
                        for k in [
                            "meta_id",
                            "ipac_gid",
                            "ipac_pub_date",
                            "obsjd",
                            "obsdate",
                            "ra",
                            "dec",
                            "ra1",
                            "dec1",
                            "ra2",
                            "dec2",
                            "ra3",
                            "dec3",
                            "ra4",
                            "dec4",
                            "filtercode",
                            "exptime",
                            "field",
                            "ccdid",
                            "qid",
                            "filefracday",
                        ]
                    }
                    corners = None
                    if not pd.isna(meta.get("ra1")):
                        corners = [
                            [float(meta["ra1"]), float(meta["dec1"])],
                            [float(meta["ra2"]), float(meta["dec2"])],
                            [float(meta["ra3"]), float(meta["dec3"])],
                            [float(meta["ra4"]), float(meta["dec4"])],
                        ]
                        meta["corners"] = corners
                    else:
                        meta["corners"] = None
                    if meta.get("obsjd") is not None:
                        meta["mjd"] = float(meta["obsjd"]) - 2400000.5
                    else:
                        meta["mjd"] = None
                    meta["hdr_small"] = {
                        "filtercode": meta.get("filtercode"),
                        "exptime": meta.get("exptime"),
                    }
                    hps = healpix_for_image_sampling(
                        meta.get("corners"), nside=nside, sample_n=sample_n
                    )
                    c = conn.cursor()
                    c.execute(
                        "SELECT 1 FROM images WHERE meta_id = ?", (meta.get("meta_id"),)
                    )
                    if c.fetchone():
                        continue
                    insert_image_and_healpix(conn, meta, hps)
                    newrows += 1
                except Exception as e:
                    print(
                        f"Warning: failed to ingest row meta_id={r.get('meta_id', 'NA')}: {e}"
                    )
                    continue
        print(
            f"Window {start_dt.isoformat()}-{end_dt.isoformat()}: rows found={nrows}, new inserted={newrows}"
        )
        time.sleep(step_sleep)
        end_dt = start_dt

    conn.close()
    print("Nightly backfill complete.")


# -------------------------
# Querying a moving track
# -------------------------

def query_track(db_path, track_csv, nside=128, time_tol=600, sample_n=20):
    """
    track_csv should contain columns 'time','ra','dec' where time is MJD or ISO.
    time_tol: seconds tolerance around track time to match an exposure.
    Returns a pandas DataFrame of matches.
    """
    df = pd.read_csv(track_csv)
    ensure_irsa_credentials()
    # normalize times to MJD
    def parse_time(x):
        try:
            return float(x)
        except Exception:
            try:
                return float(Time(x).mjd)
            except Exception:
                return None

    df["mjd"] = df["time"].apply(parse_time)
    df = df.dropna(subset=["mjd"])
    conn = sqlite3.connect(db_path)
    results = []
    for _, row in df.iterrows():
        ra = float(row["ra"])
        dec = float(row["dec"])
        mjd = float(row["mjd"])
        theta = np.deg2rad(90.0 - dec)
        phi = np.deg2rad(ra % 360.0)
        pix = int(hp.ang2pix(nside, theta, phi, nest=False))
        tol_days = time_tol / 86400.0
        c = conn.cursor()
        q = """SELECT DISTINCT i.rowid, i.meta_id, i.ipac_gid, i.obsjd, i.mjd, i.corners_json, i.s3_key
               FROM images i JOIN image_healpix h ON i.rowid=h.image_id
               WHERE h.healpix = ? AND i.mjd BETWEEN ? AND ?"""
        params = (pix, mjd - tol_days, mjd + tol_days)
        try:
            c.execute(q, params)
        except Exception:
            # fallback if s3_key not present in schema
            q = """SELECT DISTINCT i.rowid, i.meta_id, i.ipac_gid, i.obsjd, i.mjd, i.corners_json
                   FROM images i JOIN image_healpix h ON i.rowid=h.image_id
                   WHERE h.healpix = ? AND i.mjd BETWEEN ? AND ?"""
            c.execute(q, params)
        rows = c.fetchall()
        p = Point(ra, dec)
        for iid, meta_id, ipac_gid, obsjd, im_mjd, corners_json, *rest in rows:
            corners = json.loads(corners_json) if corners_json else None
            if not corners:
                continue
            ras = [c[0] for c in corners]
            if (max(ras) - min(ras)) > 180:
                adj = []
                for (r, d) in corners:
                    rr = r + 360 if r < 180 else r
                    adj.append((rr, d))
                poly = Polygon(adj)
                point = Point(ra + (360 if ra < 180 else 0), dec)
            else:
                poly = Polygon([(c[0], c[1]) for c in corners])
                point = p
            if poly.contains(point):
                results.append(
                    {
                        "track_mjd": mjd,
                        "ra": ra,
                        "dec": dec,
                        "meta_id": meta_id,
                        "ipac_gid": ipac_gid,
                        "image_mjd": im_mjd,
                    }
                )
    conn.close()
    return pd.DataFrame(results)


# -------------------------
# CLI
# -------------------------

def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd")

    b = sub.add_parser("build")
    b.add_argument("--db", required=True, help="SQLite file path to store metadata")
    b.add_argument("--window-days", type=float, default=7.0, help="Window size (days) per IRSA query")
    b.add_argument(
        "--step-sleep", type=float, default=1.0, help="Seconds to sleep between IRSA queries (politeness)"
    )
    b.add_argument("--nside", type=int, default=128)
    b.add_argument("--sample-n", type=int, default=20)
    b.add_argument("--start-date", default=None, help="ISO start date (end of backwards window)")
    b.add_argument("--stop-date", default=None, help="ISO stop date (e.g., 2019-01-01)")
    b.add_argument("--stop-days", type=float, default=None, help="Alternatively stop this many days back from now")
    b.add_argument("--kind", default="sci", help="ztf kind (sci/raw/ref/cal)")
    b.add_argument("--colnames", default=None, help="Comma-separated list of columns to fetch")
    b.add_argument("--timeout", type=float, default=None, help="Request timeout in seconds")

    n = sub.add_parser("nightly")
    n.add_argument("--db", required=True, help="SQLite file path to store metadata")
    n.add_argument("--window-days", type=float, default=1.0, help="Window size (days) per IRSA query")
    n.add_argument(
        "--step-sleep", type=float, default=1.0, help="Seconds to sleep between IRSA queries (politeness)"
    )
    n.add_argument("--nside", type=int, default=128)
    n.add_argument("--sample-n", type=int, default=20)
    n.add_argument("--since-date", default=None, help="ISO date to start from")
    n.add_argument("--since-days", type=float, default=None, help="Alternatively go back this many days")
    n.add_argument("--until-date", default=None, help="ISO date to stop at (defaults to now)")
    n.add_argument("--kind", default="sci", help="ztf kind (sci/raw/ref/cal)")
    n.add_argument("--colnames", default=None, help="Comma-separated list of columns to fetch")
    n.add_argument("--timeout", type=float, default=None, help="Request timeout in seconds")

    nb = sub.add_parser("nightly-backfill")
    nb.add_argument("--db", required=True, help="SQLite file path to store metadata")
    nb.add_argument("--window-days", type=float, default=1.0, help="Window size (days) per IRSA query")
    nb.add_argument(
        "--step-sleep", type=float, default=1.0, help="Seconds to sleep between IRSA queries (politeness)"
    )
    nb.add_argument("--nside", type=int, default=128)
    nb.add_argument("--sample-n", type=int, default=20)
    nb.add_argument("--start-date", default=None, help="ISO start date (defaults to now)")
    nb.add_argument("--stop-date", default=None, help="ISO stop date")
    nb.add_argument("--stop-days", type=float, default=None, help="Alternatively stop this many days back")
    nb.add_argument("--kind", default="sci", help="ztf kind (sci/raw/ref/cal)")
    nb.add_argument("--colnames", default=None, help="Comma-separated list of columns to fetch")
    nb.add_argument("--timeout", type=float, default=None, help="Request timeout in seconds")

    q = sub.add_parser("query")
    q.add_argument("--db", required=True)
    q.add_argument("--track", required=True)
    q.add_argument("--nside", type=int, default=128)
    q.add_argument("--time-tol", type=int, default=600, help="Time tolerance in seconds")

    args = parser.parse_args()
    if args.cmd == "build":
        build_irsa_index(
            args.db,
            window_days=args.window_days,
            step_sleep=args.step_sleep,
            nside=args.nside,
            sample_n=args.sample_n,
            start_date=args.start_date,
            stop_date=args.stop_date,
            stop_days=args.stop_days,
            kind=args.kind,
            colnames=args.colnames,
            timeout=args.timeout,
        )
    elif args.cmd == "nightly":
        build_irsa_index_by_pubdate(
            args.db,
            window_days=args.window_days,
            step_sleep=args.step_sleep,
            nside=args.nside,
            sample_n=args.sample_n,
            since_date=args.since_date,
            since_days=args.since_days,
            until_date=args.until_date,
            kind=args.kind,
            colnames=args.colnames,
            timeout=args.timeout,
        )
    elif args.cmd == "nightly-backfill":
        build_irsa_index_by_pubdate_backfill(
            args.db,
            window_days=args.window_days,
            step_sleep=args.step_sleep,
            nside=args.nside,
            sample_n=args.sample_n,
            start_date=args.start_date,
            stop_date=args.stop_date,
            stop_days=args.stop_days,
            kind=args.kind,
            colnames=args.colnames,
            timeout=args.timeout,
        )
    elif args.cmd == "query":
        df = query_track(args.db, args.track, nside=args.nside, time_tol=args.time_tol)
        print(df.to_string(index=False))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
