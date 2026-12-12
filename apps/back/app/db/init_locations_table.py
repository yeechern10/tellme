"""`uv run init-locations`: bring the locations table in line with ISO 3166-1 / 3166-2 (from pycountry).

Idempotent: only new or changed rows are written. Countries are written before their subdivisions. Nested
subdivisions (e.g. a GB county under England) are flattened: every subdivision's parent is its country.
Rows no longer in the list are kept (events or subscriptions may still name them).
"""

from logging import Logger
from typing import Optional

import psycopg
from psycopg.rows import dict_row

from ..packages import get_logger
from .connect_db import connect_to_postgres
from .schema import TABLE_NAMES

FIELDS = ("code", "name", "kind", "country_code", "parent_code", "subdivision_type")

_UPSERT = f"""
    INSERT INTO {TABLE_NAMES['locations']} ({", ".join(FIELDS)}) VALUES (%s, %s, %s, %s, %s, %s)
    ON CONFLICT (code) DO UPDATE SET
        name = EXCLUDED.name, kind = EXCLUDED.kind, country_code = EXCLUDED.country_code,
        parent_code = EXCLUDED.parent_code, subdivision_type = EXCLUDED.subdivision_type
"""


def iso_locations() -> list[dict]:
    """Every ISO 3166-1 country and ISO 3166-2 subdivision, countries first."""
    import pycountry

    countries = [{"code": c.alpha_2, "name": getattr(c, "common_name", None) or c.name, "kind": "country",
                  "country_code": c.alpha_2, "parent_code": None, "subdivision_type": None}
                 for c in pycountry.countries]
    known = {c["code"] for c in countries}
    subdivisions = [{"code": s.code, "name": s.name, "kind": "subdivision", "country_code": s.country_code,
                     "parent_code": s.country_code, "subdivision_type": s.type}
                    for s in pycountry.subdivisions if s.country_code in known]
    return countries + subdivisions


def sync_locations(conn: psycopg.Connection, locations: list[dict], logger: Optional[Logger] = None) -> dict[str, int]:
    """Upsert `locations` (dicts with FIELDS; countries before subdivisions). Returns what was done."""
    cursor = conn.cursor(row_factory=dict_row)
    cursor.execute(f"SELECT {', '.join(FIELDS)} FROM {TABLE_NAMES['locations']}")
    stored = {row["code"]: row for row in cursor.fetchall()}
    rows = sorted(locations, key=lambda loc: loc["kind"] != "country")
    to_write = [loc for loc in rows if stored.get(loc["code"]) != {f: loc[f] for f in FIELDS}]
    if to_write:
        cursor.executemany(_UPSERT, [tuple(loc[f] for f in FIELDS) for loc in to_write])
    counts = {"inserted": sum(loc["code"] not in stored for loc in to_write),
              "updated": sum(loc["code"] in stored for loc in to_write),
              "unchanged": len(rows) - len(to_write)}
    if logger:
        logger.info("Locations synced: " + ", ".join(f"{v} {k}" for k, v in counts.items()))
    return counts


def main():
    logger = get_logger("init_locations_table")
    with connect_to_postgres() as conn:  # one transaction: all of the sync or none of it
        sync_locations(conn, iso_locations(), logger)


if __name__ == "__main__":
    main()
