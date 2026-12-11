"""NAD83 State Plane zone lookup.

A point is matched to a zone with the Esri "USA State Plane Zones NAD83" layer, which gives a FIPS
zone code. spcs_zones.json (built by build_zone_table.py) maps that code to the metre-based EPSG
CRS. Working in metres avoids the US survey foot versus international foot choice some states make.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import pyproj

from ._http import get_json

ZONE_LAYER = "https://services.arcgis.com/P3ePLMYs2RVChkJx/arcgis/rest/services/USA_State_Plane_Zones_NAD83/FeatureServer/0"
TABLE = Path(__file__).resolve().parent / "spcs_zones.json"


class ZoneNotFound(LookupError):
    pass


@dataclass(frozen=True)
class SpcsZone:
    fips: str
    code: str  # layer abbreviation, e.g. "ID_W"
    name: str  # "Idaho West"
    epsg: int  # metre-based NAD83 zone

    @property
    def crs(self) -> pyproj.CRS:
        return pyproj.CRS.from_epsg(self.epsg)


@lru_cache(maxsize=1)
def _table() -> dict:
    return json.loads(TABLE.read_text(encoding="utf-8"))


def zone_from_fips(fips: str) -> SpcsZone:
    try:
        z = _table()[fips]
    except KeyError:
        raise ZoneNotFound(f"no EPSG mapping for State Plane FIPS zone {fips!r}") from None
    return SpcsZone(fips, z["zone"], z["name"], z["epsg"])


def zone_for_point(lon: float, lat: float, search_deg: float = 0.03) -> SpcsZone:
    """Zone containing a NAD83 longitude/latitude (degrees). A point that falls in no zone polygon (a
    shoreline the layer generalizes away, e.g. a section on the Strait of Juan de Fuca) is retried with
    a box of +/- search_deg around it."""
    def query(geometry, kind):
        data = get_json(ZONE_LAYER + "/query", {
            "geometry": geometry, "geometryType": kind, "inSR": 4326,
            "spatialRel": "esriSpatialRelIntersects", "outFields": "FIPSZONE", "returnGeometry": "false",
        })
        return sorted(f["attributes"]["FIPSZONE"] for f in data.get("features", []))

    fips = query(f"{lon},{lat}", "esriGeometryPoint")
    if not fips and search_deg:
        d = search_deg
        fips = query(f"{lon - d},{lat - d},{lon + d},{lat + d}", "esriGeometryEnvelope")
    if not fips:
        raise ZoneNotFound(f"no State Plane zone at {lon:.5f}, {lat:.5f}")
    return zone_from_fips(fips[0])  # overlapping zones only occur on shared boundaries
