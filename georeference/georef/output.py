"""Write placed parcels to a shapefile (one row per description) in the section's State Plane zone."""
from __future__ import annotations

from pathlib import Path

import geopandas as gpd
from shapely.geometry import MultiPolygon, Polygon

SQM_PER_ACRE = 4046.8564224


def _clip(v, limit: int = 254):
    """DBF text fields hold 254 bytes, not characters (a degree sign takes two in UTF-8)."""
    if not isinstance(v, str) or len(v.encode("utf-8")) <= limit:
        return v
    return v.encode("utf-8")[:limit].decode("utf-8", errors="ignore")


def write_parcels(rows: list[dict], crs, path: Path) -> gpd.GeoDataFrame:
    """Each row: `geometry` (a shapely Polygon or MultiPolygon in metres) or `ring` (list of (x, y)
    metres), plus attribute fields. Field names stay within the 10-char DBF limit. A description
    in several pieces (two aliquot parts that do not touch, a tract cut in two by an exception)
    is one MultiPolygon row."""
    recs = []
    for r in rows:
        geom = r["geometry"] if "geometry" in r else Polygon(r["ring"])
        attrs = {k: _clip(v) for k, v in r.items() if k not in ("ring", "geometry")}
        attrs["calc_ac"] = round(geom.area / SQM_PER_ACRE, 4)
        attrs["geometry"] = MultiPolygon([geom]) if isinstance(geom, Polygon) else geom
        recs.append(attrs)
    gdf = gpd.GeoDataFrame(recs, geometry="geometry", crs=crs)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    gdf.to_file(path, engine="pyogrio")
    back = gpd.read_file(path)  # a write that returns without error can still leave an empty file
    if len(back) != len(gdf) or back.crs is None:
        raise OSError(f"wrote {len(back)} of {len(gdf)} features to {path}; close any program holding the layer open")
    return gdf
