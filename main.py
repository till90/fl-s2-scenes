#!/usr-bin/env python3
# -*- coding: utf-8 -*-
"""
API:
- POST /api/search -> Sucht nach Sentinel-2-Szenen
- POST /api/preview -> Erstellt eine Vorschau für eine ausgewählte Szene
- POST /api/png -> Gibt eine PNG-Datei für eine ausgewählte Szene zurück
- POST /api/geotiff -> Gibt eine GeoTIFF-Datei für eine ausgewählte Szene zurück
- GET /r/<job_id>/overlay.png -> Ruft das Overlay-Bild für einen bestimmten Job ab
- GET /r/<job_id>/aoi.png -> Ruft das AOI-Bild für einen bestimmten Job ab
- GET /r/<job_id>/aoi.tif -> Ruft die AOI-GeoTIFF-Datei für einen bestimmten Job ab
- GET /healthz -> Überprüft den Zustand des Dienstes
"""

import json
import os
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import requests
from flask import Flask, Response, jsonify, render_template_string, request, send_file
from PIL import Image

import rasterio
from rasterio.enums import Resampling
from rasterio.features import geometry_window, rasterize
from rasterio.transform import Affine, array_bounds
from shapely.geometry import shape, mapping
from shapely.ops import transform as shp_transform
from pyproj import Transformer, Geod


# ------------------------------------------------------------
# Config (Cloud Run friendly)
# ------------------------------------------------------------

APP_TITLE = os.getenv("APP_TITLE", "fl-s2-scenes (STAC) – letzte N S2 Szenen")

# STAC (default: Element84 Earth Search v1)
STAC_API_URL = os.getenv("STAC_API_URL", "https://earth-search.aws.element84.com/v1").rstrip("/")
STAC_COLLECTION = os.getenv("STAC_COLLECTION", "sentinel-2-l2a")

HTTP_TIMEOUT = float(os.getenv("HTTP_TIMEOUT", "60"))
STAC_RETRIES = int(os.getenv("STAC_RETRIES", "3"))
STAC_BACKOFF_BASE = float(os.getenv("STAC_BACKOFF_BASE", "0.8"))

# Safety limits: Sentinel-2 10m kann bei großen AOIs trotzdem teuer werden.
MAX_AOI_AREA_KM2 = float(os.getenv("MAX_AOI_AREA_KM2", "25.0"))
MAX_RENDER_DIM_PX = int(os.getenv("MAX_RENDER_DIM_PX", "2048"))  # max width/height for preview + downloads

# Temp cache in Cloud Run (ephemeral)
TMP_DIR = Path(os.getenv("TMP_DIR", "/tmp")) / "s2_cache"
TMP_DIR.mkdir(parents=True, exist_ok=True)

CACHE_TTL_SECONDS = int(os.getenv("CACHE_TTL_SECONDS", "3600"))
MAX_CACHE_ITEMS = int(os.getenv("MAX_CACHE_ITEMS", "60"))

# ------------------------------------------------------------
# Flask
# ------------------------------------------------------------

app = Flask(__name__)
app.config["JSON_SORT_KEYS"] = False


# ------------------------------------------------------------
# Helpers
# ------------------------------------------------------------

@dataclass
class RenderResult:
    job_id: str
    item_id: str
    composite: str
    epsg: int
    bounds_wgs84: Tuple[Tuple[float, float], Tuple[float, float]]  # ((south, west), (north, east))
    aoi_area_km2: float
    png_path: Path
    tif_path: Path


def _json_error(message: str, status: int = 400, **extra) -> Tuple[Response, int]:
    payload = {"error": message}
    payload.update(extra)
    return jsonify(payload), status


def _cleanup_cache() -> None:
    try:
        items = [(p.stat().st_mtime, p) for p in TMP_DIR.glob("*") if p.is_file()]
        items.sort(reverse=True)
        now = time.time()

        # TTL cleanup
        for mtime, p in items:
            if now - mtime > CACHE_TTL_SECONDS:
                try:
                    p.unlink(missing_ok=True)
                except Exception:
                    pass

        # size cap cleanup
        items = [(p.stat().st_mtime, p) for p in TMP_DIR.glob("*") if p.is_file()]
        items.sort(reverse=True)
        if len(items) > MAX_CACHE_ITEMS:
            for _, p in items[MAX_CACHE_ITEMS:]:
                try:
                    p.unlink(missing_ok=True)
                except Exception:
                    pass
    except Exception:
        pass


def _parse_geojson(payload: Any) -> Dict[str, Any]:
    if payload is None:
        raise ValueError("Kein GeoJSON übergeben.")
    if isinstance(payload, str):
        payload = payload.strip()
        if not payload:
            raise ValueError("Leerer GeoJSON-String.")
        return json.loads(payload)
    if isinstance(payload, dict):
        return payload
    raise ValueError("GeoJSON muss ein JSON-Objekt oder String sein.")


def _extract_single_geometry(gj: Dict[str, Any]):
    t = gj.get("type")
    if t == "Feature":
        geom = gj.get("geometry")
        if not geom:
            raise ValueError("Feature ohne geometry.")
        return shape(geom)
    if t == "FeatureCollection":
        feats = gj.get("features") or []
        if len(feats) != 1:
            raise ValueError("FeatureCollection muss genau 1 Feature enthalten.")
        geom = feats[0].get("geometry")
        if not geom:
            raise ValueError("Feature ohne geometry.")
        return shape(geom)
    if t in ("Polygon", "MultiPolygon"):
        return shape(gj)
    raise ValueError(f"Nicht unterstützter GeoJSON-Typ: {t}.")


def _transformer(src_epsg: int, dst_epsg: int) -> Transformer:
    return Transformer.from_crs(f"EPSG:{src_epsg}", f"EPSG:{dst_epsg}", always_xy=True)


def _geom_to_epsg(geom, src_epsg: int, dst_epsg: int):
    tr = _transformer(src_epsg, dst_epsg)
    return shp_transform(lambda x, y: tr.transform(x, y), geom)


def _bounds_epsg_to_wgs84(minx: float, miny: float, maxx: float, maxy: float, src_epsg: int):
    tr = _transformer(src_epsg, 4326)
    west, south = tr.transform(minx, miny)
    east, north = tr.transform(maxx, maxy)
    return (south, west), (north, east)


def _geodesic_area_km2(geom_wgs84) -> float:
    # robust area, unabhängig von UTM-Zonen
    geod = Geod(ellps="WGS84")
    try:
        area_m2, _ = geod.geometry_area_perimeter(geom_wgs84)
        return abs(area_m2) / 1_000_000.0
    except Exception:
        # fallback: grob in 3857 (nicht equal-area, aber besser als nix)
        g3857 = _geom_to_epsg(geom_wgs84, 4326, 3857)
        return abs(float(g3857.area)) / 1_000_000.0


def _http_request_json(method: str, url: str, **kwargs) -> Dict[str, Any]:
    last_exc = None
    for i in range(max(1, STAC_RETRIES)):
        try:
            r = requests.request(method, url, timeout=HTTP_TIMEOUT, **kwargs)
            ct = (r.headers.get("Content-Type") or "").lower()

            if r.status_code in (429, 503):
                # Backoff + respect Retry-After if present
                ra = r.headers.get("Retry-After")
                if ra:
                    try:
                        time.sleep(min(10.0, float(ra)))
                    except Exception:
                        pass
                else:
                    time.sleep(min(6.0, STAC_BACKOFF_BASE * (2 ** i)))
                last_exc = RuntimeError(f"Upstream {r.status_code}: {r.text[:400]}")
                continue

            if not r.ok:
                if "json" in ct:
                    try:
                        j = r.json()
                    except Exception:
                        j = {"raw": r.text[:800]}
                    raise RuntimeError(f"Upstream HTTP {r.status_code}: {j}")
                raise RuntimeError(f"Upstream HTTP {r.status_code}: {r.text[:800]}")

            if "json" not in ct and "geo+json" not in ct:
                raise RuntimeError(f"Upstream lieferte kein JSON (Content-Type={ct}): {r.text[:800]}")

            return r.json()

        except Exception as e:
            last_exc = e
            time.sleep(min(3.0, STAC_BACKOFF_BASE * (2 ** i)))

    raise RuntimeError(f"STAC Request fehlgeschlagen: {last_exc}")


def _stac_search(intersects_geom: Dict[str, Any], limit_n: int, cloud_max: Optional[float]) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    ask = max(5, min(100, int(limit_n) * 5))

    base: Dict[str, Any] = {
        "collections": [STAC_COLLECTION],
        "intersects": intersects_geom,
        "limit": ask,
    }
    if cloud_max is not None:
        base["query"] = {"eo:cloud_cover": {"lt": float(cloud_max)}}

    url = f"{STAC_API_URL}/search"

    # Try sort variants in order:
    # 1) STAC POST spec form: array of objects, field in properties
    # 2) same but without "properties." prefix (some backends map this way)
    # 3) no sortby (fallback) – we sort client-side afterwards
    sort_candidates = [
        [{"field": "properties.datetime", "direction": "desc"}],
        [{"field": "datetime", "direction": "desc"}],
        None,
    ]

    js = None
    used_body = None
    last_err = None

    for cand in sort_candidates:
        body_try = dict(base)
        if cand is not None:
            body_try["sortby"] = cand  # IMPORTANT: array-of-objects (POST) :contentReference[oaicite:2]{index=2}

        try:
            js = _http_request_json("POST", url, json=body_try, headers={"Accept": "application/geo+json"})
            used_body = body_try
            break
        except RuntimeError as e:
            msg = str(e)
            last_err = e

            # only fallback if it's very likely a sortby/sort-field incompatibility
            sort_related = (
                "sortby" in msg.lower()
                or "slice is not a function" in msg.lower()
                or "no mapping found for" in msg.lower()
                or ("query_shard_exception" in msg.lower() and "sort" in msg.lower())
            )
            if not sort_related:
                raise

            # else: try next candidate
            continue

    if js is None or used_body is None:
        raise RuntimeError(f"STAC Request fehlgeschlagen: {last_err}")

    feats = js.get("features") or []

    # Always do local sorting as final authority (works even if upstream doesn't sort)
    def _dt(f):
        return ((f.get("properties") or {}).get("datetime") or "")

    feats.sort(key=_dt, reverse=True)

    out = []
    for f in feats:
        props = f.get("properties") or {}
        cc = props.get("eo:cloud_cover", None)

        if cloud_max is not None and cc is not None:
            try:
                if float(cc) >= float(cloud_max):
                    continue
            except Exception:
                pass

        out.append(f)
        if len(out) >= limit_n:
            break

    return used_body, out




def _stac_get_item(item_id: str) -> Dict[str, Any]:
    url = f"{STAC_API_URL}/collections/{STAC_COLLECTION}/items/{item_id}"
    return _http_request_json("GET", url, headers={"Accept": "application/geo+json"})


def _asset_href_by_common_name(item: Dict[str, Any], common: str) -> str:
    common = common.lower().strip()
    aliases = {common}
    if common == "nir":
        aliases |= {"nir08", "nir8"}

    assets = item.get("assets") or {}
    best = None

    for _, a in assets.items():
        href = a.get("href") or ""
        if not href:
            continue

        bands = a.get("eo:bands") or []
        cn = None
        if bands:
            b0 = bands[0] or {}
            cn = (b0.get("common_name") or b0.get("name") or "").lower().strip()

        if cn not in aliases:
            continue

        # Prefer Cloud-Optimized GeoTIFF (.tif) over jp2
        href_l = href.lower()
        is_tif = href_l.endswith(".tif") or "image/tiff" in (a.get("type") or "").lower()
        is_jp2 = href_l.endswith(".jp2") or "jp2" in href_l

        # pick best: tif > others
        score = 0
        score += 10 if is_tif else 0
        score -= 5 if is_jp2 else 0

        if best is None or score > best[0]:
            best = (score, href)

    if not best:
        raise ValueError(f"Benötigtes Band nicht gefunden: {common}")
    return best[1]


def _scaled_dims_from_window(win_w: int, win_h: int, max_dim: int) -> Tuple[int, int]:
    if win_w <= 0 or win_h <= 0:
        raise ValueError("Ungültiges Fenster (win_w/win_h <= 0).")

    scale = min(1.0, max_dim / float(win_w), max_dim / float(win_h))
    out_w = max(1, int(round(win_w * scale)))
    out_h = max(1, int(round(win_h * scale)))
    return out_w, out_h


def _stretch_uint8(arr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    # arr: uint16/float, mask: bool True = valid
    v = arr[mask]
    if v.size < 10:
        # fallback
        mn, mx = float(np.min(arr)), float(np.max(arr))
    else:
        # sample for performance
        if v.size > 200_000:
            idx = np.random.choice(v.size, size=200_000, replace=False)
            v = v[idx]
        p2, p98 = np.percentile(v.astype(np.float32), [2, 98])
        mn, mx = float(p2), float(p98)
        if mx - mn < 1e-6:
            mn, mx = float(np.min(v)), float(np.max(v))

    if mx - mn < 1e-6:
        return np.zeros(arr.shape, dtype=np.uint8)

    x = (arr.astype(np.float32) - mn) / (mx - mn)
    x = np.clip(x, 0.0, 1.0) * 255.0
    return x.astype(np.uint8)


def _render_composite_from_item(geom_wgs84, item: Dict[str, Any], composite: str) -> RenderResult:
    _cleanup_cache()

    aoi_area_km2 = _geodesic_area_km2(geom_wgs84)
    if MAX_AOI_AREA_KM2 > 0 and aoi_area_km2 > MAX_AOI_AREA_KM2:
        raise ValueError(f"AOI ist zu groß: {aoi_area_km2:.3f} km² (Limit: {MAX_AOI_AREA_KM2:.3f} km²).")

    props = item.get("properties") or {}
    epsg = int(props.get("proj:epsg") or 0)
    if epsg <= 0:
        raise ValueError("STAC Item hat kein gültiges proj:epsg.")

    # band plan
    comp = (composite or "").lower().strip()
    if comp in ("true", "truecolor", "rgb"):
        bands = ("red", "green", "blue")
        comp_label = "truecolor"
    elif comp in ("false", "falsecolor", "fc"):
        bands = ("nir", "red", "green")
        comp_label = "falsecolor"
    else:
        raise ValueError("Ungültiges composite. Erlaubt: truecolor, falsecolor.")

    hrefs = [ _asset_href_by_common_name(item, b) for b in bands ]

    job_id = uuid.uuid4().hex[:12]
    out_png = TMP_DIR / f"{job_id}.{comp_label}.png"
    out_tif = TMP_DIR / f"{job_id}.{comp_label}.tif"

    # transform AOI to item epsg
    geom_proj = _geom_to_epsg(geom_wgs84, 4326, epsg)
    geom_map = mapping(geom_proj)

    # Read (remote COG) – keep memory low by window + out_shape
    rio_env = rasterio.Env(
        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
        CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
    )

    with rio_env:
        # open first band to compute window/transform
        with rasterio.open(hrefs[0]) as src0:
            if src0.crs is None:
                raise ValueError("Band-Asset hat kein CRS.")
            # geometry_window can throw if outside
            try:
                win = geometry_window(src0, [geom_map], pad_x=0, pad_y=0, north_up=True)
            except Exception:
                raise ValueError("AOI liegt außerhalb dieser Szene (kein Fenster ableitbar).")

            # clamp window to dataset
            win = win.round_offsets().round_lengths()
            if win.width <= 0 or win.height <= 0:
                raise ValueError("AOI-Fenster ist leer.")

            out_w, out_h = _scaled_dims_from_window(int(win.width), int(win.height), MAX_RENDER_DIM_PX)

            win_transform = src0.window_transform(win)
            sx = float(win.width) / float(out_w)
            sy = float(win.height) / float(out_h)
            out_transform = win_transform * Affine.scale(sx, sy)

            # rasterize AOI to mask
            mask = rasterize(
                [geom_map],
                out_shape=(out_h, out_w),
                transform=out_transform,
                fill=0,
                default_value=1,
                dtype="uint8",
            ).astype(bool)

            # read bands
            chan = []
            for href in hrefs:
                with rasterio.open(href) as src:
                    arr = src.read(
                        1,
                        window=win,
                        out_shape=(out_h, out_w),
                        resampling=Resampling.bilinear,
                        boundless=True,
                        fill_value=0,
                    )
                    chan.append(arr)

            c0, c1, c2 = chan
            # stretch to uint8 using only AOI pixels
            u0 = _stretch_uint8(c0, mask)
            u1 = _stretch_uint8(c1, mask)
            u2 = _stretch_uint8(c2, mask)

            # outside AOI -> transparent/black
            u0[~mask] = 0
            u1[~mask] = 0
            u2[~mask] = 0
            alpha = (mask.astype(np.uint8) * 255)

            rgba = np.dstack([u0, u1, u2, alpha]).astype(np.uint8)
            Image.fromarray(rgba, mode="RGBA").save(out_png)

            # write geotiff RGBA 8-bit
            profile = src0.profile.copy()
            profile.update(
                driver="GTiff",
                height=out_h,
                width=out_w,
                transform=out_transform,
                crs=src0.crs,
                count=4,
                dtype=rasterio.uint8,
                nodata=0,
                compress="deflate",
                tiled=True,
                interleave="pixel",
            )
            with rasterio.open(out_tif, "w", **profile) as dst:
                dst.write(u0, 1)
                dst.write(u1, 2)
                dst.write(u2, 3)
                dst.write(alpha, 4)

            # bounds for leaflet overlay in WGS84
            miny, maxy = 0, 0
            left, bottom, right, top = array_bounds(out_h, out_w, out_transform)
            (sw, ne) = _bounds_epsg_to_wgs84(left, bottom, right, top, epsg)

    return RenderResult(
        job_id=job_id,
        item_id=item.get("id") or "",
        composite=comp_label,
        epsg=epsg,
        bounds_wgs84=(sw, ne),
        aoi_area_km2=aoi_area_km2,
        png_path=out_png,
        tif_path=out_tif,
    )


# ------------------------------------------------------------
# UI
# ------------------------------------------------------------

INDEX_HTML = r"""
<!doctype html>
<html lang="de">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{{ title }}</title>

  <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
  <link rel="stylesheet" href="https://unpkg.com/leaflet-draw@1.0.4/dist/leaflet.draw.css" />

  <style>
    :root{
      --bg:#0b0f19;
      --card:#111a2e;
      --text:#e6eaf2;
      --muted:#a8b3cf;
      --border: rgba(255,255,255,.10);
      --primary:#6ea8fe;
      --focus: rgba(110,168,254,.45);
      --radius: 16px;
      --container: 1200px;
      --gap: 14px;
      --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", "Courier New", monospace;
      --font: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial;
    }
    body{ margin:0; font-family: var(--font); background: var(--bg); color: var(--text); }
    .wrap{
      max-width: var(--container);
      margin: 18px auto;
      padding: 0 14px 24px;
      display: grid;
      grid-template-columns: 1.2fr .8fr;
      gap: var(--gap);
    }
    header{
      max-width: var(--container);
      margin: 18px auto 0;
      padding: 0 14px;
      display:flex;
      align-items:baseline;
      justify-content:space-between;
      gap: 12px;
    }
    h1{ font-size: 18px; margin:0; letter-spacing: .2px; }
    .hint{ color: var(--muted); font-size: 13px; margin-top: 6px; line-height:1.35; }
    .card{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      box-shadow: 0 18px 60px rgba(0,0,0,.35);
      overflow: hidden;
    }
    #map{ height: 70vh; min-height: 520px; }
    .panel{ padding: 12px; display:flex; flex-direction:column; gap: 10px; }
    label{ color: var(--muted); font-size: 12px; }
    textarea{
      width: 100%;
      min-height: 160px;
      resize: vertical;
      background: rgba(255,255,255,.04);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 10px;
      color: var(--text);
      font-family: var(--mono);
      font-size: 12px;
      outline: none;
    }
    textarea:focus{ border-color: var(--primary); box-shadow: 0 0 0 4px var(--focus); }
    .row{ display:flex; gap: 10px; flex-wrap: wrap; align-items: center; }
    .field{
      padding: 8px; border-radius: 10px;
      border:1px solid var(--border);
      background: rgba(255,255,255,.04);
      color:var(--text);
      font-family: var(--mono);
    }
    select.field{ font-family: var(--font); }
    button{
      appearance:none;
      border: 1px solid var(--border);
      background: rgba(255,255,255,.06);
      color: var(--text);
      padding: 10px 12px;
      border-radius: 12px;
      cursor: pointer;
      font-weight: 600;
    }
    button.primary{ border-color: rgba(110,168,254,.35); background: rgba(110,168,254,.16); }
    button:disabled{ opacity:.55; cursor:not-allowed; }
    .status{
      color: var(--muted);
      font-size: 13px;
      line-height: 1.35;
      padding: 8px 10px;
      border-radius: 12px;
      background: rgba(0,0,0,.18);
      border: 1px solid var(--border);
    }
    .status b{ color: var(--text); }
    .err{ border-color: rgba(255,100,100,.35); background: rgba(255,100,100,.10); color: #ffd1d1; }
    .ok{ border-color: rgba(120,220,160,.35); background: rgba(120,220,160,.08); }
    .small{ font-size: 12px; color: var(--muted); }
    a{ color: var(--primary); text-decoration: none; }
    a:hover{ text-decoration: underline; }
    .scene-list{ display:flex; flex-direction:column; gap:8px; }
    .scene{
      border:1px solid var(--border);
      background: rgba(255,255,255,.04);
      border-radius: 12px;
      padding: 10px;
      cursor:pointer;
    }
    .scene.active{ border-color: rgba(110,168,254,.55); box-shadow: 0 0 0 4px rgba(110,168,254,.18); }
    .scene .top{ display:flex; justify-content:space-between; gap:10px; }
    .scene .id{ font-family: var(--mono); font-size: 12px; color: var(--text); }
    .scene .meta{ font-size: 12px; color: var(--muted); margin-top:6px; line-height:1.25; }
    .thumb{ margin-top:8px; max-width:100%; border-radius:10px; border:1px solid var(--border); }
    code.kv{ font-family: var(--mono); font-size: 12px; color: var(--text); }
  </style>
</head>
<body>
  <header>
    <div>
      <h1>{{ title }}</h1>
      <div class="hint">
        Zeichne ein Polygon oder Rechteck (ein Feature aktiv). Dann: <b>Szenen suchen</b> → auswählen → <b>Vorschau</b> (TrueColor/FalseColor) → Download.
        <br>
        STAC: <code class="kv">{{ stac_api_url }}</code> · Collection: <code class="kv">{{ stac_collection }}</code>
      </div>
    </div>
    <div class="small">API: <code>/api/search</code> · <code>/api/preview</code> · <code>/api/png</code> · <code>/api/geotiff</code></div>
  </header>

  <div class="wrap">
    <div class="card">
      <div id="map"></div>
    </div>

    <div class="card">
      <div class="panel">
        <div class="row">
          <button id="btn-clear">AOI löschen</button>
          <button class="primary" id="btn-search" disabled>Szenen suchen</button>
          <button class="primary" id="btn-preview" disabled>Vorschau laden</button>
        </div>

        <div class="row">
          <label>Letzte N:</label>
          <input id="limit_n" class="field" type="number" min="1" max="30" step="1" value="6" style="width:90px;">
          <label>Cloud max (%):</label>
          <input id="cloud_max" class="field" type="number" min="0" max="100" step="1" value="20" style="width:90px;">
          <label>Composite:</label>
          <select id="composite" class="field">
            <option value="truecolor">TrueColor (RGB)</option>
            <option value="falsecolor">FalseColor (NIR/R/G)</option>
          </select>
        </div>

        <div id="status" class="status">Noch keine AOI.</div>

        <div class="row">
          <button id="btn-geojson" disabled>GeoJSON herunterladen</button>
          <button id="btn-png" disabled>PNG herunterladen</button>
          <button id="btn-tif" disabled>GeoTIFF herunterladen</button>
        </div>

        <label>Gefundene Szenen</label>
        <div id="scenes" class="scene-list"></div>

        <label>GeoJSON (aktuelles Feature, EPSG:4326)</label>
        <textarea id="geojson" spellcheck="false" placeholder="Hier erscheint das GeoJSON…"></textarea>

        <div class="small">
          Serverseitige Limits: <b>{{ max_area_km2 }} km²</b> AOI · <b>{{ max_dim_px }} px</b> Render-Edge.
        </div>
      </div>
    </div>
  </div>

  <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
  <script src="https://unpkg.com/leaflet-draw@1.0.4/dist/leaflet.draw.js"></script>

  <script>
    const map = L.map('map', { preferCanvas: true }).setView([49.87, 8.65], 10);

    const osm = L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
      maxZoom: 20,
      attribution: '&copy; OpenStreetMap'
    }).addTo(map);

    const drawn = new L.FeatureGroup().addTo(map);

    const drawControl = new L.Control.Draw({
      draw: {
        polyline: false, circle: false, circlemarker: false, marker: false,
        polygon: { allowIntersection: false, showArea: true },
        rectangle: true
      },
      edit: { featureGroup: drawn, edit: true, remove: false }
    });
    map.addControl(drawControl);

    let overlay = null;
    let currentFeature = null;
    let currentJob = null;
    let currentItems = [];
    let selectedItemId = null;

    const elGeo = document.getElementById('geojson');
    const elStatus = document.getElementById('status');
    const elScenes = document.getElementById('scenes');

    const btnClear = document.getElementById('btn-clear');
    const btnSearch = document.getElementById('btn-search');
    const btnPreview = document.getElementById('btn-preview');
    const btnGJ = document.getElementById('btn-geojson');
    const btnPNG = document.getElementById('btn-png');
    const btnTIF = document.getElementById('btn-tif');

    const elLimitN = document.getElementById('limit_n');
    const elCloudMax = document.getElementById('cloud_max');
    const elComposite = document.getElementById('composite');

    function setStatus(html, cls){
      elStatus.className = 'status' + (cls ? (' ' + cls) : '');
      elStatus.innerHTML = html;
    }

    function setButtons(hasFeature, hasSelection, hasJob){
      btnSearch.disabled = !hasFeature;
      btnPreview.disabled = !(hasFeature && hasSelection);
      btnGJ.disabled = !hasFeature;
      btnPNG.disabled = !hasJob;
      btnTIF.disabled = !hasJob;
    }

    function clearAll(){
      drawn.clearLayers();
      currentFeature = null;
      currentJob = null;
      currentItems = [];
      selectedItemId = null;
      elScenes.innerHTML = '';
      elGeo.value = '';
      if(overlay){ map.removeLayer(overlay); overlay = null; }
      setButtons(false, false, false);
      setStatus('Noch keine AOI.', '');
    }

    function featureToGeoJSON(layer){
      return { type: "Feature", properties: { epsg: 4326 }, geometry: layer.toGeoJSON().geometry };
    }

    function downloadText(filename, text){
      const blob = new Blob([text], {type: 'application/json;charset=utf-8'});
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url; a.download = filename;
      document.body.appendChild(a); a.click(); a.remove();
      URL.revokeObjectURL(url);
    }

    function renderSceneList(items){
      elScenes.innerHTML = '';
      if(!items || !items.length){
        elScenes.innerHTML = '<div class="small">Keine Treffer.</div>';
        return;
      }
      for(const it of items){
        const div = document.createElement('div');
        div.className = 'scene' + (it.id === selectedItemId ? ' active' : '');
        const dt = it.datetime ? it.datetime.replace('T',' ').replace('Z',' UTC') : '';
        const cc = (it.cloud_cover === null || it.cloud_cover === undefined) ? 'n/a' : String(it.cloud_cover);
        div.innerHTML = `
          <div class="top">
            <div class="id">${it.id}</div>
            <div class="small">${dt}</div>
          </div>
          <div class="meta">Cloud: <b>${cc}</b> · EPSG: <b>${it.epsg || 'n/a'}</b></div>
          ${it.thumbnail ? `<img class="thumb" src="${it.thumbnail}" alt="thumbnail">` : ``}
        `;
        div.addEventListener('click', () => {
          selectedItemId = it.id;
          for(const c of elScenes.querySelectorAll('.scene')) c.classList.remove('active');
          div.classList.add('active');
          setButtons(!!currentFeature, true, !!currentJob);
          setStatus(`Szene ausgewählt: <b>${it.id}</b> · Composite: <b>${elComposite.value}</b>`, 'ok');
        });
        elScenes.appendChild(div);
      }
    }

    map.on(L.Draw.Event.CREATED, function (e) {
      drawn.clearLayers();
      if(overlay){ map.removeLayer(overlay); overlay = null; }
      currentJob = null;
      currentItems = [];
      selectedItemId = null;
      elScenes.innerHTML = '';

      const layer = e.layer;
      drawn.addLayer(layer);
      currentFeature = layer;

      const gj = featureToGeoJSON(layer);
      elGeo.value = JSON.stringify(gj, null, 2);

      setButtons(true, false, false);
      setStatus('AOI gesetzt. Klicke <b>Szenen suchen</b>.', 'ok');
    });

    map.on('draw:edited', function(){
      if(!currentFeature) return;
      const layers = drawn.getLayers();
      if(layers.length < 1) return;
      currentFeature = layers[0];
      const gj = featureToGeoJSON(currentFeature);
      elGeo.value = JSON.stringify(gj, null, 2);

      currentJob = null;
      currentItems = [];
      selectedItemId = null;
      elScenes.innerHTML = '';
      if(overlay){ map.removeLayer(overlay); overlay = null; }

      setButtons(true, false, false);
      setStatus('AOI geändert. Bitte <b>Szenen suchen</b> erneut ausführen.', 'ok');
    });

    btnClear.addEventListener('click', clearAll);

    btnGJ.addEventListener('click', () => {
      if(!currentFeature) return;
      downloadText('aoi.geojson', elGeo.value);
    });

    async function apiPostJson(url, payload){
      const res = await fetch(url, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });
      let data = null;
      try { data = await res.json(); } catch(e) { data = { error: `Antwort ist kein JSON (HTTP ${res.status})` }; }
      if(!res.ok){
        throw new Error(data && data.error ? data.error : `HTTP ${res.status}`);
      }
      return data;
    }

    btnSearch.addEventListener('click', async () => {
      if(!currentFeature) return;
      const limit_n = Math.max(1, Math.min(30, Number(elLimitN.value || 6)));
      const cloud_max = Number(elCloudMax.value);
      let gj;
      try{ gj = JSON.parse(elGeo.value); } catch(e){
        setStatus('GeoJSON ist ungültig.', 'err'); return;
      }

      setButtons(true, false, false);
      setStatus(`STAC /search Anfrage wird gesendet…<br><span class="small">Limit=${limit_n} · Cloud&lt;${cloud_max}%</span>`, '');

      try{
        const data = await apiPostJson('/api/search', { geojson: gj, limit_n, cloud_max });
        currentItems = data.items || [];
        selectedItemId = currentItems.length ? currentItems[0].id : null;
        renderSceneList(currentItems);
        setButtons(true, !!selectedItemId, false);

        if(data.debug && data.debug.search_body){
          const bodyStr = JSON.stringify(data.debug.search_body);
          setStatus(`Szenen gefunden: <b>${currentItems.length}</b><br><span class="small">STAC POST ${data.debug.search_url}<br><code class="kv">${bodyStr.replaceAll('<','&lt;')}</code></span>`, 'ok');
        } else {
          setStatus(`Szenen gefunden: <b>${currentItems.length}</b>`, 'ok');
        }
      }catch(err){
        setStatus('Fehler: ' + (err && err.message ? err.message : String(err)), 'err');
      }
    });

    btnPreview.addEventListener('click', async () => {
      if(!currentFeature || !selectedItemId) return;
      if (btnPreview.dataset.busy === "1") return;
      btnPreview.dataset.busy = "1";

      let gj;
      try{ gj = JSON.parse(elGeo.value); } catch(e){
        setStatus('GeoJSON ist ungültig.', 'err'); btnPreview.dataset.busy="0"; return;
      }

      const composite = elComposite.value;

      setButtons(true, true, false);
      setStatus(`Preview wird gerendert…<br><span class="small">Item=${selectedItemId} · Composite=${composite}</span>`, '');

      try{
        const data = await apiPostJson('/api/preview', { geojson: gj, item_id: selectedItemId, composite });

        currentJob = data.job_id;

        if(overlay){ map.removeLayer(overlay); overlay = null; }
        const b = data.overlay.bounds; // [[south, west],[north, east]]
        overlay = L.imageOverlay(data.overlay.url, b, { opacity: 1.0, interactive: false });
        overlay.addTo(map);

        map.fitBounds(L.latLngBounds(b).pad(0.15));

        setButtons(true, true, true);
        setStatus(
          `Overlay geladen. <b>AOI</b>: ${data.aoi_area_km2.toFixed(3)} km² · <b>EPSG</b>: ${data.epsg} · <b>${data.composite}</b>`,
          'ok'
        );

        btnPNG.onclick = () => { window.location = data.download.png; };
        btnTIF.onclick = () => { window.location = data.download.geotiff; };

      }catch(err){
        currentJob = null;
        setButtons(true, true, false);
        setStatus('Fehler: ' + (err && err.message ? err.message : String(err)), 'err');
      }finally{
        btnPreview.dataset.busy = "0";
      }
    });

    clearAll();
  </script>
</body>
</html>
"""


# ------------------------------------------------------------
# Routes
# ------------------------------------------------------------

@app.get("/")
def index():
    return render_template_string(
        INDEX_HTML,
        title=APP_TITLE,
        stac_api_url=STAC_API_URL,
        stac_collection=STAC_COLLECTION,
        max_area_km2=MAX_AOI_AREA_KM2,
        max_dim_px=MAX_RENDER_DIM_PX,
    )


@app.post("/api/search")
def api_search():
    try:
        body = request.get_json(force=True, silent=False) or {}
        gj = _parse_geojson(body.get("geojson"))
        geom = _extract_single_geometry(gj)
        if geom.is_empty:
            return _json_error("Geometrie ist leer.", 400)
        if geom.geom_type not in ("Polygon", "MultiPolygon"):
            return _json_error(f"Nur Polygon/MultiPolygon erlaubt (bekommen: {geom.geom_type}).", 400)

        limit_n = int(body.get("limit_n", 6))
        limit_n = max(1, min(30, limit_n))

        cloud_max = body.get("cloud_max", None)
        cloud_max = None if cloud_max is None or cloud_max == "" else float(cloud_max)

        search_body, feats = _stac_search(mapping(geom), limit_n=limit_n, cloud_max=cloud_max)

        items = []
        for f in feats:
            props = f.get("properties") or {}
            assets = f.get("assets") or {}
            thumb = None
            if "thumbnail" in assets and (assets["thumbnail"] or {}).get("href"):
                thumb = assets["thumbnail"]["href"]
            else:
                # also check links rel=thumbnail if present
                for lk in (f.get("links") or []):
                    if (lk.get("rel") == "thumbnail") and lk.get("href"):
                        thumb = lk.get("href")
                        break

            items.append(
                {
                    "id": f.get("id"),
                    "datetime": props.get("datetime"),
                    "cloud_cover": props.get("eo:cloud_cover", None),
                    "epsg": props.get("proj:epsg", None),
                    "thumbnail": thumb,
                }
            )

        return jsonify(
            {
                "items": items,
                "debug": {
                    "search_url": f"{STAC_API_URL}/search",
                    "search_body": search_body,
                },
            }
        )
    except RuntimeError as e:
        # upstream STAC errors
        return _json_error(str(e), 503)
    except Exception as e:
        return _json_error(str(e), 400)


@app.post("/api/preview")
def api_preview():
    try:
        body = request.get_json(force=True, silent=False) or {}
        gj = _parse_geojson(body.get("geojson"))
        item_id = (body.get("item_id") or "").strip()
        composite = (body.get("composite") or "truecolor").strip()

        if not item_id:
            return _json_error("item_id fehlt.", 400)

        geom = _extract_single_geometry(gj)
        if geom.is_empty:
            return _json_error("Geometrie ist leer.", 400)
        if geom.geom_type not in ("Polygon", "MultiPolygon"):
            return _json_error(f"Nur Polygon/MultiPolygon erlaubt (bekommen: {geom.geom_type}).", 400)

        item = _stac_get_item(item_id)
        rr = _render_composite_from_item(geom, item, composite)

        sw, ne = rr.bounds_wgs84
        return jsonify(
            {
                "job_id": rr.job_id,
                "item_id": rr.item_id,
                "composite": rr.composite,
                "epsg": rr.epsg,
                "aoi_area_km2": rr.aoi_area_km2,
                "overlay": {
                    "url": f"/r/{rr.job_id}/overlay.png",
                    "bounds": [[sw[0], sw[1]], [ne[0], ne[1]]],
                },
                "download": {
                    "png": f"/r/{rr.job_id}/aoi.png",
                    "geotiff": f"/r/{rr.job_id}/aoi.tif",
                },
            }
        )
    except RuntimeError as e:
        return _json_error(str(e), 503)
    except Exception as e:
        return _json_error(str(e), 400)


@app.post("/api/png")
def api_png():
    """
    API: { geojson, item_id, composite } -> PNG overlay (RGBA)
    """
    try:
        body = request.get_json(force=True, silent=False) or {}
        gj = _parse_geojson(body.get("geojson"))
        item_id = (body.get("item_id") or "").strip()
        composite = (body.get("composite") or "truecolor").strip()
        if not item_id:
            return _json_error("item_id fehlt.", 400)

        geom = _extract_single_geometry(gj)
        item = _stac_get_item(item_id)
        rr = _render_composite_from_item(geom, item, composite)

        return send_file(
            rr.png_path,
            mimetype="image/png",
            as_attachment=True,
            download_name=f"s2_{rr.item_id}_{rr.composite}_epsg{rr.epsg}.png",
            conditional=True,
        )
    except RuntimeError as e:
        return _json_error(str(e), 503)
    except Exception as e:
        return _json_error(str(e), 400)


@app.post("/api/geotiff")
def api_geotiff():
    """
    API: { geojson, item_id, composite } -> GeoTIFF RGBA (8-bit)
    """
    try:
        body = request.get_json(force=True, silent=False) or {}
        gj = _parse_geojson(body.get("geojson"))
        item_id = (body.get("item_id") or "").strip()
        composite = (body.get("composite") or "truecolor").strip()
        if not item_id:
            return _json_error("item_id fehlt.", 400)

        geom = _extract_single_geometry(gj)
        item = _stac_get_item(item_id)
        rr = _render_composite_from_item(geom, item, composite)

        return send_file(
            rr.tif_path,
            mimetype="image/tiff",
            as_attachment=True,
            download_name=f"s2_{rr.item_id}_{rr.composite}_epsg{rr.epsg}.tif",
            conditional=True,
        )
    except RuntimeError as e:
        return _json_error(str(e), 503)
    except Exception as e:
        return _json_error(str(e), 400)


@app.get("/r/<job_id>/overlay.png")
def job_overlay(job_id: str):
    # any composite
    matches = list(TMP_DIR.glob(f"{job_id}.*.png"))
    if not matches:
        return _json_error("Job nicht gefunden/abgelaufen.", 404)
    return send_file(matches[0], mimetype="image/png", as_attachment=False, conditional=True)


@app.get("/r/<job_id>/aoi.png")
def job_png(job_id: str):
    matches = list(TMP_DIR.glob(f"{job_id}.*.png"))
    if not matches:
        return _json_error("Job nicht gefunden/abgelaufen.", 404)
    return send_file(matches[0], mimetype="image/png", as_attachment=True, download_name=matches[0].name, conditional=True)


@app.get("/r/<job_id>/aoi.tif")
def job_tif(job_id: str):
    matches = list(TMP_DIR.glob(f"{job_id}.*.tif"))
    if not matches:
        return _json_error("Job nicht gefunden/abgelaufen.", 404)
    return send_file(matches[0], mimetype="image/tiff", as_attachment=True, download_name=matches[0].name, conditional=True)


@app.get("/healthz")
def healthz():
    return Response("ok", mimetype="text/plain")


if __name__ == "__main__":
    port = int(os.getenv("PORT", "8080"))
    app.run(host="0.0.0.0", port=port, debug=False)
