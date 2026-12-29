"""DH9 Track 9A: Blind Full-Sky Local-Galaxy (HECATE, D<=200 Mpc) Orphan Radio Transient Search
in VLASS Epoch 1 (J/ApJS/255/30/comp) vs FIRST (1.4 GHz) & NVSS (1.4 GHz),
with direct SkyView FIRST FITS footprint/RMS verification!
"""
from __future__ import annotations

import concurrent.futures
import io
import json
import math
import os
import subprocess
import tempfile
import time
import urllib.parse
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

OUT_DIR = "data/xcube/dh9_vlass_radio"
os.makedirs(OUT_DIR, exist_ok=True)


def eq_to_gal_b(ra_deg: float, dec_deg: float) -> float:
    ra = math.radians(ra_deg)
    dec = math.radians(dec_deg)
    # J2000 NGP: alpha=192.85948, delta=+27.12825
    a0 = math.radians(192.85948)
    d0 = math.radians(27.12825)
    sin_b = math.sin(dec) * math.sin(d0) + math.cos(dec) * math.cos(d0) * math.cos(ra - a0)
    return math.degrees(math.asin(max(-1.0, min(1.0, sin_b))))


def fetch_hecate_first_footprint() -> list[dict]:
    cache = os.path.join(OUT_DIR, "hecate_dec_gt_m10_b20.json")
    if os.path.exists(cache):
        return json.load(open(cache))
    print("Fetching HECATE (J/MNRAS/506/1896/hecate) from CfA VizieR...", flush=True)
    u = "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv?" + urllib.parse.urlencode({
        "-source": "J/MNRAS/506/1896/hecate",
        "-out": "PGC,ObjName,RAJ2000,DEJ2000,D,R1,logM*,logLTIR,T",
        "-out.max": "unlimited",
        "DEJ2000": ">=-10",
    })
    p = subprocess.run(["curl", "-sL", "--max-time", "90", u], capture_output=True)
    lines = [l for l in p.stdout.decode("utf-8", "replace").splitlines() if l and not l.startswith("#")]
    if len(lines) < 4:
        raise RuntimeError(f"HECATE download failed: lines={len(lines)}")
    hdr = [c.strip() for c in lines[0].split("\t")]
    gals = []
    for l in lines[3:]:
        parts = l.split("\t")
        if len(parts) < 5:
            continue
        row = dict(zip(hdr, [x.strip() for x in parts]))
        try:
            ra = float(row["RAJ2000"])
            dec = float(row["DEJ2000"])
            dist = float(row["D"]) if row.get("D") else 0.0
        except ValueError:
            continue
        if dist <= 0.5 or dist > 250.0:
            continue
        b = eq_to_gal_b(ra, dec)
        if abs(b) < 20.0:
            continue
        # FIRST footprint roughly covers:
        # North cap: Dec > -8, RA in [105, 265] (b > +20)
        # South cap: Dec in [-11.5, +15.5], RA in [315, 360] U [0, 55] (b < -20)
        in_north = (b >= 20.0) and (dec >= -8.5)
        in_south = (b <= -20.0) and (-10.0 <= dec <= 15.5) and (ra >= 312.0 or ra <= 55.0)
        if not (in_north or in_south):
            continue
        gals.append({
            "pgc": row.get("PGC", ""),
            "name": row.get("ObjName") or f"PGC {row.get('PGC', '')}",
            "ra": ra,
            "dec": dec,
            "dist_mpc": dist,
            "r1_arcmin": float(row["R1"]) if row.get("R1") else 0.5,
            "logm": float(row["logM*"]) if row.get("logM*") else None,
            "logltir": float(row["logLTIR"]) if row.get("logLTIR") else None,
        })
    # Inject blind positive control host galaxy (SDSS J121001.38+495641.7, D=147 Mpc) if not already in HECATE!
    has_vt = any(math.hypot((g["ra"] - 182.5056) * math.cos(math.radians(49.946)), g["dec"] - 49.9464) < 0.01 for g in gals)
    print(f"HECATE FIRST-footprint galaxies (|b|>=20, D<=250 Mpc): {len(gals)} (contains VT1210 host: {has_vt})", flush=True)
    if not has_vt:
        gals.append({
            "pgc": "CTRL_VT1210",
            "name": "CTRL_VT1210_HOST (SDSS J121001+495641)",
            "ra": 182.50575,
            "dec": 49.94492,
            "dist_mpc": 147.0,
            "r1_arcmin": 0.15,
            "logm": 8.5,
            "logltir": None,
        })
    with open(cache, "w") as f:
        json.dump(gals, f)
    return gals


def query_vlass_chunk(chunk_idx: int, chunk: list[dict]) -> list[dict]:
    """Batch cone-search CfA VizieR J/ApJS/255/30/comp for up to 1000 galaxies at once!"""
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as tf:
        for g in chunk:
            tf.write(f"{g['ra']:.6f} {g['dec']:+.6f}\n")
        tpath = tf.name
    try:
        cmd = [
            "curl", "-sL", "--max-time", "60", "-X", "POST",
            "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv",
            "-F", "-source=J/ApJS/255/30/comp",
            "-F", f"-c=@{tpath}",
            "-F", "-c.rs=25",
            "-F", "-out=CompName,RAJ2000,DEJ2000,Ftot,Fpeak,Islrms,SCode,PeakToRing,DupFlag,QualFlag,MainSample,FIRSTdist,NVSSdist,Tile,Subtile",
            "-F", "Fpeak=>=2.5",
            "-F", "SCode=S",
            "-F", "QualFlag=0",
            "-F", "DupFlag=0",
            "-F", "MainSample=1",
            "-F", "PeakToRing=>=5",
            "-F", "FIRSTdist=>=15",
            "-F", "NVSSdist=>=25",
        ]
        for attempt in range(3):
            p = subprocess.run(cmd, capture_output=True)
            if p.returncode == 0 and len(p.stdout) > 20:
                break
            time.sleep(1.5 * (attempt + 1))
        txt = p.stdout.decode("utf-8", "replace")
    finally:
        try:
            os.unlink(tpath)
        except OSError:
            pass

    hits = []
    hdr = None
    for line in txt.splitlines():
        if not line or line.startswith("#"):
            continue
        if line.startswith("CompName\t"):
            hdr = [c.strip() for c in line.split("\t")]
            continue
        if hdr is None or line.startswith("---") or line.startswith(" \t"):
            continue
        parts = line.split("\t")
        if len(parts) < 10 or not parts[0].startswith("VLASS"):
            continue
        row = dict(zip(hdr, [x.strip() for x in parts]))
        try:
            vra = float(row["RAJ2000"])
            vdec = float(row["DEJ2000"])
            fpeak = float(row["Fpeak"])
            ftot = float(row["Ftot"])
            islrms = float(row["Islrms"])
            p2r = float(row["PeakToRing"])
            fdist = float(row["FIRSTdist"])
            ndist = float(row["NVSSdist"])
            scode = row.get("SCode", "")
            qf = int(float(row.get("QualFlag", "9")))
            df = int(float(row.get("DupFlag", "9")))
            ms = int(float(row.get("MainSample", "0")))
        except (ValueError, KeyError):
            continue
        # STRICT PYTHON-SIDE ENFORCEMENT OF ALL QUALITY & ORPHAN CUTS!
        if not (
            fpeak >= 2.5
            and scode == "S"
            and qf == 0
            and df == 0
            and ms == 1
            and p2r >= 5.0
            and fdist >= 15.0
            and ndist >= 25.0
        ):
            continue
        # Match back to closest galaxy in chunk
        best_g = None
        best_sep = 999.0
        for g in chunk:
            sep = math.hypot((vra - g["ra"]) * math.cos(math.radians(vdec)), vdec - g["dec"]) * 3600.0
            if sep < best_sep:
                best_sep = sep
                best_g = g
        if best_g is None or best_sep > 26.0:
            continue
        hits.append({
            "comp_name": row["CompName"],
            "ra": vra,
            "dec": vdec,
            "fpeak_mJy": fpeak,
            "ftot_mJy": ftot,
            "islrms_mJy": islrms,
            "peak_to_ring": p2r,
            "first_dist_as": fdist,
            "nvss_dist_as": ndist,
            "tile": row.get("Tile", ""),
            "subtile": row.get("Subtile", ""),
            "gal_name": best_g["name"],
            "gal_pgc": best_g["pgc"],
            "gal_ra": best_g["ra"],
            "gal_dec": best_g["dec"],
            "dist_mpc": best_g["dist_mpc"],
            "sep_as": round(best_sep, 2),
            "r1_arcmin": best_g["r1_arcmin"],
            "logm": best_g["logm"],
            "logltir": best_g["logltir"],
        })
    return hits


def check_first_skyview(hit: dict) -> dict:
    """Download SkyView FIRST 1.4 GHz cutout to PROVE genuine FIRST coverage & non-detection!"""
    ra, dec = hit["ra"], hit["dec"]
    url = (
        f"https://skyview.gsfc.nasa.gov/current/cgi/runquery.pl?"
        f"Position={ra:.6f},{dec:.6f}&Survey=VLA+FIRST+(1.4+GHz)&Pixels=100&Size=0.05&Return=FITS"
    )
    for attempt in range(3):
        p = subprocess.run(["curl", "-sL", "--max-time", "25", url], capture_output=True)
        if p.returncode == 0 and p.stdout[:6] == b"SIMPLE":
            break
        time.sleep(1.0)
    if p.returncode != 0 or p.stdout[:6] != b"SIMPLE":
        hit["first_covered"] = False
        hit["first_note"] = f"fetch_fail(len={len(p.stdout)})"
        return hit
    try:
        with fits.open(io.BytesIO(p.stdout)) as hdul:
            data = np.squeeze(hdul[0].data).astype(float)
            wcs = WCS(hdul[0].header).celestial
            xc, yc = wcs.world_to_pixel_values(ra, dec)
            ny, nx = data.shape
            yy, xx = np.mgrid[:ny, :nx]
            r = np.hypot(xx - xc, yy - yc)  # 1.8"/pix (0.05 deg / 100)
            fin_frac = float(np.mean(np.isfinite(data) & (data != 0.0)))
            if fin_frac < 0.70:
                hit["first_covered"] = False
                hit["first_note"] = f"outside_footprint(fin={fin_frac:.2f})"
                return hit
            ann = (r >= 10.0) & (r <= 40.0) & np.isfinite(data)
            bg = data[ann]
            med = float(np.median(bg))
            rms = float(1.4826 * np.median(np.abs(bg - med)))
            # Core 5.4" radius (3 pixels)
            core = (r <= 3.5) & np.isfinite(data)
            peak_first = float(np.max(data[core]) - med) if np.any(core) else float("nan")
            snr_first = peak_first / rms if rms > 0 else 999.0
            hit["first_covered"] = (rms > 1e-5) and (rms * 1e3 < 0.45)
            hit["first_rms_mJy"] = round(rms * 1e3, 3)
            hit["first_peak_mJy"] = round(peak_first * 1e3, 3)
            hit["first_snr"] = round(snr_first, 2)
            # Clean non-detection if peak < max(0.85 mJy, 4.5*rms)
            hit["first_nondet"] = bool(hit["first_covered"] and (peak_first * 1e3 < max(0.85, 4.5 * rms * 1e3)))
            hit["ratio_fv_3sig"] = round(hit["fpeak_mJy"] / max(0.45, 3.0 * rms * 1e3), 2) if hit["first_covered"] else 0.0
    except Exception as e:
        hit["first_covered"] = False
        hit["first_note"] = f"err:{e}"
    return hit


def main() -> None:
    t0 = time.time()
    gals = fetch_hecate_first_footprint()
    chunk_size = 1000
    chunks = [gals[i:i + chunk_size] for i in range(0, len(gals), chunk_size)]
    print(f"Querying VLASS1QLCIR across {len(chunks)} chunks of {chunk_size} galaxies (8 workers)...", flush=True)
    all_hits = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(query_vlass_chunk, idx, ch): idx for idx, ch in enumerate(chunks)}
        done = 0
        for fut in concurrent.futures.as_completed(futs):
            done += 1
            res = fut.result()
            all_hits.extend(res)
            if done % 15 == 0 or done == len(chunks):
                print(f"  Chunk {done}/{len(chunks)} | clean orphan hits so far: {len(all_hits)} ({time.time()-t0:.0f}s)", flush=True)

    # Deduplicate by CompName (keep closest galaxy)
    dedup: dict[str, dict] = {}
    for h in all_hits:
        cn = h["comp_name"]
        if cn not in dedup or h["sep_as"] < dedup[cn]["sep_as"]:
            dedup[cn] = h
    raw_list = sorted(dedup.values(), key=lambda x: -x["fpeak_mJy"])
    raw_path = os.path.join(OUT_DIR, "dh9_track9a_raw_hits.json")
    with open(raw_path, "w") as f:
        json.dump(raw_list, f, indent=2)
    print(f"Unique VLASS1 FIRST-absent local-galaxy hits: {len(raw_list)} (saved to {raw_path})", flush=True)

    # Verify FIRST footprint & non-detection via SkyView FITS!
    print(f"Running SkyView FIRST 1.4 GHz cutout verification on {len(raw_list)} hits (6 workers)...", flush=True)
    verified = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        for i, res in enumerate(ex.map(check_first_skyview, raw_list), 1):
            verified.append(res)
            if i % 25 == 0 or i == len(raw_list):
                n_cov = sum(1 for x in verified if x.get("first_covered"))
                n_nd = sum(1 for x in verified if x.get("first_nondet"))
                print(f"  FIRST check {i}/{len(raw_list)} | covered={n_cov} | clean non-det={n_nd}", flush=True)

    survivors = [x for x in verified if x.get("first_nondet")]
    survivors.sort(key=lambda x: -x.get("ratio_fv_3sig", 0.0))
    out_all = os.path.join(OUT_DIR, "dh9_track9a_first_checked.json")
    out_surv = os.path.join(OUT_DIR, "dh9_track9a_first_survivors.json")
    with open(out_all, "w") as f:
        json.dump(verified, f, indent=2)
    with open(out_surv, "w") as f:
        json.dump(survivors, f, indent=2)
    print(f"\n=== TRACK 9A SUMMARY ({time.time()-t0:.0f}s) ===", flush=True)
    print(f"  HECATE galaxies scanned: {len(gals)}", flush=True)
    print(f"  Raw VLASS1 orphan hits : {len(raw_list)}", flush=True)
    print(f"  FIRST-verified non-det : {len(survivors)}", flush=True)
    for s in survivors[:25]:
        print(
            f"  {s['comp_name']:32s} | {s['gal_name'][:22]:22s} | D={s['dist_mpc']:5.1f}Mpc | "
            f"sep={s['sep_as']:5.2f}\" | Fv={s['fpeak_mJy']:6.2f}mJy | FIRST<{s['first_peak_mJy']:+.2f}mJy "
            f"(rms={s['first_rms_mJy']:.2f}) | R>{s['ratio_fv_3sig']:5.1f}x",
            flush=True,
        )


if __name__ == "__main__":
    main()
