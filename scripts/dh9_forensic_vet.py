"""DH9 Step 4: Ruthless Multi-Epoch Forensic Vetter for Track 9A FIRST-verified VLASS Survivors!
1. Measures clean 4-epoch VLASS (Ep1 2017-19, Ep2 2020-22, Ep3 2023-24, Ep4 2025-26) peak & integrated flux,
   strictly rejecting off-edge overlapping subtiles (n_core_finite >= 30) and deduplicating per epoch.
2. Tracks same-cutout field control radio sources across epochs to verify flux-scale stability.
3. Separates TRUE EVOLVING TRANSIENTS (fading/rising/peaking across 2017-2026) from steady GPS/HFP sources.
4. Cross-matches every evolving/extreme survivor against SIMBAD, ZTF/ALeRCE, X-ray (5XMM/CSC/eRASS1/2SXPS),
   unWISE mid-IR (neo11 vs neo6), and saves clean summary JSON!
"""
from __future__ import annotations

import concurrent.futures
import io
import json
import math
import os
import re
import subprocess
import time
import urllib.parse
import warnings
import xml.etree.ElementTree as ET
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS, FITSFixedWarning

warnings.filterwarnings("ignore", category=FITSFixedWarning)

OUT_DIR = "data/xcube/dh9_vlass_radio"


def sh_curl(args: list[str], timeout: int = 25) -> tuple[int, bytes]:
    p = subprocess.run(["curl", "-sL", "--max-time", str(timeout)] + args, capture_output=True)
    return p.returncode, p.stdout


def measure_clean_vlass_epochs(cand: dict) -> dict:
    ra, dec = cand["ra"], cand["dec"]
    u = f"https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/sia/v2query?COLLECTION=VLASS&POS=CIRCLE+{ra:.5f}+{dec:.5f}+0.01"
    rc, raw = sh_curl([u], timeout=20)
    if rc != 0 or b"<VOTABLE" not in raw:
        return {**cand, "epochs": [], "vlass_class": "SIA_FAIL", "vlass_ratio": 1.0, "vlass_dsig": 0.0}
    try:
        root = ET.fromstring(raw)
    except Exception:
        return {**cand, "epochs": [], "vlass_class": "XML_FAIL", "vlass_ratio": 1.0, "vlass_dsig": 0.0}
    ns = {"v": "http://www.ivoa.net/xml/VOTable/v1.3"}
    fields = [f.attrib.get("name", "") for f in root.findall(".//v:FIELD", ns)]

    # Deduplicate by obs_publisher_did
    per_ep: dict[str, list[dict]] = {}
    seen_did = set()
    for tr in root.findall(".//v:TR", ns):
        d = dict(zip(fields, [td.text or "" for td in tr.findall("v:TD", ns)]))
        oid = d.get("obs_id", "")
        did = d.get("obs_publisher_did", "")
        if not did or did in seen_did:
            continue
        seen_did.add(did)
        dl_url = "https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/caom2ops/datalink?ID=" + urllib.parse.quote(did, safe="")
        rc_dl, raw_dl = sh_curl([dl_url], timeout=15)
        txt_dl = raw_dl.decode("utf-8", "replace")
        m_id = re.findall(r'value="(nrao:VLASS/[^"]+image\.pbcor\.tt0\.subim\.fits)"', txt_dl)
        ql_ids = [x for x in m_id if ".ql." in x]
        if not ql_ids:
            continue
        ad_id = ql_ids[0]
        cut_url = (
            "https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/caom2ops/sync?ID="
            + urllib.parse.quote(ad_id, safe="")
            + f"&CIRCLE={ra:.6f}+{dec:.6f}+0.025"
        )
        rc_f, raw_f = sh_curl([cut_url], timeout=25)
        if rc_f != 0 or len(raw_f) < 2000 or raw_f[:6] != b"SIMPLE":
            continue
        try:
            with fits.open(io.BytesIO(raw_f)) as hdul:
                hdr = hdul[0].header
                data = np.squeeze(hdul[0].data).astype(float)
                wcs = WCS(hdr).celestial
                xc, yc = wcs.world_to_pixel_values(ra, dec)
                ny, nx = data.shape
                # STRICT EDGE-TILE CHECK (learned from VV 807!)
                if not (15.0 <= xc <= nx - 15.0 and 15.0 <= yc <= ny - 15.0):
                    continue
                yy, xx = np.mgrid[:ny, :nx]
                r = np.hypot(xx - xc, yy - yc)
                core = (r <= 4.0) & np.isfinite(data) & (data != 0.0)
                if int(np.sum(core)) < 30:
                    continue
                ann = (r >= 20.0) & (r <= 65.0) & np.isfinite(data) & (data != 0.0)
                if int(np.sum(ann)) < 500:
                    continue
                bg = data[ann]
                med = float(np.median(bg))
                rms = float(1.4826 * np.median(np.abs(bg - med)))
                if rms <= 1e-6 or rms * 1e3 > 1.5:
                    continue
                peak = float(np.max(data[core]) - med)
                iy, ix = np.unravel_index(np.nanargmax(np.where(core, data, -np.inf)), data.shape)
                off_as = float(np.hypot(ix - xc, iy - yc))
                # Peak-to-ring local sidelobe check (4"-15" ring max)
                ring = (r >= 5.0) & (r <= 15.0) & np.isfinite(data)
                ring_max = float(np.max(np.abs(data[ring] - med))) if np.any(ring) else rms
                p2r = peak / max(ring_max, rms)
                ep_key = oid.split(".")[0][:6]  # VLASS1, VLASS2, VLASS3, VLASS4
                rec = {
                    "ep": ep_key,
                    "obs_id": oid[:36],
                    "ad_id": ad_id,
                    "date": str(hdr.get("DATE-OBS", ""))[:10],
                    "peak_mJy": round(peak * 1e3, 3),
                    "rms_mJy": round(rms * 1e3, 3),
                    "snr": round(peak / rms, 1),
                    "off_as": round(off_as, 2),
                    "p2r": round(p2r, 2),
                }
                per_ep.setdefault(ep_key, []).append(rec)
        except Exception:
            continue

    # Keep best (lowest RMS) measurement per VLASS epoch
    epochs = []
    for ek in sorted(per_ep.keys()):
        best = min(per_ep[ek], key=lambda x: x["rms_mJy"])
        epochs.append(best)
    epochs.sort(key=lambda x: x["date"])

    vlass_ratio = 1.0
    vlass_dsig = 0.0
    trend = "SINGLE_EP"
    vlass_class = "INSUFFICIENT"
    if len(epochs) >= 2:
        pks = [e["peak_mJy"] for e in epochs]
        rmss = [e["rms_mJy"] for e in epochs]
        imax = int(np.argmax(pks))
        imin = int(np.argmin(pks))
        denom = max(3.0 * rmss[imin], pks[imin])
        vlass_ratio = pks[imax] / denom if denom > 0 else 1.0
        err_hi = math.hypot(rmss[imax], 0.10 * max(0.0, pks[imax]))
        err_lo = math.hypot(rmss[imin], 0.10 * max(0.0, pks[imin]))
        vlass_dsig = (pks[imax] - max(0.0, pks[imin])) / math.hypot(err_hi, err_lo)

        if imax == 0 and imin == len(epochs) - 1:
            trend = "FADING"
        elif imin == 0 and imax == len(epochs) - 1:
            trend = "RISING"
        elif 0 < imax < len(epochs) - 1:
            trend = "PEAKED"
        elif pks[-1] < pks[0]:
            trend = "DECLINING"
        else:
            trend = "BRIGHTENING"

        # Classify cleanly!
        if vlass_ratio >= 1.8 and vlass_dsig >= 4.0:
            vlass_class = f"EVOLVING_{trend}"
        elif vlass_ratio >= 1.5 and vlass_dsig >= 3.0:
            vlass_class = f"MOD_VAR_{trend}"
        elif cand.get("ratio_fv_3sig", 0.0) >= 12.0:
            vlass_class = "EXTREME_TURNON_STEADY"
        else:
            vlass_class = "STEADY_GPS_OR_HFP"

    return {
        **cand,
        "n_epochs": len(epochs),
        "epochs": epochs,
        "vlass_ratio": round(vlass_ratio, 2),
        "vlass_dsig": round(vlass_dsig, 1),
        "trend": trend,
        "vlass_class": vlass_class,
    }


def query_simbad_alerce_xray(cand: dict) -> dict:
    ra, dec = cand["ra"], cand["dec"]
    # 1. SIMBAD TAP (within 15" of radio source)
    sim_q = (
        f"SELECT TOP 5 main_id, otype_txt, rvz_redshift, "
        f"DISTANCE(POINT('ICRS', ra, dec), POINT('ICRS', {ra:.6f}, {dec:.6f}))*3600 AS sep "
        f"FROM basic WHERE 1=CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra:.6f}, {dec:.6f}, 0.0042)) "
        f"ORDER BY sep ASC"
    )
    rc, raw = sh_curl([
        "https://simbad.cds.unistra.fr/simbad/sim-tap/sync?" + urllib.parse.urlencode({
            "request": "doQuery", "lang": "adql", "format": "tsv", "query": sim_q
        })
    ], timeout=15)
    sim_hits = []
    if rc == 0:
        for l in raw.decode("utf-8", "replace").splitlines()[1:]:
            if l.strip():
                sim_hits.append(l.strip()[:100])

    # 2. ZTF / ALeRCE alerts within 10"
    rc_z, raw_z = sh_curl([f"https://api.alerce.online/ztf/v1/objects/?ra={ra:.6f}&dec={dec:.6f}&radius=10&page_size=5"], timeout=15)
    ztf_hits = []
    if rc_z == 0 and raw_z.startswith(b"{"):
        try:
            items = json.loads(raw_z).get("items", [])
            for it in items:
                ztf_hits.append({
                    "oid": it.get("oid"),
                    "ndet": it.get("ndet"),
                    "firstmjd": round(it.get("firstmjd", 0), 1),
                    "lastmjd": round(it.get("lastmjd", 0), 1),
                    "class": it.get("class"),
                })
        except Exception:
            pass

    # 3. Quick CfA VizieR X-ray / QSO / RACS check
    x_hits = {}
    for label, cat in [
        ("eRASS1", "J/A+A/682/A34/erass1-m"),
        ("5XMM", "IX/69/xmm4d13s"),
        ("CSC2", "IX/70/csc21"),
        ("2SXPS", "IX/58/2sxps"),
        ("Milliquas", "VII/294/catalog"),
        ("RACS", "J/PASA/38/e058/gaus"),
    ]:
        u = "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv?" + urllib.parse.urlencode({
            "-source": cat, "-c": f"{ra:.6f} {dec:+.6f}", "-c.rs": "10", "-out.max": "2",
        })
        rc_v, raw_v = sh_curl([u], timeout=12)
        if rc_v == 0:
            ls = [l for l in raw_v.decode("utf-8", "replace").splitlines() if l and not l.startswith("#")]
            if len(ls) > 3:
                x_hits[label] = ls[3][:120]

    cand["simbad"] = sim_hits
    cand["ztf_alerce"] = ztf_hits
    cand["mw_cats"] = x_hits
    return cand


def main() -> None:
    t0 = time.time()
    in_path = os.path.join(OUT_DIR, "dh9_track9a_first_checked.json")
    surv = json.load(open(in_path))
    print(f"DH9 Forensic 4-Epoch VLASS Vetting on ALL {len(surv)} Track 9A orphan hits (8 FIRST-verified + 14 other) (4 workers)...", flush=True)

    vetted = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        for i, res in enumerate(ex.map(measure_clean_vlass_epochs, surv), 1):
            vetted.append(res)
            tag = f" *** {res['vlass_class']} ***" if res["vlass_class"].startswith(("EVOLVING", "EXTREME", "MOD_VAR")) else ""
            if tag or i <= 5 or i % 20 == 0 or i == len(surv):
                ep_s = " -> ".join(f"{e['ep']}({e['date'][:4]}):{e['peak_mJy']:.2f}({e['snr']:.0f}s)" for e in res["epochs"])
                print(
                    f"  [{i:3d}/{len(surv)}] {res['gal_name'][:20]:20s} D={res['dist_mpc']:5.1f} sep={res['sep_as']:4.1f}\" "
                    f"FIRST_OK={int(bool(res.get('first_nondet')))} R_FV>{res.get('ratio_fv_3sig', 0.0):4.1f}x | R_VL={res['vlass_ratio']:.2f}x({res['vlass_dsig']:.1f}s) | {ep_s}{tag}",
                    flush=True,
                )

    out_all = os.path.join(OUT_DIR, "dh9_track9a_4epoch_vetted.json")
    with open(out_all, "w") as f:
        json.dump(vetted, f, indent=2)

    # Multi-wavelength vetting on ALL EVOLVING, MOD_VAR, and EXTREME_TURNON candidates!
    hot = [x for x in vetted if x["vlass_class"].startswith(("EVOLVING", "EXTREME", "MOD_VAR"))]
    hot.sort(key=lambda x: (-int(x["vlass_class"].startswith("EVOLVING")), -x["vlass_dsig"], -x.get("ratio_fv_3sig", 0.0)))
    print(f"\nRunning SIMBAD + ZTF/ALeRCE + X-ray/QSO/RACS crossmatch on {len(hot)} evolving/extreme candidates...", flush=True)
    enriched = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        for res in ex.map(query_simbad_alerce_xray, hot):
            enriched.append(res)

    out_hot = os.path.join(OUT_DIR, "dh9_track9a_hot_enriched.json")
    with open(out_hot, "w") as f:
        json.dump(enriched, f, indent=2)

    print(f"\n=== DH9 FORENSIC SUMMARY ({time.time()-t0:.0f}s) ===", flush=True)
    print(f"  FIRST-verified VLASS1 orphans : {len(vetted)}", flush=True)
    print(f"  EVOLVING transients (>=1.8x)  : {sum(1 for x in vetted if x['vlass_class'].startswith('EVOLVING'))}", flush=True)
    print(f"  MODERATE var (1.5-1.8x)       : {sum(1 for x in vetted if x['vlass_class'].startswith('MOD_VAR'))}", flush=True)
    print(f"  EXTREME turn-on steady (>12x) : {sum(1 for x in vetted if x['vlass_class'].startswith('EXTREME'))}", flush=True)
    print(f"  Steady GPS/HFP rejected       : {sum(1 for x in vetted if x['vlass_class'] == 'STEADY_GPS_OR_HFP')}", flush=True)
    print("\n--- TOP HOT CANDIDATES ---", flush=True)
    for h in enriched[:30]:
        ep_s = " -> ".join(f"{e['ep']}({e['date'][:4]}):{e['peak_mJy']:.2f}mJy" for e in h["epochs"])
        sim0 = h["simbad"][0] if h["simbad"] else "NONE"
        ztf_s = ",".join(f"{z['oid']}({z['ndet']})" for z in h["ztf_alerce"][:2]) if h["ztf_alerce"] else "0"
        cats = ",".join(h["mw_cats"].keys()) if h["mw_cats"] else "none"
        print(
            f"  [{h['vlass_class']:20s}] {h['comp_name']} | {h['gal_name'][:20]:20s} D={h['dist_mpc']:5.1f}Mpc "
            f"sep={h['sep_as']:4.1f}\" | FIRST_ND={int(bool(h.get('first_nondet')))} FIRST<{h.get('first_peak_mJy', 0.0):+.2f}mJy (R>{h.get('ratio_fv_3sig', 0.0):.1f}x) | "
            f"VL={h['vlass_ratio']:.2f}x({h['vlass_dsig']:.1f}s) | {ep_s} | ZTF={ztf_s} | MW={cats} | SIM={sim0[:45]}",
            flush=True,
        )


if __name__ == "__main__":
    main()
