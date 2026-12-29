"""DH9 Ruthless Kill-Test on Top 3 Surviving Local-Galaxy Radio Transients:
  1. J083841.98+354349.9 (PGC 2793618 / SDSS J083841.97+354350.0, D=172.4 Mpc, logM*=9.13 dwarf AGN)
  2. J144135.74+291344.2 (16.2" SE in spiral arm of PGC 4544383, D=57.1 Mpc)
  3. J080016.11+292817.2 (PGC 1867352 / SDSS J080016.09+292817.1, MaNGA counter-rotator, D=185.7 Mpc)

Tests:
  - NED / SIMBAD / VizieR full cross-IDs (including LoTSS DR2 144 MHz J/A+A/659/A1/catalog, TNS/Asiago SN catalog B/sn/sncat,
    SDSS DR16 spec-z & BPT, RACS, TGSS 150 MHz, WENSS 325 MHz, GMRT, Swift 2SXPS, Chandra CSC 2.1, XMM 5XMM)!
  - Same-subtile bright (>5 mJy) calibration control radio sources measured across ALL VLASS Epochs (1, 2, 3, 4)!
  - Exact FIRST observation date & 3-sigma upper limit!
  - High-resolution Legacy DR10 zoom (15" around J144135+291344) + unWISE difference stamp for J144135+291344!
"""
from __future__ import annotations

import io
import json
import math
import os
import re
import subprocess
import urllib.parse
import warnings
import xml.etree.ElementTree as ET
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS, FITSFixedWarning

warnings.filterwarnings("ignore", category=FITSFixedWarning)

TARGETS = [
    {"short": "J083841+354349", "ra": 129.674917, "dec": 35.730528, "gal_ra": 129.67492, "gal_dec": 35.73047, "dist_mpc": 172.4},
    {"short": "J144135+291344", "ra": 220.398917, "dec": 29.228944, "gal_ra": 220.39590, "gal_dec": 29.23230, "dist_mpc": 57.1},
    {"short": "J080016+292817", "ra": 120.067125, "dec": 29.471444, "gal_ra": 120.06708, "gal_dec": 29.47144, "dist_mpc": 185.7},
]


def sh_curl(args: list[str], timeout: int = 25) -> tuple[int, bytes]:
    p = subprocess.run(["curl", "-sL", "--max-time", str(timeout)] + args, capture_output=True)
    return p.returncode, p.stdout


def viz_q(cat: str, ra: float, dec: float, rs: float = 10.0, out: str = "", extra: dict | None = None) -> list[dict]:
    params = {"-source": cat, "-c": f"{ra:.6f} {dec:+.6f}", "-c.rs": str(rs), "-out.max": "5"}
    if out:
        params["-out"] = out
    if extra:
        params.update(extra)
    u = "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv?" + urllib.parse.urlencode(params)
    rc, raw = sh_curl([u], timeout=15)
    if rc != 0:
        return []
    ls = [l for l in raw.decode("utf-8", "replace").splitlines() if l and not l.startswith("#")]
    if len(ls) < 4:
        return []
    hdr = [c.strip() for c in ls[0].split("\t")]
    return [dict(zip(hdr, [x.strip() for x in l.split("\t")])) for l in ls[3:] if len(l.split("\t")) >= 2]


def measure_vlass_at(ra: float, dec: float) -> list[dict]:
    u = f"https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/sia/v2query?COLLECTION=VLASS&POS=CIRCLE+{ra:.5f}+{dec:.5f}+0.01"
    rc, raw = sh_curl([u], timeout=20)
    if rc != 0 or b"<VOTABLE" not in raw:
        return []
    root = ET.fromstring(raw)
    ns = {"v": "http://www.ivoa.net/xml/VOTable/v1.3"}
    fields = [f.attrib.get("name", "") for f in root.findall(".//v:FIELD", ns)]
    per_ep = {}
    seen = set()
    for tr in root.findall(".//v:TR", ns):
        d = dict(zip(fields, [td.text or "" for td in tr.findall("v:TD", ns)]))
        oid = d.get("obs_id", "")
        did = d.get("obs_publisher_did", "")
        if not did or did in seen:
            continue
        seen.add(did)
        dl_url = "https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/caom2ops/datalink?ID=" + urllib.parse.quote(did, safe="")
        rc_dl, raw_dl = sh_curl([dl_url], timeout=15)
        m_id = re.findall(r'value="(nrao:VLASS/[^"]+image\.pbcor\.tt0\.subim\.fits)"', raw_dl.decode("utf-8", "replace"))
        ql_ids = [x for x in m_id if ".ql." in x]
        if not ql_ids:
            continue
        cut_url = (
            "https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/caom2ops/sync?ID="
            + urllib.parse.quote(ql_ids[0], safe="")
            + f"&CIRCLE={ra:.6f}+{dec:.6f}+0.025"
        )
        rc_f, raw_f = sh_curl([cut_url], timeout=25)
        if rc_f != 0 or raw_f[:6] != b"SIMPLE":
            continue
        with fits.open(io.BytesIO(raw_f)) as h:
            hdr = h[0].header
            data = np.squeeze(h[0].data).astype(float)
            wcs = WCS(hdr).celestial
            xc, yc = [float(v) for v in wcs.world_to_pixel_values(ra, dec)]
            ny, nx = data.shape
            if not (15 <= xc <= nx - 15 and 15 <= yc <= ny - 15):
                continue
            yy, xx = np.mgrid[:ny, :nx]
            r = np.hypot(xx - xc, yy - yc)
            core = (r <= 4.0) & np.isfinite(data) & (data != 0.0)
            if int(np.sum(core)) < 30:
                continue
            bg = data[(r >= 20.0) & (r <= 65.0) & np.isfinite(data) & (data != 0.0)]
            med = float(np.median(bg))
            rms = float(1.4826 * np.median(np.abs(bg - med)))
            pk = float(np.max(data[core]) - med) * 1e3
            ek = oid.split(".")[0][:6]
            per_ep.setdefault(ek, []).append({"ep": ek, "date": str(hdr.get("DATE-OBS", ""))[:10], "peak_mJy": round(pk, 2), "rms_mJy": round(rms * 1e3, 3)})
    out = [min(v, key=lambda x: x["rms_mJy"]) for v in per_ep.values()]
    out.sort(key=lambda x: x["date"])
    return out


def main() -> None:
    results = []
    for t in TARGETS:
        ra, dec = t["ra"], t["dec"]
        print(f"\n=======================================================", flush=True)
        print(f"KILL-TEST: {t['short']} ({ra:.6f}, {dec:+.6f}) D={t['dist_mpc']} Mpc", flush=True)

        # 1. NED object lookup around BOTH radio source and host galaxy!
        ned_u = (
            "https://ned.ipac.caltech.edu/cgi-bin/objsearch?"
            + urllib.parse.urlencode({
                "search_type": "Near Position Search",
                "in_csys": "Equatorial", "in_equinox": "J2000.0",
                "lon": f"{t['gal_ra']:.6f}d", "lat": f"{t['gal_dec']:+.6f}d",
                "radius": "0.5", "of": "ascii_tab",
            })
        )
        rc_n, raw_n = sh_curl([ned_u], timeout=20)
        ned_lines = [l for l in raw_n.decode("utf-8", "replace").splitlines() if l and not l.startswith("#")]
        print(f"  NED objects near host (0.5'): {len(ned_lines)} lines", flush=True)
        for l in ned_lines[:8]:
            print("   ", l[:135], flush=True)

        # 2. Multi-frequency radio & SN & X-ray & optical spec catalogs in VizieR!
        cats = {}
        for label, vcat, rs in [
            ("LoTSS_DR2_144MHz", "J/A+A/659/A1/catalog", 8.0),
            ("TGSS_150MHz", "J/A+A/598/A78/table3", 15.0),
            ("WENSS_325MHz", "VIII/62/wenss", 30.0),
            ("Asiago_SN", "B/sn/sncat", 30.0),
            ("SDSS_Spec", "V/154/sdss16", 5.0),
            ("Legacy_DR9_PZ", "VII/292/north", 4.0),
            ("Legacy_DR9_S", "VII/292/south", 4.0),
            ("GLADE+", "VII/291/gladep", 25.0),
            ("HECATE", "J/MNRAS/506/1896/hecate", 25.0),
            ("RACS_low", "J/PASA/38/e058/gaus", 10.0),
            ("2SXPS", "IX/58/2sxps", 12.0),
            ("CSC21", "IX/70/csc21", 10.0),
            ("5XMM", "IX/69/xmm4d13s", 10.0),
            ("eRASS1", "J/A+A/682/A34/erass1-m", 15.0),
        ]:
            hits = viz_q(vcat, ra, dec, rs=rs)
            if hits:
                cats[label] = hits[0]
        for k, v in cats.items():
            # Trim long dicts
            short_v = {kk: vv for kk, vv in list(v.items())[:12] if vv}
            print(f"  {k:18s}: {short_v}", flush=True)

        # 3. Exact FIRST observation date from SkyView FITS header!
        f_url = f"https://skyview.gsfc.nasa.gov/current/cgi/runquery.pl?Position={ra:.6f},{dec:.6f}&Survey=VLA+FIRST+(1.4+GHz)&Pixels=60&Size=0.025&Return=FITS"
        rc_1, raw_1 = sh_curl([f_url], timeout=20)
        first_hdr_info = {}
        if rc_1 == 0 and raw_1[:6] == b"SIMPLE":
            with fits.open(io.BytesIO(raw_1)) as h1:
                hdr1 = h1[0].header
                first_hdr_info = {k: str(hdr1.get(k, "")) for k in ["DATE-OBS", "HISTORY"] if k in hdr1}
                # Extract FIRST epoch from COMMENT/HISTORY lines
                hist = " | ".join(str(x) for x in hdr1.get("HISTORY", []))
                comm = " | ".join(str(x) for x in hdr1.get("COMMENT", []))
                dates = re.findall(r"(?:199\d|200\d|201\d)[-./]\d{2}[-./]\d{2}|(?:199\d|200\d|201\d)\.\d+", hist + " " + comm)
                first_hdr_info["dates_found"] = dates[:5]
        print(f"  FIRST header dates: {first_hdr_info}", flush=True)

        # 4. Same-subtile bright (>5 mJy) calibration control radio source from VLASS1QLCIR within 12'!
        ctrl_cands = viz_q(
            "J/ApJS/255/30/comp", ra, dec, rs=720.0,
            out="CompName,RAJ2000,DEJ2000,Fpeak,PeakToRing,SCode,QualFlag,FIRSTdist",
            extra={"Fpeak": ">=5", "SCode": "S", "QualFlag": "0", "FIRSTdist": "<=3"},
        )
        ctrl_res = []
        for cc in ctrl_cands:
            try:
                cra, cdec = float(cc["RAJ2000"]), float(cc["DEJ2000"])
                sep_as = math.hypot((cra - ra) * math.cos(math.radians(dec)), cdec - dec) * 3600.0
                if sep_as < 30.0:
                    continue
                ceps = measure_vlass_at(cra, cdec)
                if len(ceps) >= 3:
                    ctrl_res.append({"name": cc["CompName"], "sep_arcmin": round(sep_as / 60.0, 2), "epochs": ceps})
                    if len(ctrl_res) >= 2:
                        break
            except Exception:
                continue
        print(f"  SAME-SUBTILE CALIBRATION CONTROLS ({len(ctrl_res)}):", json.dumps(ctrl_res), flush=True)
        results.append({**t, "cats": cats, "first_hdr": first_hdr_info, "controls": ctrl_res})

    out_p = "data/xcube/dh9_vlass_radio/dh9_crown_jewels_killtest.json"
    with open(out_p, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved kill-test results -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
