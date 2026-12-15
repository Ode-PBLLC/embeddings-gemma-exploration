"""Fetch the Moon's recorded landing and impact sites from MoonSnag's Mission Watch, for the impacts timeline.

    uv run python scripts/fetch_moon_impacts.py [--out web_moon/data/impacts.json]

scripts/rebuild.sh moon runs this after building the Moon bundle; the page serves it at /moon/data/,
and scripts/export_moon_site.py copies it into a static copy of the page.
The GitHub Pages site takes it from static/moon_impacts.json (scripts/build_static.py copies it in):
run this with --out static/moon_impacts.json and commit the result to pick up new landings there.

Reads the table on https://moonsnag.com/landing-sites (mission, date, site, coordinates, outcome; each
coordinate links to its source) and writes it as JSON, oldest first. Some crashes have no date in that
table; they take it from the mission's last event on https://moonsnag.com/timeline other than its launch
or orbit insertion (e.g. "contact lost"), or else from a dated site at the same coordinates (a rover lost
with its lander). Planned sites, rows still without a date or coordinates, and outcomes other than a
landing or a crash are left out. Each site then gets its mission's facts from its MoonSnag page
(operator, country, type, and launch, landing and end times in UTC), shown when the site is clicked; a page that cannot be read only leaves those out. MoonSnag sends no
CORS headers, so the page cannot read the site itself: re-run this to pick up new landings.
"""
from __future__ import annotations

import argparse
import html
import json
import re
import sys
import time
import urllib.request
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path

from gallery.schema import ROOT

SOURCE = "https://moonsnag.com/landing-sites"
TIMELINE = "https://moonsnag.com/timeline"
COORD = re.compile(r"([\d.]+)°([NS])\s+([\d.]+)°([EW])")
COUNTRIES = {"SU": "Soviet Union", "RU": "Russia", "US": "United States", "CN": "China", "IN": "India",
             "JP": "Japan", "IL": "Israel", "KR": "South Korea", "EU": "Europe", "AE": "United Arab Emirates"}
FACTS = {"Operator": "operator", "Country": "country_code", "Type": "type", "Launch": "launch",
         "Landing": "landing", "End": "end"}


class Table(HTMLParser):
    """Rows of the page's one <table>: each cell's text, plus the first link in each cell."""

    def __init__(self):
        super().__init__()
        self.rows, self.row, self.cell, self.href, self.depth = [], None, None, None, 0

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            self.depth += 1
        elif self.depth and tag == "tr":
            self.row = []
        elif self.row is not None and tag == "td":
            self.cell, self.href = [], None
        elif self.cell is not None and tag == "a" and self.href is None:
            self.href = dict(attrs).get("href")

    def handle_endtag(self, tag):
        if tag == "table":
            self.depth -= 1
        elif tag == "td" and self.cell is not None:
            self.row.append((html.unescape("".join(self.cell)).strip(), self.href))
            self.cell = None
        elif tag == "tr" and self.row is not None:
            if self.row:
                self.rows.append(self.row)
            self.row = None

    def handle_data(self, data):
        if self.cell is not None:
            self.cell.append(data)


def fetch(url: str) -> str:
    req = urllib.request.Request(url, headers={"user-agent": "danham.me moon page (build-time fetch)"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read().decode("utf-8")


def last_events(page: str) -> dict[str, str]:
    """Mission path (/missions/...) -> date of its latest timeline event that is not a launch or an orbit insertion."""
    out = {}
    for li in re.findall(r"<li class=\"grid.*?</li>", page, flags=re.S):
        href = re.search(r'href="(/missions/[^"]+)"', li)
        date = re.search(r"(\d{4}-\d{2}-\d{2}) \d{2}:\d{2} UTC", li)
        text = html.unescape(re.sub(r"<[^>]+>", " ", li)).lower()
        if not href or not date or ">launch<" in li or "orbit insertion" in text:
            continue
        out[href[1]] = max(out.get(href[1], ""), date[1])
    return out


def facts(page: str) -> dict:
    """A mission page's Facts list: operator, country, type, launch, landing, end."""
    out = {}
    for dt, dd in re.findall(r"<dt[^>]*>(.*?)</dt>\s*<dd[^>]*>(.*?)</dd>", page, flags=re.S):
        key = FACTS.get(html.unescape(re.sub(r"<[^>]+>", "", dt)).strip())
        val = html.unescape(re.sub(r"<[^>]+>", "", dd)).strip()
        if key and val and val != "—":
            out[key] = val
    if out.get("country_code"):
        out["country"] = COUNTRIES.get(out["country_code"], out["country_code"])
    return out


def kind(outcome: str) -> str | None:
    o = outcome.lower()
    if "planned" in o:
        return None
    if "crash" in o or "hard" in o or "impact" in o:
        return "crash"
    if "landing" in o:
        return "landed"
    return None   # planned, or anything not yet on the surface


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "web_moon" / "data" / "impacts.json")
    args = ap.parse_args()

    t = Table()
    t.feed(fetch(SOURCE))
    events = last_events(fetch(TIMELINE))

    rows, skipped = [], []
    for row in t.rows:
        if len(row) < 5:
            continue
        (mission, mhref), (date, _), (site, _), (coords, chref), (outcome, _) = row[:5]
        m, k = COORD.search(coords), kind(outcome)
        if not m or not k:
            skipped.append(f"{mission} ({outcome or 'no outcome'})")
            continue
        lat = float(m[1]) * (1 if m[2] == "N" else -1)
        lon = float(m[3]) * (1 if m[4] == "E" else -1)
        rows.append({
            "mission": mission, "date": date if re.fullmatch(r"\d{4}-\d{2}-\d{2}", date) else None,
            "site": site, "lat": lat, "lon": lon, "outcome": outcome, "kind": k,
            "url": f"https://moonsnag.com{mhref}" if mhref and mhref.startswith("/") else mhref,
            "coord_source": chref, "_path": mhref,
        })
    # undated: the mission's last timeline event, then (once those are in) a dated site at the same spot
    for r in rows:
        if r["date"] is None and events.get(r["_path"]):
            r["date"], r["date_note"] = events[r["_path"]], "date from the MoonSnag timeline"
    for r in rows:
        if r["date"] is None:
            twin = next((o for o in rows if o["date"] and (o["lat"], o["lon"]) == (r["lat"], r["lon"])), None)
            if twin:
                r["date"], r["date_note"] = twin["date"], f"date of {twin['mission']}, at the same site"
    sites = []
    for r in rows:
        del r["_path"]
        if r["date"]:
            sites.append(r)
        else:
            skipped.append(f"{r['mission']} (no date)")
    if not sites:
        print(f"no sites parsed from {SOURCE}; has the page changed?", file=sys.stderr)
        return 1
    missing = []
    for s in sites:   # each mission's own page, politely, one at a time
        if not (s["url"] or "").startswith("https://moonsnag.com/missions/"):
            continue
        try:
            s.update(facts(fetch(s["url"])))
        except OSError as e:
            missing.append(f"{s['mission']} ({e})")
        time.sleep(0.3)
    sites.sort(key=lambda s: s["date"])
    out = {
        "source": SOURCE,
        "credit": "Landing sites: MoonSnag Mission Watch",
        "fetched": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "sites": sites,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(f"wrote {len(sites)} sites ({sum(s['kind'] == 'crash' for s in sites)} crashes), "
          f"{sites[0]['date']} to {sites[-1]['date']}; skipped {len(skipped)}: {', '.join(skipped) or 'none'}",
          file=sys.stderr)
    if missing:
        print(f"no mission facts for {len(missing)}: {', '.join(missing)}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
