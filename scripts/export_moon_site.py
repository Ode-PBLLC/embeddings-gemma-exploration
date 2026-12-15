"""Export the Moon set as static data for a server-less copy of the page (e.g. danham.me/r/moon).

    uv run python scripts/export_moon_site.py --out ../../danhammer/danhammer-site/r/moon [--server http://localhost:8000]

Writes, under --out:
  data/items.json       the tiles, trimmed to the fields the page reads
  data/points.bin       layout (float32 xyz) + colours (uint8 rgb), as built
  data/meta.json        the globe block only
  data/globe_atlas.jpg  the whole-Moon picture
  data/neighbors.json   every tile's nearest tiles (what a click on a tile shows), from the stored vectors
  data/searches.json    the preset searches, answered with EmbeddingGemma 2
  data/impacts.json     the landings timeline, copied from the bundle (scripts/fetch_moon_impacts.py)
  thumbs/*.jpg          one picture per tile

A static host cannot run the model, so free-text search is replaced by PRESETS, answered here. With
--server they are asked of a running gallery (scripts/serve.sh, which serves the Moon at /moon/);
without it the model is loaded in-process. The front end itself (HTML, CSS, JS) lives in the site's
repo and is not written here.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import urllib.request
from pathlib import Path

import numpy as np

from gallery.app import load_searcher
from gallery.schema import ROOT
from gallery.search import gemma_embed_fn

PRESETS = [
    "craters", "mountain ranges", "crater chains", "rilles and valleys", "dark lava plains",
    "Sea of Tranquility", "Tycho", "Copernicus", "south pole", "heavily cratered terrain", "bright ray craters",
]
ITEM_FIELDS = ("title", "creator", "summary", "source_url", "color", "tile")


def compact(result: dict) -> dict:
    """The parts of a search/similar result the page uses."""
    return {
        "position": [round(x, 5) for x in result["position"]],
        "neighbors": [[n["index"], round(n["similarity"], 4)] for n in result["neighbors"]],
        "weak": result["weak"],
    }


def ask_server(server: str, query: str) -> dict:
    req = urllib.request.Request(f"{server.rstrip('/')}/moon/search", data=json.dumps({"query": query}).encode(),
                                 headers={"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--server", help="a running gallery to ask the preset searches of, e.g. http://localhost:8000")
    ap.add_argument("--set", default="moon", help="dataset name: data_<set>/ + web_<set>/")
    args = ap.parse_args()

    data, assets = ROOT / f"data_{args.set}", ROOT / f"web_{args.set}"
    out_data, out_thumbs = args.out / "data", args.out / "thumbs"
    out_data.mkdir(parents=True, exist_ok=True)
    out_thumbs.mkdir(parents=True, exist_ok=True)

    def no_model(_: str) -> np.ndarray:
        raise RuntimeError("the model is only loaded for the preset searches")

    embed = None if args.server else gemma_embed_fn()
    searcher = load_searcher(data, assets, data / "retrieval.json", embed or no_model)

    items = json.loads((assets / "data" / "items.json").read_text())
    slim = []
    for it in items:
        src = assets / it["thumb"]
        shutil.copyfile(src, out_thumbs / src.name)
        slim.append({k: it[k] for k in ITEM_FIELDS} | {"thumb": f"thumbs/{src.name}"})
    (out_data / "items.json").write_text(json.dumps(slim, ensure_ascii=False, separators=(",", ":")))

    meta = json.loads((assets / "data" / "meta.json").read_text())
    atlas = assets / meta["globe"]["atlas"]
    shutil.copyfile(atlas, out_data / atlas.name)
    shutil.copyfile(assets / "data" / "points.bin", out_data / "points.bin")
    impacts = assets / "data" / "impacts.json"
    if impacts.is_file():
        shutil.copyfile(impacts, out_data / "impacts.json")
    else:
        print(f"no {impacts} (run scripts/fetch_moon_impacts.py): the static copy's timeline will be empty", file=sys.stderr)
    (out_data / "meta.json").write_text(json.dumps({"n": len(items), "globe": meta["globe"]}, indent=1))

    neighbors = [compact(searcher.similar(i)) for i in range(len(items))]
    (out_data / "neighbors.json").write_text(json.dumps(neighbors, separators=(",", ":")))

    searches = []
    for q in PRESETS:
        r = ask_server(args.server, q) if args.server else searcher.search(q)
        searches.append({"query": q} | compact(r))
        print(f"{q!r:30} top {r['neighbors'][0]['similarity']:.3f}{'  (weak)' if r['weak'] else ''}", file=sys.stderr)
    (out_data / "searches.json").write_text(json.dumps(searches, ensure_ascii=False, separators=(",", ":")))

    print(f"wrote {len(items)} tiles, {len(searches)} searches to {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
