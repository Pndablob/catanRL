"""Build the browser version, ready for GitHub Pages.

    python build_site.py                                   # every agent in weights/, into docs/
    python build_site.py catan2p catan4p                   # only these
    python build_site.py --out ../pndablob.github.io/games/catan --home /games/
    python -m http.server -d docs                          # try it at http://localhost:8000

The first agent listed for 2 and for 4 players is the site's default. Training stays on your
computer; everything else runs in the visitor's browser.
"""
import argparse
import hashlib
import html
import json
import os
import shutil

import numpy as np

import engine
import gui
import stats
from engine import *
from model import NUM_GLOBAL_ACTIONS, CatanNet, load_checkpoint

HERE = os.path.dirname(os.path.abspath(__file__))
DOCS = os.path.join(HERE, "docs")
CODE = ["engine.js", "worker.js", "net.js", "net.c", "net.wasm", "net-relaxed.wasm", "build_wasm.sh"]


def write_net(ck, path):
    """The weights in half precision, one after another in the order net.c reads them."""
    want = list(CatanNet(**ck["cfg"]).state_dict())
    if list(ck["model"]) != want or ck["cfg"]["dim"] % 8:
        raise SystemExit("These weights don't have the layout the site expects.")
    parts = [ck["model"][k].float().numpy() for k in want]
    if max(abs(p).max() for p in parts) > 60000 or not all(np.isfinite(p).all() for p in parts):
        raise SystemExit("These weights hold numbers that don't fit in half precision.")
    with open(path, "wb") as f:
        for p in parts:
            f.write(p.astype("<f2").tobytes())
    return [list(p.shape) for p in parts]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("weights", nargs="*", help="agents to include")
    ap.add_argument("--out", default=DOCS, help="folder to build into (default: docs)")
    ap.add_argument("--home", help="address of the page that lists your games")
    a = ap.parse_args()
    folder = os.path.join(a.out, "weights")
    os.makedirs(folder, exist_ok=True)
    names = a.weights or [w["name"] for w in gui.Nets("cpu").list()]
    nets = [(os.path.basename(n).removesuffix(".pt"), load_checkpoint(n)) for n in names]
    for f in os.listdir(folder):
        if f.endswith(".bin"):
            os.remove(os.path.join(folder, f))
    listed = []
    for name, ck in nets:
        file = f"weights/{name.replace(' ', '_')}.bin"
        shapes = write_net(ck, os.path.join(a.out, file))
        listed.append({"name": name, "players": ck["players"], "steps": ck["steps"], **ck["cfg"], "file": file, "shapes": shapes})
        print(f"{name}: {ck['players']} players, width {ck['cfg']['dim']}, {os.path.getsize(os.path.join(a.out, file)) / 1e6:.1f} MB")
    for n in RULES:
        if not any(w["players"] == n for w in listed):
            print(f"Note: no agent for {n} players, so that mode will only have the scripted bot.")

    board = {k: getattr(engine, k) for k in ("HEX_NODES", "EDGES", "NODE_EDGES", "NODE_NBRS", "NODE_HEXES", "HEX_NBRS", "EDGE_HEXES")}
    data = {"board": {**board, "PORTS": PORT_EDGES}, "page": {**gui.static(), "torch": True}, "kinds": gui.KINDS,
            "rows": stats.ROWS, "percent": sorted(stats.PERCENT), "advice": stats.ADVICE, "weights": listed,
            "usual": {name: u for name, _ in nets if (u := stats.load_usual(name))}}
    assert NUM_GLOBAL_ACTIONS == NUM_ACTIONS - A_ROLL
    with open(os.path.join(a.out, "data.json"), "w") as f:
        json.dump(data, f, separators=(",", ":"))
    for name in [w["name"] for w in listed if w["name"] not in data["usual"]]:
        print(f"Note: run `python stats.py {name}` first if you want the agent's averages and tips on the site.")

    if os.path.abspath(a.out) != DOCS:
        for f in CODE:
            shutil.copyfile(os.path.join(DOCS, f), os.path.join(a.out, f))
    with open(os.path.join(HERE, "gui.html"), encoding="utf-8") as f:
        page = f.read()
    if a.home:
        page = page.replace("<header>\n", f'<header>\n  <a class="home" href="{html.escape(a.home)}">All games</a>\n', 1)
    # a new version number makes browsers fetch changed files instead of cached ones
    h = hashlib.sha256(page.encode())
    for f in sorted(CODE + ["data.json"] + [w["file"] for w in listed]):
        with open(os.path.join(a.out, f), "rb") as x:
            h.update(x.read())
    tag = f'<script>const SITE={{version:"{h.hexdigest()[:10]}"}};</script>\n'
    with open(os.path.join(a.out, "index.html"), "w", encoding="utf-8") as f:
        f.write(page.replace("<script>", tag + "<script>", 1))
    open(os.path.join(a.out, ".nojekyll"), "w").close()      # serve the files exactly as they are
    print(f"Built {os.path.relpath(a.out)}. Commit and push it to update the site.")


if __name__ == "__main__":
    main()
