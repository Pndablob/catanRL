"""Play against the agent, watch agents play, follow a real game with the solver, and
train, all in your browser.

    python gui.py            # opens http://127.0.0.1:8766

Runs only on this computer.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import engine
from bots import heuristic_action, random_action
from engine import *
from files import replace
from session import HERE, KINDS, Match, Problem, Real

try:
    import model
    from agent import Agent
except ImportError:                                      # no PyTorch: the scripted bot still works
    model = None

WEIGHTS = os.path.join(HERE, "weights")
NO_TORCH = "Agents need PyTorch, which isn't installed. Get it from pytorch.org and restart gui.py."


# ------------------------------------------------------------------- weights
class Nets:
    """Loads weights once, and again whenever training has saved a newer version."""

    def __init__(self, device):
        self.device, self.info, self.loaded = device, {}, {}

    def files(self):
        if not os.path.isdir(WEIGHTS):
            return []
        names = [f for f in os.listdir(WEIGHTS) if f.endswith(".pt")]
        return sorted(names, key=lambda f: -os.path.getmtime(os.path.join(WEIGHTS, f)))

    def version(self, name):
        return f"{name}@{os.path.getmtime(os.path.join(WEIGHTS, name))}"

    def about(self, name):
        key = self.version(name)
        if key not in self.info:
            try:
                ck = model.load_checkpoint(name)
                self.info[key] = {"name": name, "players": ck["players"], "steps": ck["steps"], "dim": ck["cfg"]["dim"]}
            except Exception:                            # not one of ours, or from an older version
                self.info[key] = None
        return self.info[key]

    def list(self):
        return [x for f in self.files() if (x := self.about(f))] if model else []

    def policy(self, name, n):
        if model is None:
            raise Problem(NO_TORCH)
        if not name:
            raise Problem(f"There are no weights for {n} players yet. Train some first.")
        if name not in self.files():
            raise Problem(f"Can't find the weights file {name}.")
        info = self.about(name)
        if info is None:
            raise Problem(f"{name} can't be used with this version.")
        if info["players"] != n:
            raise Problem(f"{name[:-3]} was trained for {info['players']} players, not {n}.")
        key = self.version(name)
        if key not in self.loaded:
            self.loaded = {k: v for k, v in list(self.loaded.items())[-5:]}
            self.loaded[key] = model.NetPolicy(name, self.device)
        return self.loaded[key]

    def agent(self, name, n, **how):
        return Agent(self.policy(name, n), **how)


# ------------------------------------------------------------------ training
class Trainer:
    LOG = os.path.join(WEIGHTS, "training", "last_run.txt")
    STOP = os.path.join(WEIGHTS, "training", "stop")

    def __init__(self, nets):
        self.nets = nets
        self.proc, self.info, self.t0, self.t1, self.stopping = None, None, 0, 0, False
        self.gpu = "missing" if model is None else model.torch.cuda.get_device_name(0) \
            if model.torch.cuda.is_available() else "none"

    def running(self):
        return self.proc is not None and self.proc.poll() is None

    def start(self, o):
        if self.running():
            raise Problem("Training is already running.")
        if self.gpu in ("none", "missing"):
            raise Problem("Training needs a GPU that PyTorch can see. Install its CUDA build from pytorch.org.")
        n, out = int(o["players"]), str(o["out"]).strip().removesuffix(".pt")
        if n not in RULES:
            raise Problem("Choose 2 or 4 players.")
        if not re.fullmatch(r"\w[\w -]*", out):
            raise Problem("Use only letters, numbers, spaces, - and _ in the name.")
        resume = o.get("resume") or None
        for f in [resume, *o.get("opponents", [])] + ([o["benchmark"]] if o["benchmark"] not in ("heuristic", "random") else []):
            if f and (f not in self.nets.files() or (self.nets.about(f) or {}).get("players") != n):
                raise Problem(f"{f} is not a weights file for {n} players.")
        if out + ".pt" in self.nets.files() and out + ".pt" != resume and not o.get("overwrite"):
            return {"exists": out}
        try:
            amount, lr = float(o["amount"]), float(o["lr"])
            envs, workers, epochs = int(o.get("envs") or 512), int(o.get("workers") or 0), int(o.get("epochs") or 3)
        except ValueError:
            raise Problem("Check the numbers.")
        if not (amount > 0 and 0 < lr < 1 and 2 <= envs <= 16384 and 0 <= workers <= 256 and 1 <= epochs <= 10):
            raise Problem("Check how long to train, the learning rate, learning passes, games at once and CPU processes.")
        minutes = o["unit"] != "decisions"
        cmd = [sys.executable, "-u", "train.py", "--gui", "--stop-file", self.STOP, "--players", str(n), "--out", out,
               "--benchmark", o["benchmark"], "--lr", str(lr), "--envs", str(envs), "--workers", str(workers), "--epochs", str(epochs)]
        cmd += ["--minutes", str(amount)] if minutes else ["--more", str(amount * 1e6)]
        if minutes:
            cmd += ["--eval-minutes", str(min(5, max(0.5, amount / 40)))]
        if o.get("overwrite"):
            cmd.append("--fresh")
        if o.get("opponents"):
            cmd += ["--opponents", *o["opponents"]]
        if resume:
            cmd += ["--resume", resume]
        elif str(o.get("size")) in ("64", "128", "192", "256", "320"):
            cmd += ["--dim", str(o["size"])]
        if o.get("copies"):
            cmd += ["--milestone-every", "250"]
        os.makedirs(os.path.dirname(self.LOG), exist_ok=True)
        if os.path.exists(self.STOP):
            os.remove(self.STOP)
        # its own process group, so Ctrl+C on the GUI does not cut a save short
        group = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt"
                 else {"start_new_session": True})
        with open(self.LOG, "w") as log:
            self.proc = subprocess.Popen(cmd, cwd=HERE, stdout=log, stderr=log, **group)
        against = {"heuristic": "the scripted bot", "random": "the random bot"}.get(o["benchmark"], o["benchmark"][:-3])
        self.info = {"out": out, "players": n, "amount": amount, "unit": "minutes" if minutes else "decisions", "against": against}
        self.t0, self.t1, self.stopping = time.time(), 0, False
        return self.status()

    def stop(self):
        """Ask the trainer to save and finish after the current round of games."""
        if self.running():
            open(self.STOP, "w").close()
            self.stopping = True
        return self.status()

    def status(self):
        running = self.running()
        if not running and self.proc is not None and not self.t1:
            self.t1 = time.time()
        failed = not running and self.proc is not None and self.proc.returncode != 0
        text, rows = "", []
        if self.info and os.path.exists(self.LOG):
            with open(self.LOG, errors="replace") as f:
                for line in f:
                    if line.startswith("@{"):
                        try:
                            rows.append(json.loads(line[1:]))
                        except ValueError:               # still being written
                            pass
                    else:
                        text += line
        if failed and self.proc.returncode in (-9, 137):
            text += "\nThe system stopped it, most likely for lack of memory. Try fewer games at once."
        scores = [r for r in rows if "score" in r]
        speeds = [r for r in rows if "speed" in r]
        return {"running": running, "stopping": running and self.stopping, "failed": failed,
                "elapsed": ((self.t1 or time.time()) - self.t0) / 60 if self.info else 0, "info": self.info,
                "scores": scores, "now": speeds[-1] if speeds else None, "log": text[-6000:], "gpu": self.gpu,
                "first": rows[0]["steps"] if rows else 0, "cores": os.cpu_count()}


class Measurer:
    """Runs stats.py in the background to learn how an agent usually plays."""

    def __init__(self):
        self.proc, self.name, self.text = None, None, ""

    def start(self, name):
        if self.proc and self.proc.poll() is None:
            raise Problem("Already measuring. This takes a few minutes.")
        self.name = name
        self.proc = subprocess.Popen([sys.executable, "stats.py", name], cwd=HERE, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, text=True)

    def status(self):
        if self.proc is None:
            return {"running": False, "error": ""}
        if self.proc.poll() is None:
            return {"running": True, "error": "", "name": self.name}
        if self.proc.stdout:
            self.text = self.proc.stdout.read().strip()
            self.proc.stdout.close()
            self.proc.stdout = None
        return {"running": False, "name": self.name,
                "error": (self.text.splitlines() or ["It stopped unexpectedly."])[-1] if self.proc.returncode else ""}


# -------------------------------------------------------------------- server
def static():
    keys = [k for k in dir(engine) if re.match(r"(A|P)_[A-Z]", k)]
    return {**{k: getattr(engine, k) for k in keys}, "HEX": HEX_XY, "NODE": NODE_XY, "HEX_NODES": HEX_NODES,
            "EDGES": EDGES, "PORTS": PORT_EDGES, "SWAPS": SWAPS, "PAIRS": PLENTY_PAIRS, "OFFERS": OFFERS,
            "PIPS": PIPS, "RES": RES, "DEV": DEV, "COLORS": COLORS, "KINDS": KINDS, "torch": model is not None}


class App:
    def __init__(self, device):
        self.lock = threading.Lock()
        self.nets = Nets(device)
        self.trainer, self.measurer = Trainer(self.nets), Measurer()
        self.play, self.solve = None, Real.load()

    def new_match(self, o):
        n, seats = int(o["players"]), o["seats"]
        if n not in RULES or len(seats) != n or any(s["kind"] not in KINDS for s in seats):
            raise Problem("Choose who plays each seat.")
        if sum(s["kind"] == "human" for s in seats) > 1:
            raise Problem("Only one seat can be you.")
        source = None
        if o.get("continue"):
            source = self.solve
            if source is None or source.g.phase == P_OVER or source.g.n != n:
                raise Problem("There is no unfinished solver game to continue.")
        bots = []
        for s in seats:
            kind = s["kind"]
            if kind in ("agent", "search"):
                self.nets.policy(s["weights"], n)        # complains now rather than mid-game
                name = s["weights"]
                bots.append(lambda g, name=name, kind=kind: (
                    self.nets.agent(name, n) if kind == "search" else self.nets.policy(name, n)).act([g])[0])
            else:
                bots.append({"heuristic": heuristic_action, "random": random_action}.get(kind))
        self.play = Match(n, seats, bots, source)

    def call(self, path, o):
        path = path.removeprefix("/api/")
        if path == "static": return static()
        if path == "weights": return {"weights": self.nets.list()}
        if path == "train": return self.trainer.status()
        if path == "train/start": return self.trainer.start(o)
        if path == "train/stop": return self.trainer.stop()
        if path == "measure": return self.measurer.status()
        if path == "measure/start":
            self.measurer.start(o["weights"])
            return self.measurer.status()
        tab, _, what = path.partition("/")
        if tab not in ("play", "solve"):
            raise Problem("Unknown request.")
        with self.lock:                                  # one game action at a time
            if path == "play/new":
                self.new_match(o)
                return self.play.json()
            if path == "solve/new":
                self.solve = Real(o)
                self.solve.save()
                return self.solve.json()
            if path == "solve/close":
                self.solve = None
                if os.path.exists(Real.FILE):
                    replace(Real.FILE, Real.FILE + ".old", patience=2)
                return {"none": True}
            s = self.play if tab == "play" else self.solve
            if s is None:
                return {"none": True}
            if what == "state":
                return s.json()
            if what == "position":
                if not 0 <= int(o["i"]) < len(s.hist):
                    raise Problem("That move is gone.")
                return s.position(int(o["i"]), o.get("best"))
            if what in ("move", "discard", "bot", "event", "undo") and int(o["ply"]) != (len(s.hist) if tab == "play" else len(s.events)):
                return s.json()                          # a click that came too late
            if path == "play/move":
                s.human(int(o["action"]))
                return s.json()
            if path == "play/discard":
                s.discard(o["cards"])
                return s.json()
            if path == "play/bot":
                s.bot()
                return s.json()
            if path == "solve/event":
                question = s.apply(o["event"])
                if question:
                    return {"question": question}
                s.save()
                return s.json()
            if path == "solve/undo":
                self.solve = s.undo()
                self.solve.save()
                return self.solve.json()
            name, n = o.get("weights") or "", s.g.n
            if what == "stats":
                usable = bool(model and name)
                return s.stats(self.nets.agent(name, n) if usable else None,
                               self.nets.version(name) if usable else "", name.removesuffix(".pt"))
            s.ready(None)
            advisor = self.nets.agent(name, n, top=6, samples=16)
            if what == "hint": return s.hint(advisor)
            if what == "review": return s.review(advisor, self.nets.version(name))
            if path == "solve/weigh": return s.weigh(o["trade"], advisor)
            raise Problem("Unknown request.")


def handler(app, port):
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
    origins = {f"http://{h}" for h in hosts}

    class Handler(BaseHTTPRequestHandler):
        def send(self, code, body, kind):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.headers.get("Host") not in hosts or self.path != "/":
                return self.send(404, b"Not found", "text/plain")
            with open(os.path.join(HERE, "gui.html"), "rb") as f:
                self.send(200, f.read(), "text/html; charset=utf-8")

        def do_POST(self):
            # only this page may talk to the server, not other sites open in the browser
            if self.headers.get("Host") not in hosts or self.headers.get("Origin", next(iter(origins))) not in origins:
                return self.send(403, b"{}", "application/json")
            try:
                body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                out, code = app.call(self.path, json.loads(body or b"{}")), 200
            except Problem as e:
                out, code = {"error": str(e)}, 400
            except Exception as e:                       # show the details in the terminal
                import traceback
                traceback.print_exc()
                out, code = {"error": f"Something went wrong ({type(e).__name__}). Details are in the terminal."}, 500
            try:
                self.send(code, json.dumps(out).encode(), "application/json")
            except (BrokenPipeError, ConnectionResetError):
                pass

        def log_message(self, *a):
            pass

    return Handler


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--device", default="auto", help="what the agents think on: auto, cuda or cpu")
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    app = App(model.pick_device(a.device) if model else None)
    server = ThreadingHTTPServer(("127.0.0.1", a.port), handler(app, a.port))
    url = f"http://127.0.0.1:{a.port}"
    print(f"Catan agent: {url}   (Ctrl+C to quit)", flush=True)
    if not a.no_browser:
        threading.Timer(0.5, webbrowser.open, [url]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        if app.trainer.running():
            print("Asking training to save and stop...")
            app.trainer.stop()
            app.trainer.proc.wait()


if __name__ == "__main__":
    main()
