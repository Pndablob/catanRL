"""One game as the page sees it: played against bots, or a real one entered for the solver."""
import copy
import json
import os
import time

import stats
from engine import *
from files import replace
from tracker import Problem, Tracker, check_board

HERE = os.path.dirname(os.path.abspath(__file__))
KINDS = {"human": "You", "search": "Agent, looks ahead", "agent": "Agent, fast",
         "heuristic": "Scripted bot", "random": "Random bot"}


class Session:
    def __init__(self, g, me, names, rec=None):
        self.g, self.me, self.names = g, me, names
        self.rec = rec or stats.Recorder(g)
        self.start = []                                  # moves made before this session, for the charts
        self.reset()

    def reset(self):
        self.hist = []                                   # (position, move) of every move
        self.mine = []                                   # which of those were real choices of yours
        self.last = None

    def forget_answers(self):
        self.ratings, self.values = {}, {}

    ratings, values = None, None

    def record(self, a, do=None):
        g = self.g
        before = g.copy(random.Random(0))                # its own luck, so looking never changes the game
        if self.ratings is None:
            self.forget_answers()
        self.rec.step(g, a, do)                          # may refuse the move, changing nothing here
        if before.actor == self.me and len(before.legal()) > 1:
            self.mine.append(len(self.hist))
        self.hist.append((before, a))
        self.last = {"player": before.actor, "action": a}

    def discards(self, cards):
        """The moves that discard all these cards ([wood, brick, sheep, wheat, ore])."""
        g, cards = self.g, [int(k) for k in cards]
        if g.phase != P_DISCARD:
            raise Problem("Nobody has to discard right now.")
        need = g.discard_left[g.actor]
        if len(cards) != 5 or min(cards) < 0 or sum(cards) != need:
            raise Problem(f"Choose exactly {need} card{'' if need == 1 else 's'} to discard.")
        return [A_DISCARD + r for r in range(5) for _ in range(cards[r])]

    # ---- what the page draws ----
    def json(self, g=None):
        live = g is None
        g = g or self.g
        me, n, over = self.me, g.n, g.phase == P_OVER
        solver = isinstance(self.g, Tracker)
        see = lambda p: me is None or p == me or (over and not solver)
        players = []
        for p in range(n):
            known = (g.hand[p] if see(p) else g.expected(p) if isinstance(g, Tracker)
                     else g.hand[p] if g.belief is None else g.belief[me][p])
            players.append({
                "name": self.names[p], "color": COLORS[p], "mine": p == me,
                "points": g.vp(p) if see(p) else g.public_vp(p), "public": g.public_vp(p),
                "total": sum(g.hand[p]), "hand": list(g.hand[p]) if see(p) else None, "known": [float(x) for x in known],
                "most": g.most(p) if isinstance(g, Tracker) else [math.ceil(x) for x in known],
                "devTotal": sum(g.dev[p]) + sum(g.dev_new[p]), "devReady": sum(g.dev[p]),
                "dev": g.dev[p] if see(p) else None, "devNew": g.dev_new[p] if see(p) else None,
                "knights": g.knights[p], "road": g.road_len[p], "pips": stats.pips(g, p),
                "left": [g.road_left[p], g.settle_left[p], g.city_left[p]],
                "longest": g.lr_holder == p, "army": g.la_holder == p, "rates": [g.rate(p, r) for r in range(5)]})
        yours = live and not over and (solver or g.actor == me)
        options = [] if not yours else g.options() if solver else g.legal()
        return {
            "n": n, "me": me, "target": g.target, "safe": g.safe_hand, "solver": solver, "ply": len(self.hist),
            "board": {"res": g.hex_res, "num": g.hex_num, "ports": g.port_types, "robber": g.robber},
            "nodes": [[o, l] for o, l in zip(g.node_owner, g.node_level)], "edges": g.edge_owner,
            "players": players, "bank": g.bank, "deck": len(g.deck), "turn": g.turn, "actor": g.actor,
            "phase": g.phase, "rolled": g.rolled, "devPlayed": g.dev_played, "dice": g.dice,
            "round": g.turns // n + 1, "over": over, "winner": g.winner, "options": options,
            "offer": g.offer, "accepted": g.accepted, "discard": g.discard_left, "free": g.free_roads,
            "trading": g.trading, "offers": len(g.offers_made), "maxOffers": MAX_OFFERS, "log": self.g.log if live else [], "last": self.last if live else None}

    def position(self, i, best=None):
        g, a = self.hist[i]
        out = self.json(g)
        out["marks"] = {"played": a, "best": best}
        return out

    # ---- advice ----
    def ready(self, advisor):
        """Hidden cards make advice pointless when there is no one to advise."""
        if self.me is None:
            raise Problem("There is nobody to advise in this game.")

    def hint(self, advisor, count=6):
        g = self.g
        if g.phase == P_OVER:
            return {"moves": [], "chance": float(g.winner == self.me), "ply": len(self.hist)}
        if g.actor != self.me or len(g.legal()) < 2:
            return {"moves": [], "chance": advisor.chance(g, self.me), "ply": len(self.hist)}
        moves = advisor.compare(g.copy(random.Random(0)), top=max(count, advisor.top))[:count]
        for m in moves:
            m["text"] = describe(g, m["id"])
        return {"moves": moves, "chance": moves[0]["chance"], "ply": len(self.hist)}

    def review(self, advisor, version, seconds=1.5):
        """Rate your moves, a few at a time so the page stays quick. Uses only what you could see."""
        if self.ratings is None:
            self.forget_answers()
        known, end = self.ratings.setdefault(version, {}), time.time() + seconds
        for i in reversed(self.mine):                    # newest first
            if i in known:
                continue
            if time.time() > end:
                break
            g, a = self.hist[i]
            moves = advisor.compare(g, must=a)
            best, you = moves[0], next(m for m in moves if m["id"] == a)
            known[i] = {"i": i, "turn": g.turns // g.n + 1, "kind": kind_of(g, a), "text": describe(g, a),
                        "chance": you["chance"], "policy": you["policy"], "best": describe(g, best["id"]),
                        "bestId": best["id"], "bestChance": best["chance"], "bestPolicy": best["policy"],
                        "same": best["id"] == a, "noise": (best["error"] ** 2 + you["error"] ** 2) ** 0.5,
                        "options": len(g.legal())}
        done = [known[i] for i in self.mine if i in known]
        return {"moves": done, "left": len(self.mine) - len(done)}

    def chances(self, policy, version):
        """For every player, (turn, win chance) at each of its real decisions, judged only from what
        that player could see. While you play, the others stay empty: theirs would give their cards away."""
        from model import win_estimate
        if self.ratings is None:
            self.forget_answers()
        g, n = self.g, self.g.n
        over = g.phase == P_OVER
        everyone = self.me is None or (over and not isinstance(g, Tracker))
        shown = range(n) if everyone else [self.me]
        known = self.values.setdefault(version, {})
        mine = set(self.mine)
        spots = [i for i, (h, _) in enumerate(self.hist) if h.actor in shown
                 and (i in mine or i in known or (h.actor != self.me and len(h.legal()) > 1))]
        todo = [i for i in spots if i not in known]
        for k in range(0, len(todo), 128):
            part = todo[k:k + 128]
            for i, v in zip(part, policy.evaluate([self.hist[i][0] for i in part])[1]):
                known[i] = float(win_estimate(v, n))
        out = [[] for _ in range(n)]
        for i in spots:
            h = self.hist[i][0]
            out[h.actor].append([h.turns / n, known[i]])
        if over:
            for p in shown:
                out[p].append([g.turns / n, float(g.winner == p)])
        elif g.actor in shown and len(g.legal()) > 1:
            out[g.actor].append([g.turns / n, float(win_estimate(policy.evaluate([g])[1][0], n))])
        return out

    def stats(self, advisor, version, name):
        g, rec = self.g, self.rec
        order = list(range(g.n))
        if self.me is not None:
            order = order[self.me:] + order[:self.me]
        now = [rec.measure(g, p) for p in order]
        usual = stats.load_usual(name) if name else None
        usual = usual if usual and usual["players"] == g.n else None
        over = g.phase == P_OVER
        solver = isinstance(g, Tracker)
        points = [list(x) for x in rec.points]
        if solver:                                       # don't show guesses about hidden cards
            for p in range(g.n):
                if p != self.me:
                    now[order.index(p)]["vp_cards"] = None
        out = {"names": [self.names[p] for p in order], "colors": [COLORS[p] for p in order],
               "points": [points[p] for p in order], "income": [rec.income[p] for p in order],
               "now": now, "rows": stats.ROWS, "percent": sorted(stats.PERCENT), "dice": rec.dice,
               "over": over, "human": self.me is not None, "usual": usual, "weights": name,
               "chance": [], "tips": []}
        if advisor:
            lines = self.chances(advisor.policy, version)
            out["chance"] = [lines[p] for p in order]
        if over and usual and self.me is not None:
            out["tips"] = stats.insights(now[0], usual)
        return out


def kind_of(g, a):
    """Groups decisions, to show where the win chance goes."""
    if g.phase in (P_SETUP_S, P_SETUP_R): return "Opening placement"
    if a < A_CITY: return "Settlements"
    if a < A_ROAD: return "Cities"
    if a < A_ROBBER: return "Roads"
    if a < A_ROLL or A_STEAL <= a < A_OFFER: return "Robber"
    if a == A_END: return "Ending the turn"
    if a == A_BUYDEV: return "Buying dev cards"
    if a == A_ROLL or A_KNIGHT <= a < A_BANK: return "Playing dev cards"
    if a < A_DISCARD: return "Bank trades"
    if a < A_STEAL: return "Discards"
    return "Player trades"


class Match(Session):
    """You or bots, against bots."""

    def __init__(self, n, seats, bots, source=None):
        me = next((i for i, s in enumerate(seats) if s["kind"] == "human"), None)
        names = []
        for s in seats:
            base = s["weights"].removesuffix(".pt") if s["kind"] in ("agent", "search") else KINDS[s["kind"]]
            names.append(base)
        for i, x in enumerate(list(names)):
            if names.count(x) > 1:
                names[i] = f"{x} ({COLORS[i]})"
        self.bots = bots
        if source is None:
            super().__init__(Game(n, log=True), me, names)
        else:                                            # carry on from a solver position
            from agent import redeal
            g = redeal(source.g, source.me, random.Random())
            g.log, g.limited, g.rng = list(source.g.log), True, random.Random()
            super().__init__(g, me, names, copy.deepcopy(source.rec))
            self.hist, self.mine, self.last = list(source.hist), list(source.mine), source.last
        self.forget_answers()

    def human(self, a):
        if self.g.phase == P_OVER or self.g.actor != self.me or a not in self.g.legal():
            raise Problem("That move is no longer available.")
        self.record(a)

    def discard(self, cards):
        if self.g.actor != self.me:
            raise Problem("That move is no longer available.")
        moves = self.discards(cards)
        if any(cards[r] > self.g.hand[self.me][r] for r in range(5)):
            raise Problem("You don't have those cards.")
        for a in moves:
            self.record(a)

    def bot(self):
        g = self.g
        if g.phase != P_OVER and g.actor != self.me:
            L = g.legal()
            self.record(L[0] if len(L) == 1 else self.bots[g.actor](g))


class Real(Session):
    """A game played somewhere else and entered by hand. Saved after every move."""
    FILE = os.path.join(HERE, "saves", "solver.json")

    def __init__(self, setup, events=()):
        n, me = int(setup["n"]), int(setup["me"])
        if n not in RULES or not 0 <= me < n:
            raise Problem("Choose the number of players and which seat is yours.")
        self.setup = {"n": n, "me": me, "board": check_board(setup["board"])}
        names = ["You" if p == me else "Opponent" if n == 2 else COLORS[p] for p in range(n)]
        super().__init__(Tracker(n, me, self.setup["board"]), me, names)
        self.forget_answers()
        self.events = []
        for e in events:
            self.apply(e)

    def apply(self, e):
        """Returns a question if something more must be known first, else None."""
        g = self.g
        if "action" in e:
            a = int(e["action"])
            if a not in g.options():
                raise Problem("That move isn't possible right now.")
            q = g.question(a)
            key = {"dice": "dice", "dev": "dev", "steal": "steal", "taken": "taken"}[q["need"]] if q else None
            if q and e.get(key) is None:
                return {**q, "action": a}
            extra = {key: e[key] if key == "taken" else int(e[key])} if q else {}
            trial = copy.deepcopy(g)                     # so a refused move leaves no trace
            trial.enter(a, **extra)
            self.record(a, lambda a: g.enter(a, **extra))
        elif "trade" in e:
            t = e["trade"]
            trial = copy.deepcopy(g)
            args = int(t["partner"]), [int(x) for x in t["give"]], [int(x) for x in t["get"]]
            trial.trade(*args)
            g.trade(*args)
            self.rec.traded(g.turn, args[0])
        elif "discard" in e:
            moves, trial = self.discards(e["discard"]), copy.deepcopy(g)
            for a in moves:                              # all of them, or none
                trial.enter(a)
            for a in moves:
                self.record(a, lambda a: g.enter(a))
        elif "refused" in e:
            g.offers_made.append(int(e["refused"]))
            g._say(f"Nobody took {COLORS[g.turn]}'s offer")
        elif "fix" in e:
            g.fix(int(e["fix"]), [int(x) for x in e["hand"]])
        elif "won" in e:
            g.declare(int(e["won"]))
        else:
            raise Problem("Unknown entry.")
        self.events.append(e)
        return None

    def undo(self):
        if not self.events:
            raise Problem("There is nothing to undo.")
        old = Real(self.setup, self.events[:-1])
        for store in (self.ratings, self.values):        # keep ratings of moves that still stand
            for version in store:
                store[version] = {i: x for i, x in store[version].items() if i < len(old.hist)}
        old.ratings, old.values = self.ratings, self.values
        return old

    def weigh(self, trade, advisor):
        """Your win chance as things stand, and if this trade happened."""
        after = copy.deepcopy(self.g)
        after.trade(int(trade["partner"]), [int(x) for x in trade["give"]], [int(x) for x in trade["get"]])
        if self.me not in (self.g.turn, int(trade["partner"])):
            raise Problem("You are not part of that trade.")
        return {"now": advisor.chance(self.g, self.me, 32), "after": advisor.chance(after, self.me, 32)}

    def save(self):
        os.makedirs(os.path.dirname(self.FILE), exist_ok=True)
        with open(self.FILE + ".tmp", "w") as f:
            json.dump({"setup": self.setup, "events": self.events}, f)
        replace(self.FILE + ".tmp", self.FILE, patience=2)

    @classmethod
    def load(cls):
        try:
            with open(cls.FILE) as f:
                d = json.load(f)
            return cls(d["setup"], d["events"])
        except (OSError, ValueError, KeyError, IndexError, Problem):
            return None

    def json(self, g=None):
        out = super().json(g)
        out["undo"] = len(self.events)
        return out
