"""Game statistics for the Stats panel.

    python stats.py catan2p              # measure how an agent usually plays
    python stats.py catan4p --games 200

Results are kept in weights/usual.json. The same measurement finds which statistics went
with winning in the agent's own games; only those are used for tips.
"""
import argparse
import json
import os
import random

import numpy as np

from engine import *
from files import replace

HERE = os.path.dirname(os.path.abspath(__file__))
USUAL = os.path.join(HERE, "weights", "usual.json")

# key, label, decimals
ROWS = [
    ("Opening", [
        ("open_pips", "Pips on the first two spots", 1),
        ("open_kinds", "Resources covered", 1),
        ("first_settle", "Turn of first new settlement", 1),
        ("first_city", "Turn of first city", 1)]),
    ("Building", [
        ("settlements", "Settlements built", 1),
        ("cities", "Cities built", 1),
        ("roads", "Roads built", 1),
        ("devs", "Development cards bought", 1),
        ("idle", "Turns with nothing built or bought", 0)]),
    ("Income per turn", [
        ("expected", "Cards the dice should give", 2),
        ("rolled", "Cards the dice gave", 2),
        ("blocked", "Cards lost to the robber's tile", 2),
        ("pips", "Average pips", 1)]),
    ("Cards", [
        ("stolen", "Stolen from others", 1),
        ("robbed", "Stolen by others", 1),
        ("discarded", "Discarded on a 7", 1),
        ("bank_trades", "Bank and harbor trades", 1),
        ("bank_rate", "Cards paid per bank trade", 2),
        ("player_trades", "Trades with players", 1),
        ("held", "Cards held at end of turn", 1)]),
    ("Points from", [
        ("vp_build", "Settlements and cities", 1),
        ("vp_cards", "Victory point cards", 1),
        ("vp_road", "Longest Road", 1),
        ("vp_army", "Largest Army", 1),
        ("knights", "Knights played", 1)]),
]
PERCENT = {"idle"}
LABEL = {k: (label, d) for _, rows in ROWS for k, label, d in rows}

# What to say when you are on the wrong side of the agent's usual play.
ADVICE = {
    "open_pips": "Your first two settlements had {you} pips; the agent usually gets {usual}.",
    "open_kinds": "Your opening covered {you} resources; the agent usually covers {usual}.",
    "first_settle": "Your first new settlement came on turn {you}; the agent's usually comes on turn {usual}.",
    "first_city": "Your first city came on turn {you}; the agent's usually comes on turn {usual}.",
    "settlements": "You built {you} settlements; the agent usually builds {usual}.",
    "cities": "You built {you} cities; the agent usually builds {usual}.",
    "roads": "You built {you} roads; the agent usually builds {usual}.",
    "devs": "You bought {you} development cards; the agent usually buys {usual}.",
    "idle": "You built or bought nothing on {you} of your turns; for the agent it is usually {usual}.",
    "pips": "Your buildings averaged {you} pips over the game; the agent's average {usual}.",
    "blocked": "The robber cost you {you} cards per turn; it usually costs the agent {usual}.",
    "discarded": "You discarded {you} cards to sevens; the agent usually loses {usual}.",
    "bank_trades": "You made {you} bank trades; the agent usually makes {usual}.",
    "bank_rate": "You paid {you} cards per bank trade; the agent usually pays {usual}.",
    "player_trades": "You made {you} trades with players; the agent usually makes {usual}.",
    "held": "You ended turns holding {you} cards; the agent usually holds {usual}.",
    "knights": "You played {you} knights; the agent usually plays {usual}.",
}


def show(key, value):
    if value is None:
        return "–"
    if key in PERCENT:
        return f"{value:.0%}"
    text = f"{value:.{max(1, LABEL[key][1])}f}"
    return text.rstrip("0").rstrip(".")


def pips(g, p):
    return sum(g.node_level[v] * sum(g.node_pips[v]) for v in g.houses[p])


class Recorder:
    """Watches a game move by move. Works for real, simulated and entered games alike."""

    def __init__(self, g):
        self.n = g.n
        self.c = [dict.fromkeys(("rolled", "expected", "blocked", "settlements", "cities", "roads", "devs", "stolen",
                                 "robbed", "discarded", "bank_trades", "bank_paid", "player_trades", "held", "turns",
                                 "idle", "pips", "rolls", "open_pips", "open_kinds"), 0) for _ in range(g.n)]
        self.first = [{} for _ in range(g.n)]
        self.dice = [0] * 13
        self.points = [[] for _ in range(g.n)]           # after every full round
        self.income = [[] for _ in range(g.n)]
        self.built = False

    def step(self, g, a, do=None):
        """Play action a on g (through `do` if given) and count what happened."""
        p, phase, c = g.actor, g.phase, self.c
        before = [sum(h) for h in g.hand]
        rate = g.rate(p, SWAPS[a - A_BANK][0]) if A_BANK <= a < A_DISCARD else 0
        hands = [list(h) for h in g.hand] if a >= A_ACCEPT else None
        (do or g.step)(a)
        after = [sum(h) for h in g.hand]
        turn = g.turns // g.n + 1
        if a < A_ROBBER:
            if phase == P_MAIN or phase == P_FREEROAD:
                key, once = (("settlements", "first_settle") if a < A_CITY else
                             ("cities", "first_city") if a < A_ROAD else ("roads", None))
                c[p][key] += 1
                self.built = True
                if once:
                    self.first[p].setdefault(once, turn)
            elif a < A_CITY and len(g.houses[p]) == 2:
                c[p]["open_pips"] = pips(g, p)
                c[p]["open_kinds"] = sum(any(g.node_pips[v][r] for v in g.houses[p]) for r in range(5))
        elif a == A_ROLL:
            total = sum(g.dice)
            self.dice[total] += 1
            for q in range(g.n):
                c[q]["rolls"] += 1
                c[q]["rolled"] += max(0, after[q] - before[q])
                for v in g.houses[q]:
                    for h in NODE_HEXES[v]:
                        if h != g.robber:
                            c[q]["expected"] += g.node_level[v] * PIPS[g.hex_num[h]] / 36
                        elif g.hex_num[h] == total:
                            c[q]["blocked"] += g.node_level[v]
        elif a < A_ROLL or A_STEAL <= a < A_OFFER:
            for q in range(g.n):
                if after[q] < before[q]:
                    c[p]["stolen"] += 1
                    c[q]["robbed"] += 1
        elif a == A_BUYDEV:
            c[p]["devs"] += 1
            self.built = True
        elif A_DISCARD <= a < A_STEAL:
            c[p]["discarded"] += 1
        elif rate:
            c[p]["bank_trades"] += 1
            c[p]["bank_paid"] += rate
        elif a >= A_ACCEPT:                              # a trade, once the last answer is in
            for q in range(g.n):
                c[q]["player_trades"] += g.hand[q] != hands[q]
        elif a == A_END:
            c[p]["turns"] += 1
            c[p]["idle"] += not self.built
            c[p]["held"] += after[p]
            self.built = False
            if g.turn == 0 and g.phase != P_OVER:
                self._round(g)
        if g.phase == P_OVER:
            self._round(g)

    def traded(self, p, q):
        for x in (p, q):
            self.c[x]["player_trades"] += 1

    def _round(self, g):
        for q in range(g.n):
            self.points[q].append(g.win_points(q))      # without guesses about hidden cards
            self.income[q].append(pips(g, q))

    def measure(self, g, p):
        c = self.c[p]
        turns = max(1, c["turns"])
        rolls = max(1, c["rolls"] / self.n)              # per own turn, though every roll pays
        out = {k: c[k] for k in ("open_pips", "open_kinds", "settlements", "cities", "roads", "devs", "stolen",
                                 "robbed", "discarded", "bank_trades", "player_trades")}
        out.update({
            "first_settle": self.first[p].get("first_settle"), "first_city": self.first[p].get("first_city"),
            "idle": c["idle"] / turns, "held": c["held"] / turns,
            "expected": c["expected"] / rolls, "rolled": c["rolled"] / rolls, "blocked": c["blocked"] / rolls,
            "pips": float(np.mean(self.income[p])) if self.income[p] else pips(g, p),
            "bank_rate": c["bank_paid"] / c["bank_trades"] if c["bank_trades"] else None,
            "vp_build": (5 - g.settle_left[p]) + 2 * (4 - g.city_left[p]),
            "vp_cards": g.dev[p][VPCARD] + g.dev_new[p][VPCARD],
            "vp_road": 2 * (g.lr_holder == p), "vp_army": 2 * (g.la_holder == p), "knights": g.knights[p]})
        return {k: None if v is None else float(v) for k, v in out.items()}


# --------------------------------------------------------- the agent's habits
def load_usual(name):
    try:
        with open(USUAL) as f:
            return json.load(f).get(name)
    except (OSError, ValueError):
        return None


def insights(you, usual, count=4):
    """The clearest ways a finished game differed, where the difference usually costs games."""
    found = []
    for key, text in ADVICE.items():
        a, u = you.get(key), usual["stats"].get(key)
        if a is None or not u or not u["sd"] or abs(u["win"]) < 0.15:
            continue
        gap = math.copysign(1, u["win"]) * (u["mean"] - a) / u["sd"]
        if gap > 0.8:
            found.append((gap * abs(u["win"]), text.format(you=show(key, a), usual=show(key, u["mean"]))))
    return [t for _, t in sorted(found, reverse=True)[:count]]


def simulate(policy, n, games, parallel=64):
    """Self-play games, as (measurements, won) for every seat of each decided game."""
    rng, live, started, out, turns = random.Random(0), [], 0, [], []
    while live or started < games:
        while started < games and len(live) < parallel:
            g = Game(n, random.Random(rng.random()))
            live.append((g, Recorder(g)))
            started += 1
        for (g, rec), a in zip(live, policy.act([g for g, _ in live])):
            rec.step(g, a)
            while g.phase != P_OVER and len(L := g.legal()) == 1:
                rec.step(g, L[0])
        for g, rec in live:
            if g.phase == P_OVER and g.winner >= 0:
                turns.append(g.turns / n)
                out += [(rec.measure(g, p), g.winner == p) for p in range(n)]
        live = [x for x in live if x[0].phase != P_OVER]
    return out, turns


def measure_agent(name, games=200, device="auto"):
    from model import NetPolicy, pick_device
    name = os.path.basename(name).removesuffix(".pt")
    policy = NetPolicy(name, pick_device(device))
    rows, turns = simulate(policy, policy.players, games)
    if not rows:
        raise SystemExit("No game had a winner, so there is nothing to measure yet. Train it longer first.")
    table = {}
    for key in LABEL:
        v = [(m[key], w) for m, w in rows if m[key] is not None]
        if len(v) < 10:
            continue
        x, won = np.array([a for a, _ in v]), np.array([w for _, w in v])
        sd = float(x.std())
        gap = x[won].mean() - x[~won].mean() if won.any() and (~won).any() else 0
        table[key] = {"mean": float(x.mean()), "sd": sd, "win": float(gap / sd) if sd else 0.0}
    try:
        with open(USUAL) as f:
            old = json.load(f)
    except (OSError, ValueError):
        old = {}
    old[name] = {"players": policy.players, "games": len(turns), "turns": float(np.mean(turns)), "stats": table}
    with open(USUAL + ".tmp", "w") as f:
        json.dump(old, f, indent=1)
    replace(USUAL + ".tmp", USUAL)
    print(f"{name}: measured over {len(turns)} games")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("weights")
    ap.add_argument("--games", type=int, default=200)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    measure_agent(a.weights, a.games, a.device)
