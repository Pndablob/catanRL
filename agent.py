"""The agent with look-ahead, and the advice behind hints, ratings and the solver.

Nothing here peeks: hidden cards are re-dealt at random before looking ahead.
"""
import random

from engine import *
from model import win_estimate

# how much a better win chance counts against the network's own preference:
# four percentage points weigh as much as being e times likelier to be played
TRUST = 25


def redeal(g, me, rng):
    """A copy of g in which everything `me` cannot know has been dealt again."""
    w = g.copy(rng)
    others = [q for q in range(g.n) if q != me]
    unseen = list(w.deck)
    for q in others:
        for held in (w.dev[q], w.dev_new[q]):
            unseen += [c for c in range(5) for _ in range(held[c])]
    for _ in range(20):
        rng.shuffle(unseen)
        k = 0
        for q in others:
            for name in ("dev", "dev_new"):
                count, new = sum(getattr(g, name)[q]), [0] * 5
                for c in unseen[k:k + count]:
                    new[c] += 1
                k += count
                getattr(w, name)[q] = new
        w.deck = unseen[k:]
        if all(w.vp(q) < w.target for q in others):      # or they would have won already
            break
    if g.belief is not None:
        guess = g.belief[me]
        if any(abs(x - round(x)) > 1e-6 for q in others for x in guess[q]):
            cards = [r for r in range(5) for _ in range(sum(g.hand[q][r] for q in others))]
            rng.shuffle(cards)
            cards.sort(key=lambda r: sum(guess[q][r] > 1e-6 for q in others))    # surest cards first
            room = {q: sum(g.hand[q]) for q in others}
            for q in others:
                w.hand[q] = [0] * 5
            for r in cards:
                can = [q for q in others if room[q]]
                odds = [max(1e-6, guess[q][r] - w.hand[q][r]) for q in can]
                q = rng.choices(can, odds)[0]
                w.hand[q][r] += 1
                room[q] -= 1
    return w


class Agent:
    """Tries the network's favourite moves and follows each until its own next decision."""

    def __init__(self, policy, top=5, samples=12):
        self.policy, self.top, self.samples = policy, top, samples

    def _follow(self, games, me):
        """Play on until `me` has a real choice, then ask the network how it stands."""
        out, live = [None] * len(games), list(range(len(games)))
        for _ in range(400):
            todo, legals = [], []
            for i in live:
                g = games[i]
                while g.phase != P_OVER:
                    L = g.legal()
                    if len(L) > 1:
                        todo.append(i)
                        legals.append(L)
                        break
                    g.step(L[0])
                else:
                    out[i] = float(g.winner == me)
            if not todo:
                break
            lp, v = self.policy.evaluate([games[i] for i in todo], legals)
            moves = self.policy.pick(lp, 1.0)
            live = []
            for k, i in enumerate(todo):
                if games[i].actor == me:
                    out[i] = float(win_estimate(v[k], games[i].n))
                else:
                    games[i].step(moves[k])
                    live.append(i)
        return [0.0 if x is None else x for x in out]

    def chance(self, g, me, samples=None):
        """The chance that `me` wins from here."""
        if g.phase == P_OVER:
            return float(g.winner == me)
        if g.actor == me and len(g.legal()) > 1:
            return float(win_estimate(self.policy.evaluate([g])[1][0], g.n))
        seeds = range(samples or self.samples)
        x = self._follow([redeal(g, me, random.Random(s)) for s in seeds], me)
        return sum(x) / len(x)

    def compare(self, g, must=None, top=None):
        """Rate the most promising moves of the player to act (and `must`), best first.
        Each: move, chance to win, its margin of error, and how often the network plays it."""
        me, L = g.actor, g.legal()
        lp = self.policy.evaluate([g], [L])[0][0]
        tries = sorted(L, key=lambda a: -lp[a])[:top or self.top]
        if must is not None and must not in tries:
            tries.append(must)
        games, spans = [], []
        for a in tries:
            start = len(games)
            for s in range(self.samples):
                w = redeal(g, me, random.Random(s))      # the same luck for every move
                w.step(a)
                games.append(w)
                luck = A_ROBBER <= a <= A_BUYDEV or A_STEAL <= a < A_ACCEPT
                if not s and not luck and w.phase != P_OVER and w.actor == me and len(w.legal()) > 1:
                    break                                # still my move, nothing left to chance
            spans.append((start, len(games)))
        x = self._follow(games, me)
        out = []
        for a, (i, j) in zip(tries, spans):
            v = x[i:j]
            mean = sum(v) / len(v)
            err = math.sqrt(sum((y - mean) ** 2 for y in v)) / len(v)
            out.append({"id": a, "chance": mean, "error": err, "policy": float(math.exp(lp[a]))})
        out.sort(key=lambda m: -(TRUST * m["chance"] + math.log(m["policy"] + 1e-9)))
        return out

    def act(self, games):
        return [L[0] if len(L := g.legal()) == 1 else self.compare(g)[0]["id"] for g in games]
