"""A real game entered move by move, for the solver.

The dice, stolen cards and your own development cards come from what you enter. When one
opponent robs another, nobody else sees the card, so the tracker keeps every combination of
hands that fits everything seen so far. Each later move rules some of them out.
"""
from engine import *


class Problem(Exception):
    """Something to tell the user."""


COUNTS = [4, 3, 4, 4, 3, 1]
NUMBERS = [2, 3, 3, 4, 4, 5, 5, 6, 6, 8, 8, 9, 9, 10, 10, 11, 11, 12]


def check_board(b):
    names = RES + ["desert"]
    if (len(b["res"]), len(b["num"]), len(b["ports"])) != (NH, NH, 9) or None in b["res"]:
        raise Problem("Fill in every tile first.")
    for t in range(6):
        if b["res"].count(t) != COUNTS[t]:
            raise Problem(f"The board has {b['res'].count(t)} {names[t]} tiles, but should have {COUNTS[t]}.")
    nums = [0 if t == 5 else x for t, x in zip(b["res"], b["num"])]
    if None in nums:
        raise Problem("Every tile except the desert needs a number.")
    for k in set(NUMBERS) | set(nums):
        if k and nums.count(k) != NUMBERS.count(k):
            raise Problem(f"The number {k} is used {nums.count(k)} times, but should be used {NUMBERS.count(k)}.")
    if None in b["ports"] or sorted(b["ports"]) != [0, 1, 2, 3, 4, 5, 5, 5, 5]:
        raise Problem("Check the harbors: one 2:1 harbor for each resource, and four 3:1.")
    return {"res": b["res"], "num": nums, "ports": b["ports"]}


class Tracker(Game):
    def __init__(self, n, me, board):
        super().__init__(n, random.Random(0), log=True, board=check_board(board))
        self.me = me
        self.rivals = [q for q in range(n) if q != me]
        self.worlds = {((0,) * 5,) * (n - 1): 1.0}       # the rivals' possible hands, and how likely each is
        self.limited = False                             # a real game has no turn limit

    def win_points(self, p):
        return self.vp(p) if p == self.me else self.public_vp(p)

    # ---- the possible hands ----
    MOST = 4000                                          # combinations to keep, likeliest first

    def certain(self, q):
        """Do we know every card q holds?"""
        if q == self.me:
            return True
        i = self.rivals.index(q)
        return len({w[i] for w in self.worlds}) == 1

    def expected(self, q):
        """The average number of each card q holds."""
        if q == self.me:
            return [float(x) for x in self.hand[q]]
        i, total = self.rivals.index(q), sum(self.worlds.values())
        return [sum(w[i][r] * p for w, p in self.worlds.items()) / total for r in range(5)]

    def most(self, q):
        """The most of each card q could hold."""
        if q == self.me:
            return list(self.hand[q])
        i = self.rivals.index(q)
        return [max(w[i][r] for w in self.worlds) for r in range(5)]

    def _possible(self, q, test):
        """The combinations in which q's hand passes a test."""
        i = self.rivals.index(q)
        return {w: p for w, p in self.worlds.items() if test(w[i])}

    def _settle(self, worlds):
        """Keep only these combinations, and play on with one of them."""
        if len(worlds) > self.MOST:
            worlds = dict(sorted(worlds.items(), key=lambda x: -x[1])[:self.MOST])
        total = sum(worlds.values())
        self.worlds = {w: p / total for w, p in worlds.items()}
        if tuple(tuple(self.hand[q]) for q in self.rivals) not in self.worlds:
            for q, h in zip(self.rivals, max(self.worlds, key=self.worlds.get)):
                self.hand[q] = list(h)

    def _shift(self, moves):
        """Every combination after rivals gain or lose cards: moves is [(player, resource, change)]."""
        out = {}
        for w, p in self.worlds.items():
            w = [list(h) for h in w]
            for q, r, k in moves:
                if q != self.me:
                    w[self.rivals.index(q)][r] += k
            if min(min(h) for h in w) >= 0:
                key = tuple(map(tuple, w))
                out[key] = out.get(key, 0) + p
        return out

    def _move(self, p, r, k):
        super()._move(p, r, k)
        if k and p != self.me:
            self._settle(self._shift([(p, r, k)]) or {tuple(tuple(self.hand[q]) for q in self.rivals): 1.0})

    def _steal(self, thief, victim):
        before = list(self.hand[victim])
        super()._steal(thief, victim)
        if before == self.hand[victim]:
            return
        if self.me in (thief, victim):                   # you saw which card it was
            r = next(r for r in range(5) if self.hand[victim][r] < before[r])
            self._settle(self._shift([(victim, r, -1), (thief, r, 1)]))
            return
        i, out, keep = self.rivals.index(victim), {}, self.worlds
        for w, p in keep.items():
            for r in range(5):
                if w[i][r]:
                    self.worlds = {w: p * w[i][r] / sum(w[i])}
                    for x, y in self._shift([(victim, r, -1), (thief, r, 1)]).items():
                        out[x] = out.get(x, 0) + y
        self._settle(out)

    def options(self):
        """Legal moves, including those the player might have the hidden cards for."""
        p = self.actor
        if p == self.me or self.phase in (P_SETUP_S, P_SETUP_R, P_OVER):
            L = self.legal()
        else:
            g = self.copy(random.Random(0))              # leaves this game's luck alone
            if sum(self.dev[p]):
                g.dev[p] = [int(self._unseen(c) > 0) for c in range(5)]
            g.hand[p] = self.most(p)
            L = g.legal()
            L = [a for a in L if self._affords(p, a)]
        return [a for a in L if not A_OFFER <= a < A_ACCEPT]     # trades are entered once agreed

    def _affords(self, p, a):
        """Could p hold the cards for move a, all of them at once?"""
        cost = self._costs(p, a)
        return cost is None or bool(self._possible(p, lambda h: all(x >= c for x, c in zip(h, cost))))

    def _unseen(self, c):
        return self.deck.count(c) + sum(self.dev[q][c] + self.dev_new[q][c] for q in range(self.n) if q != self.me)

    # ---- learning from what happened ----
    def _need(self, p, cards):
        """p turns out to hold these cards, which rules out hands without them."""
        if p == self.me:
            left = all(x >= c for x, c in zip(self.hand[p], cards))
        elif left := self._possible(p, lambda h: all(x >= c for x, c in zip(h, cards))):
            self._settle(left)
        if not left:
            who = "You don't" if p == self.me else f"{COLORS[p]} doesn't"
            raise Problem(f"{who} have the cards for that. If a roll or trade was missed, undo, or use Fix cards.")

    def _swap_dev(self, old, c):
        """Find a hidden card of type c, leave `old` in its place."""
        if c in self.deck:
            self.deck[self.deck.index(c)] = old
            return
        for q in range(self.n):
            if q != self.me:
                for held in (self.dev[q], self.dev_new[q]):
                    if held[c]:
                        held[c] -= 1
                        held[old] += 1
                        return
        raise Problem(f"All the {DEV[c]} cards are already accounted for.")

    def _costs(self, p, a):
        if a < A_CITY and self.phase == P_MAIN: return COST_SETTLE
        if A_CITY <= a < A_ROAD: return COST_CITY
        if A_ROAD <= a < A_ROBBER and self.phase == P_MAIN: return COST_ROAD
        if a == A_BUYDEV: return COST_DEV
        if A_BANK <= a < A_DISCARD:
            r = SWAPS[a - A_BANK][0]
            return [self.rate(p, r) * (i == r) for i in range(5)]
        if A_DISCARD <= a < A_STEAL: return [int(i == a - A_DISCARD) for i in range(5)]
        return None

    def question(self, a):
        """What else must be known before move a can be entered? None if nothing."""
        p, me = self.actor, self.me
        if a == A_ROLL:
            return {"need": "dice"}
        if a == A_BUYDEV and p == me:
            return {"need": "dev", "options": [c for c in range(5) if self._unseen(c)]}
        if A_MONO <= a < A_BANK:
            who = [q for q in range(self.n) if q != p and not self.certain(q)]
            return {"need": "taken", "players": who, "resource": a - A_MONO} if who else None
        victim = None
        if A_ROBBER <= a < A_ROLL:
            old, self.robber = self.robber, a - A_ROBBER
            vic = self.victims(p)
            self.robber = old
            victim = vic[0] if len(vic) == 1 else None
        elif A_STEAL <= a < A_OFFER:
            victim = (p + 1 + a - A_STEAL) % self.n
        if victim is not None and me in (p, victim):
            can = [r for r in range(5) if self.most(victim)[r]]
            if len(can) > 1:
                return {"need": "steal", "options": can, "victim": victim}
        return None

    def enter(self, a, dice=None, steal=None, dev=None, taken=None):
        p = self.actor
        if a not in self.options():
            raise Problem("That move isn't possible right now.")
        cost = self._costs(p, a)
        if cost:
            self._need(p, cost)
        if a == A_ROLL:
            if dice not in range(2, 13):
                raise Problem("Enter a roll from 2 to 12.")
            self.force["dice"] = (dice // 2, dice - dice // 2)
        if a == A_BUYDEV and p == self.me:
            if dev not in range(5):
                raise Problem("Choose which card you drew.")
            top = self.deck[-1]                          # make it the next card drawn
            if top != dev:
                self._swap_dev(top, dev)
                self.deck[-1] = dev
        kind = {A_KNIGHT: KNIGHT, A_ROADB: ROADB}.get(a, PLENTY if A_PLENTY <= a < A_MONO else
                                                      MONO if A_MONO <= a < A_BANK else None)
        if kind is not None and p != self.me and not self.dev[p][kind]:
            old = next(c for c in range(5) if self.dev[p][c])
            self._swap_dev(old, kind)
            self.dev[p][old] -= 1
            self.dev[p][kind] += 1
        if taken:
            for q, k in taken.items():
                left = self._possible(int(q), lambda h: h[a - A_MONO] == int(k))
                if not left:
                    raise Problem(f"Those {RES[a - A_MONO]} counts don't fit the earlier moves. Check them, or use Fix cards.")
                self._settle(left)
        if steal is not None:
            q = (p + 1 + a - A_STEAL) % self.n if a >= A_STEAL else None
            if q is None:
                old, self.robber = self.robber, a - A_ROBBER
                q = self.victims(p)[0]
                self.robber = old
            self._need(q, [int(i == steal) for i in range(5)])
            self.force["steal"] = steal
        self.step(a)

    def trade(self, partner, give, get):
        """The player whose turn it is gives `give` and receives `get`."""
        p = self.turn
        if self.phase != P_MAIN or partner == p or not 0 <= partner < self.n:
            raise Problem("Trades happen after the roll, with the player whose turn it is.")
        if min(give + get) < 0 or not sum(give) or not sum(get):
            raise Problem("Both sides of a trade need at least one card.")
        self._need(p, give)
        self._need(partner, get)
        for cards, a, b in ((give, p, partner), (get, partner, p)):
            for r in range(5):
                self._move(a, r, -cards[r])
                self._move(b, r, cards[r])
        words = [", ".join(f"{k} {RES[r]}" for r, k in enumerate(v) if k) for v in (give, get)]
        self._say(f"{COLORS[p]} gives {COLORS[partner]} {words[0]} for {words[1]}")

    def fix(self, q, cards):
        """Correct a hand by hand; the difference comes from or goes to the bank."""
        bank = [self.bank[r] + self.hand[q][r] - cards[r] for r in range(5)]
        if min(cards) < 0 or min(bank) < 0:
            raise Problem("There are only 19 cards of each resource.")
        self.bank, self.hand[q] = bank, list(cards)
        if q != self.me:
            i, out = self.rivals.index(q), {}
            for w, p in self.worlds.items():
                key = w[:i] + (tuple(cards),) + w[i + 1:]
                out[key] = out.get(key, 0) + p
            self._settle(out)
        if self.belief is not None:
            for o in range(self.n):
                self.belief[o][q] = [float(x) for x in cards]
        self._say(f"{COLORS[q]}'s cards were corrected")

    def declare(self, p):
        self.winner, self.phase = p, P_OVER
        self._say(f"{COLORS[p]} wins!")
