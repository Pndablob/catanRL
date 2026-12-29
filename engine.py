"""Rules engine: board, legal actions, transitions and observations. Needs only numpy."""
import math
import random

import numpy as np


RES = ["wood", "brick", "sheep", "wheat", "ore"]
WOOD, BRICK, SHEEP, WHEAT, ORE = range(5)
DEV = ["knight", "victory point", "road building", "year of plenty", "monopoly"]
KNIGHT, VPCARD, ROADB, PLENTY, MONO = range(5)
COLORS = ["Red", "Blue", "Orange", "White"]
RULES = {2: dict(target=15, safe_hand=9, trading=False, max_turns=400),
         4: dict(target=10, safe_hand=7, trading=True, max_turns=600)}
COST_ROAD = (1, 1, 0, 0, 0)
COST_SETTLE = (1, 1, 1, 1, 0)
COST_CITY = (0, 0, 0, 2, 3)
COST_DEV = (0, 0, 1, 1, 1)
PIPS = [0, 0, 1, 2, 3, 4, 5, 0, 5, 4, 3, 2, 1]
MAX_OFFERS = 3


def _build_topology():
    hexes = [(q, r) for r in range(-2, 3) for q in range(-2, 3) if abs(q + r) <= 2]
    centers = [(math.sqrt(3) * (q + r / 2), 1.5 * r) for q, r in hexes]
    ids, pos, hex_nodes, edge_ids, edges = {}, [], [], {}, []
    for cx, cy in centers:
        ring = []
        for k in range(6):
            ang = math.radians(60 * k - 90)
            x, y = cx + math.cos(ang), cy + math.sin(ang)
            key = (round(x * 100), round(y * 100))
            key = next((k2 for k2 in ids if abs(k2[0] - key[0]) < 4 and abs(k2[1] - key[1]) < 4), key)
            if key not in ids:
                ids[key] = len(pos)
                pos.append((x, y))
            ring.append(ids[key])
        hex_nodes.append(ring)
    edge_hexes = []
    for h, ring in enumerate(hex_nodes):
        for k in range(6):
            e = tuple(sorted((ring[k], ring[(k + 1) % 6])))
            if e not in edge_ids:
                edge_ids[e] = len(edges)
                edges.append(e)
                edge_hexes.append([])
            edge_hexes[edge_ids[e]].append(h)
    node_edges = [[] for _ in pos]
    node_nbrs = [[] for _ in pos]
    node_hexes = [[] for _ in pos]
    for i, (a, b) in enumerate(edges):
        node_edges[a].append(i); node_edges[b].append(i)
        node_nbrs[a].append(b); node_nbrs[b].append(a)
    for h, ring in enumerate(hex_nodes):
        for v in ring:
            node_hexes[v].append(h)
    hex_nbrs = [[j for j in range(19) if j != i and len(set(hex_nodes[i]) & set(hex_nodes[j])) == 2]
                for i in range(19)]
    # Harbours, clockwise from the top left, in the places colonist.io uses.
    spots = [(-2.16, -3.75), (0.43, -3.75), (3.03, -2.25), (4.33, 0), (3.03, 2.25), (0.43, 3.75),
             (-2.16, 3.75), (-3.46, 1.5), (-3.46, -1.5)]
    coast = [i for i in range(len(edges)) if len(edge_hexes[i]) == 1]
    mid = lambda i: [(pos[edges[i][0]][k] + pos[edges[i][1]][k]) / 2 for k in (0, 1)]
    ports = [min(coast, key=lambda i: math.dist(mid(i), xy)) for xy in spots]
    assert len(set(ports)) == 9
    return centers, pos, hex_nodes, edges, node_edges, node_nbrs, node_hexes, hex_nbrs, ports, edge_hexes


(HEX_XY, NODE_XY, HEX_NODES, EDGES, NODE_EDGES, NODE_NBRS, NODE_HEXES, HEX_NBRS,
 PORT_EDGES, EDGE_HEXES) = _build_topology()
NH, NN, NE = 19, 54, 72
assert len(NODE_XY) == NN and len(EDGES) == NE and len(HEX_XY) == NH

# ---- Action space -----------------------------------------------------------
PLENTY_PAIRS = [(a, b) for a in range(5) for b in range(a, 5)]
SWAPS = [(a, b) for a in range(5) for b in range(5) if a != b]                    # (give, get)
OFFERS = [(a, ng, b, nr) for ng, nr in ((1, 1), (2, 1), (1, 2)) for a, b in SWAPS]
_n = 0


def _block(size):
    global _n
    start = _n
    _n += size
    return start


A_SETTLE = _block(NN)
A_CITY = _block(NN)
A_ROAD = _block(NE)
A_ROBBER = _block(NH)
A_ROLL = _block(1)          # everything from here on comes from the network's global head
A_END = _block(1)
A_BUYDEV = _block(1)
A_KNIGHT = _block(1)
A_ROADB = _block(1)
A_PLENTY = _block(15)
A_MONO = _block(5)
A_BANK = _block(20)
A_DISCARD = _block(5)
A_STEAL = _block(3)         # victim = 1, 2 or 3 seats after me
A_OFFER = _block(60)
A_ACCEPT = _block(1)
A_REJECT = _block(1)
A_CONFIRM = _block(3)       # partner = 1, 2 or 3 seats after me
A_CANCEL = _block(1)
NUM_ACTIONS = _n
NUM_GLOBAL_ACTIONS = NUM_ACTIONS - A_ROLL

(P_SETUP_S, P_SETUP_R, P_PREROLL, P_DISCARD, P_ROBBER, P_STEAL, P_MAIN, P_FREEROAD,
 P_RESPOND, P_CONFIRM, P_OVER) = range(11)
NUM_PHASES = 11

# ---- Observation layout -----------------------------------------------------
FH, FN, FE = 18, 20, 5
PLAYER_FEATS = 23
FG = PLAYER_FEATS * 4 + 53
OBS_SIZE = NH * FH + NN * FN + NE * FE + FG
O_NODE = NH * FH
O_EDGE = O_NODE + NN * FN
O_GLOB = O_EDGE + NE * FE
_NUM_SLOT = {n: i for i, n in enumerate([2, 3, 4, 5, 6, 8, 9, 10, 11, 12])}


class Game:
    """Complete game state. `actor` must choose from `legal()`, then call `step(action)`."""

    def __init__(self, n=4, rng=None, log=False, board=None):
        assert n in RULES, "2 or 4 players"
        self.n = n
        self.rng = rng or random.Random()
        r = RULES[n]
        self.target, self.safe_hand = r["target"], r["safe_hand"]
        self.trading, self.max_turns = r["trading"], r["max_turns"]
        self.log = [] if log else None
        self.limited = True                              # stop after max_turns
        self.force = {}                                  # chance results to use instead of rolling
        if board:
            self.hex_res, self.hex_num, self.port_types = (list(board[k]) for k in ("res", "num", "ports"))
        else:
            self._random_board()
        self._index_board()
        self.node_owner = [-1] * NN
        self.node_level = [0] * NN                       # 1 settlement, 2 city
        self.edge_owner = [-1] * NE
        self.roads = [[] for _ in range(n)]
        self.houses = [[] for _ in range(n)]             # nodes holding a settlement or city
        self.hand = [[0] * 5 for _ in range(n)]
        self.bank = [19] * 5
        self.dev = [[0] * 5 for _ in range(n)]
        self.dev_new = [[0] * 5 for _ in range(n)]       # bought this turn: not playable yet
        self.deck = [KNIGHT] * 14 + [VPCARD] * 5 + [ROADB] * 2 + [PLENTY] * 2 + [MONO] * 2
        self.rng.shuffle(self.deck)
        self.knights = [0] * n
        self.settle_left = [5] * n
        self.city_left = [4] * n
        self.road_left = [15] * n
        self.ports = [[False] * 6 for _ in range(n)]
        self.road_len = [0] * n
        self.lr_holder = self.la_holder = -1
        # belief[o][p]: what observer o can deduce about p's hand by counting cards
        self.belief = [[[0.0] * 5 for _ in range(n)] for _ in range(n)] if n > 2 else None
        self.setup_order = list(range(n)) + list(range(n - 1, -1, -1))
        self.setup_i = 0
        self.last_settle = -1
        self.turn = self.actor = 0
        self.turns = 0
        self.phase = P_SETUP_S
        self.rolled = self.dev_played = False
        self.dice = None
        self.free_roads = 0
        self.discard_left = [0] * n
        self.offer = None
        self.offers_made = []
        self.to_ask, self.accepted = [], []
        self.winner = -1
        self._static = self._static_obs()

    # ---- helpers ----
    def _random_board(self):
        rng = self.rng
        tiles = [WOOD] * 4 + [BRICK] * 3 + [SHEEP] * 4 + [WHEAT] * 4 + [ORE] * 3 + [5]
        rng.shuffle(tiles)
        nums = [2, 3, 3, 4, 4, 5, 5, 6, 6, 8, 8, 9, 9, 10, 10, 11, 11, 12]
        while True:
            rng.shuffle(nums)
            it = iter(nums)
            num = [0 if t == 5 else next(it) for t in tiles]
            if not any(num[i] in (6, 8) and num[j] in (6, 8) for i in range(NH) for j in HEX_NBRS[i]):
                break
        self.hex_res, self.hex_num = tiles, num
        self.port_types = [0, 1, 2, 3, 4, 5, 5, 5, 5]    # 5 = any resource at 3:1
        rng.shuffle(self.port_types)

    def _index_board(self):
        tiles, num = self.hex_res, self.hex_num
        self.robber = tiles.index(5)
        self.by_num = [[h for h in range(NH) if num[h] == k] for k in range(13)]
        self.node_port = [-1] * NN
        for e, t in zip(PORT_EDGES, self.port_types):
            for v in EDGES[e]:
                self.node_port[v] = t
        self.node_pips = [[0] * 5 for _ in range(NN)]
        for v in range(NN):
            for h in NODE_HEXES[v]:
                if tiles[h] < 5:
                    self.node_pips[v][tiles[h]] += PIPS[num[h]]

    def copy(self, rng=None):
        """An independent plain Game. The board itself never changes, so it is shared."""
        g = Game.__new__(Game)
        g.__dict__.update(self.__dict__)
        g.rng, g.force, g.log = rng or random.Random(self.rng.random()), {}, None
        for k in ("node_owner", "node_level", "edge_owner", "bank", "deck", "knights", "settle_left", "city_left",
                  "road_left", "road_len", "discard_left", "offers_made", "to_ask", "accepted"):
            setattr(g, k, list(getattr(self, k)))
        for k in ("roads", "houses", "hand", "dev", "dev_new", "ports"):
            setattr(g, k, [list(x) for x in getattr(self, k)])
        if self.belief is not None:
            g.belief = [[list(b) for b in row] for row in self.belief]
        return g

    def win_points(self, p):
        """Points that end the game (the solver can't see an opponent's hidden ones)."""
        return self.vp(p)

    def _say(self, text):
        if self.log is not None:
            self.log.append(text)

    def _say_gets(self, p, cards):
        if self.log is not None and any(cards):
            self._say(f"{COLORS[p]} gets " + ", ".join(f"{k} {RES[r]}" for r, k in enumerate(cards) if k))

    def rate(self, p, r):
        return 2 if self.ports[p][r] else 3 if self.ports[p][5] else 4

    def can_pay(self, p, cost):
        h = self.hand[p]
        return (h[0] >= cost[0] and h[1] >= cost[1] and h[2] >= cost[2]
                and h[3] >= cost[3] and h[4] >= cost[4])

    def public_vp(self, p):
        v = (5 - self.settle_left[p]) + 2 * (4 - self.city_left[p])
        return v + 2 * (self.lr_holder == p) + 2 * (self.la_holder == p)

    def vp(self, p):
        return self.public_vp(p) + self.dev[p][VPCARD] + self.dev_new[p][VPCARD]

    def _move(self, p, r, k):
        """Publicly visible change of k cards of r in p's hand."""
        if not k:
            return
        self.hand[p][r] += k
        if self.belief is not None:
            for o in range(self.n):
                if o != p:
                    b = self.belief[o][p]
                    b[r] += k
                    if b[r] < 0:
                        b[r] = 0.0
                        self._renorm(b, self.hand[p])

    @staticmethod
    def _renorm(b, hand):
        total, s = sum(hand), sum(b)
        for i in range(5):
            b[i] = b[i] * total / s if s > 1e-6 else total / 5

    def _pay(self, p, cost):
        for r in range(5):
            if cost[r]:
                self._move(p, r, -cost[r])
                self.bank[r] += cost[r]

    def _steal(self, thief, victim):
        cards = [r for r in range(5) for _ in range(self.hand[victim][r])]
        if not cards:
            return
        r = self.force.pop("steal", None)
        if r is None:
            r = self.rng.choice(cards)
        self.hand[victim][r] -= 1
        self.hand[thief][r] += 1
        if self.belief is not None:
            for o in range(self.n):
                bv, bt = self.belief[o][victim], self.belief[o][thief]
                if o == thief or o == victim:            # these two saw the card
                    if o != victim:
                        bv[r] -= 1
                        if bv[r] < 0:
                            bv[r] = 0.0
                            self._renorm(bv, self.hand[victim])
                    if o != thief:
                        bt[r] += 1
                else:
                    s = sum(bv) or 1.0
                    for i in range(5):
                        d = bv[i] / s
                        bv[i] -= d
                        bt[i] += d
        self._say(f"{COLORS[thief]} steals a card from {COLORS[victim]}")

    def road_spots(self, p):
        no, eo, out = self.node_owner, self.edge_owner, set()
        for e in self.roads[p]:
            for v in EDGES[e]:
                if no[v] == p or no[v] < 0:
                    for x in NODE_EDGES[v]:
                        if eo[x] < 0:
                            out.add(x)
        return sorted(out)

    def settle_spots(self, p):
        no, out = self.node_owner, set()
        for e in self.roads[p]:
            for v in EDGES[e]:
                if no[v] < 0 and all(no[u] < 0 for u in NODE_NBRS[v]):
                    out.add(v)
        return sorted(out)

    def _longest(self, p):
        no, eo = self.node_owner, self.edge_owner
        used = set()

        def walk(v, first):
            if not first and no[v] >= 0 and no[v] != p:  # an opponent's building cuts the road
                return 0
            best = 0
            for e in NODE_EDGES[v]:
                if eo[e] == p and e not in used:
                    used.add(e)
                    a, b = EDGES[e]
                    best = max(best, 1 + walk(b if a == v else a, False))
                    used.discard(e)
            return best

        return max((walk(v, True) for v in {v for e in self.roads[p] for v in EDGES[e]}), default=0)

    def _update_longest(self, players):
        for p in players:
            self.road_len[p] = self._longest(p)
        best, old = max(self.road_len), self.lr_holder
        if best < 5:
            new = -1
        elif old >= 0 and self.road_len[old] == best:
            new = old
        else:
            top = [p for p in range(self.n) if self.road_len[p] == best]
            new = top[0] if len(top) == 1 else -1
        if new != old:
            self.lr_holder = new
            self._say(f"{COLORS[new]} takes Longest Road" if new >= 0 else "Nobody holds Longest Road now")

    def victims(self, p):
        return sorted({self.node_owner[v] for v in HEX_NODES[self.robber]
                       if self.node_owner[v] not in (-1, p) and sum(self.hand[self.node_owner[v]])})

    # ---- legal actions ----
    def legal(self):
        p, ph = self.actor, self.phase
        if ph == P_MAIN:
            return self._legal_main(p)
        if ph == P_PREROLL:
            return [A_ROLL] + self._legal_dev(p)
        if ph == P_SETUP_S:
            no = self.node_owner
            return [A_SETTLE + v for v in range(NN) if no[v] < 0 and all(no[u] < 0 for u in NODE_NBRS[v])]
        if ph == P_SETUP_R:
            return [A_ROAD + e for e in NODE_EDGES[self.last_settle] if self.edge_owner[e] < 0]
        if ph == P_DISCARD:
            return [A_DISCARD + r for r in range(5) if self.hand[p][r]]
        if ph == P_ROBBER:
            return [A_ROBBER + h for h in range(NH) if h != self.robber]
        if ph == P_STEAL:
            return [A_STEAL + (v - p) % self.n - 1 for v in self.victims(p)]
        if ph == P_FREEROAD:
            return [A_ROAD + e for e in self.road_spots(p)]
        if ph == P_RESPOND:
            return [A_ACCEPT, A_REJECT]
        if ph == P_CONFIRM:
            return [A_CONFIRM + (q - p) % self.n - 1 for q in self.accepted] + [A_CANCEL]
        return []

    def _legal_dev(self, p):
        if self.dev_played:
            return []
        d, out = self.dev[p], []
        if d[KNIGHT]:
            out.append(A_KNIGHT)
        if d[ROADB] and self.road_left[p] and self.road_spots(p):
            out.append(A_ROADB)
        if d[PLENTY]:
            b = self.bank
            out += [A_PLENTY + i for i, (x, y) in enumerate(PLENTY_PAIRS)
                    if (b[x] >= 2 if x == y else b[x] and b[y])]
        if d[MONO]:
            out += [A_MONO + r for r in range(5)]
        return out

    def _legal_main(self, p):
        h = self.hand[p]
        out = [A_END]
        if h[WOOD] and h[BRICK]:
            if self.road_left[p]:
                out += [A_ROAD + e for e in self.road_spots(p)]
            if h[SHEEP] and h[WHEAT] and self.settle_left[p]:
                out += [A_SETTLE + v for v in self.settle_spots(p)]
        if h[WHEAT] >= 2 and h[ORE] >= 3 and self.city_left[p]:
            out += [A_CITY + v for v in self.houses[p] if self.node_level[v] == 1]
        if self.deck and h[SHEEP] and h[WHEAT] and h[ORE]:
            out.append(A_BUYDEV)
        out += self._legal_dev(p)
        for r in range(5):
            if h[r] >= 2 and h[r] >= self.rate(p, r):
                for i, (a, b) in enumerate(SWAPS):
                    if a == r and self.bank[b]:
                        out.append(A_BANK + i)
        if self.trading and len(self.offers_made) < MAX_OFFERS:
            most = max(sum(self.hand[q]) for q in range(self.n) if q != p)
            for i, (a, ng, _, nr) in enumerate(OFFERS):
                if h[a] >= ng and most >= nr and i not in self.offers_made:
                    out.append(A_OFFER + i)
        return out

    # ---- transitions ----
    def step(self, a):
        p, name = self.actor, COLORS[self.actor]
        if a < A_CITY:
            self._place_settlement(p, a - A_SETTLE)
        elif a < A_ROAD:
            v = a - A_CITY
            self._pay(p, COST_CITY)
            self.node_level[v] = 2
            self.city_left[p] -= 1
            self.settle_left[p] += 1
            self._say(f"{name} builds a city")
        elif a < A_ROBBER:
            self._place_road(p, a - A_ROAD)
        elif a < A_ROLL:
            self.robber = a - A_ROBBER
            self._say(f"{name} moves the robber")
            vic = self.victims(p)
            if len(vic) > 1:
                self.phase = P_STEAL
            else:
                if vic:
                    self._steal(p, vic[0])
                self._resume()
        elif a == A_ROLL:
            self._roll()
        elif a == A_END:
            self._end_turn()
        elif a == A_BUYDEV:
            self._pay(p, COST_DEV)
            self.dev_new[p][self.deck.pop()] += 1
            self._say(f"{name} buys a development card")
        elif a == A_KNIGHT:
            self._use_dev(p, KNIGHT)
            self.knights[p] += 1
            k, h = self.knights[p], self.la_holder
            if h != p and k >= 3 and (h < 0 or k > self.knights[h]):
                self.la_holder = p
                self._say(f"{name} takes Largest Army")
            self.phase = P_ROBBER
        elif a == A_ROADB:
            self._use_dev(p, ROADB)
            self.free_roads = min(2, self.road_left[p])
            self.phase = P_FREEROAD
        elif a < A_MONO:
            self._use_dev(p, PLENTY)
            for r in PLENTY_PAIRS[a - A_PLENTY]:
                self.bank[r] -= 1
                self._move(p, r, 1)
        elif a < A_BANK:
            r = a - A_MONO
            self._use_dev(p, MONO)
            got = 0
            for q in range(self.n):
                if q != p and self.hand[q][r]:
                    k = self.hand[q][r]
                    self._move(q, r, -k)
                    got += k
            if self.belief is not None:                  # everyone now knows the others have none
                for o in range(self.n):
                    for q in range(self.n):
                        if q != p and q != o and self.belief[o][q][r] > 1e-9:
                            self.belief[o][q][r] = 0.0
                            self._renorm(self.belief[o][q], self.hand[q])
            self._move(p, r, got)
            self._say(f"{name} takes {got} {RES[r]} with monopoly")
        elif a < A_DISCARD:
            give, get = SWAPS[a - A_BANK]
            k = self.rate(p, give)
            self._move(p, give, -k)
            self.bank[give] += k
            self.bank[get] -= 1
            self._move(p, get, 1)
            self._say(f"{name} trades {k} {RES[give]} for 1 {RES[get]} with the bank")
        elif a < A_STEAL:
            r = a - A_DISCARD
            self._move(p, r, -1)
            self.bank[r] += 1
            self.discard_left[p] -= 1
            self._say(f"{name} discards {RES[r]}")
            if not self.discard_left[p]:
                self._next_discard()
        elif a < A_OFFER:
            self._steal(p, (p + 1 + a - A_STEAL) % self.n)
            self._resume()
        elif a < A_ACCEPT:
            i = a - A_OFFER
            give, ng, get, nr = self.offer = OFFERS[i]
            self.offers_made.append(i)
            self._say(f"{name} offers {ng} {RES[give]} for {nr} {RES[get]}")
            self.accepted = []
            self.to_ask = [q for q in ((p + k) % self.n for k in range(1, self.n)) if self.hand[q][get] >= nr]
            self._next_response()
        elif a in (A_ACCEPT, A_REJECT):
            if a == A_ACCEPT:
                self.accepted.append(p)
            self._say(f"{name} {'accepts' if a == A_ACCEPT else 'declines'}")
            self.to_ask.pop(0)
            self._next_response()
        elif a < A_CANCEL:
            self._do_trade((p + 1 + a - A_CONFIRM) % self.n)
        else:
            self._say(f"{name} withdraws the offer")
            self._close_trade()
        if self.phase > P_SETUP_R and self.phase != P_OVER and self.win_points(self.turn) >= self.target:
            self.winner, self.phase = self.turn, P_OVER
            self._say(f"{COLORS[self.turn]} wins with {self.win_points(self.turn)} points!")

    def _place_settlement(self, p, v):
        setup = self.phase == P_SETUP_S
        if not setup:
            self._pay(p, COST_SETTLE)
        self.node_owner[v], self.node_level[v] = p, 1
        self.houses[p].append(v)
        self.settle_left[p] -= 1
        if self.node_port[v] >= 0:
            self.ports[p][self.node_port[v]] = True
        self._say(f"{COLORS[p]} builds a settlement")
        if setup:
            self.last_settle = v
            if self.setup_i >= self.n:                   # second settlement pays out
                got = [0] * 5
                for h in NODE_HEXES[v]:
                    r = self.hex_res[h]
                    if r < 5:
                        self.bank[r] -= 1
                        self._move(p, r, 1)
                        got[r] += 1
                self._say_gets(p, got)
            self.phase = P_SETUP_R
        else:
            cut = {self.edge_owner[e] for e in NODE_EDGES[v]} - {-1, p}
            if cut:
                self._update_longest(cut)

    def _place_road(self, p, e):
        if self.phase == P_MAIN:
            self._pay(p, COST_ROAD)
        self.edge_owner[e] = p
        self.roads[p].append(e)
        self.road_left[p] -= 1
        self._say(f"{COLORS[p]} builds a road")
        self._update_longest([p])
        if self.phase == P_SETUP_R:
            self.setup_i += 1
            if self.setup_i < 2 * self.n:
                self.turn = self.actor = self.setup_order[self.setup_i]
                self.phase = P_SETUP_S
            else:
                self.turn = self.actor = 0
                self.phase = P_PREROLL
        elif self.phase == P_FREEROAD:
            self.free_roads -= 1
            if not self.free_roads or not self.road_spots(p):
                self.free_roads = 0
                self._resume()

    def _use_dev(self, p, card):
        self.dev[p][card] -= 1
        self.dev_played = True
        self._say(f"{COLORS[p]} plays {DEV[card]}")

    def _resume(self):
        """Back to normal play after a robber move or a development card."""
        self.actor = self.turn
        self.phase = P_MAIN if self.rolled else P_PREROLL

    def _roll(self):
        d1, d2 = self.force.pop("dice", None) or (self.rng.randint(1, 6), self.rng.randint(1, 6))
        self.dice, self.rolled = (d1, d2), True
        total = d1 + d2
        self._say(f"{COLORS[self.turn]} rolls {total}")
        if total == 7:
            for q in range(self.n):
                s = sum(self.hand[q])
                self.discard_left[q] = s // 2 if s > self.safe_hand else 0
            self._next_discard()
            return
        due = [[0] * 5 for _ in range(self.n)]
        for h in self.by_num[total]:
            if h != self.robber:
                for v in HEX_NODES[h]:
                    if self.node_owner[v] >= 0:
                        due[self.node_owner[v]][self.hex_res[h]] += self.node_level[v]
        for r in range(5):
            want = [q for q in range(self.n) if due[q][r]]
            if not want:
                continue
            if sum(due[q][r] for q in want) > self.bank[r]:
                if len(want) > 1:                        # bank cannot cover everyone: nobody is paid
                    self._say(f"The bank is short of {RES[r]}: nobody receives any")
                    for q in want:
                        due[q][r] = 0
                    continue
                due[want[0]][r] = self.bank[r]
            for q in want:
                self.bank[r] -= due[q][r]
                self._move(q, r, due[q][r])
        for k in range(self.n):
            q = (self.turn + k) % self.n
            self._say_gets(q, due[q])
        self.phase = P_MAIN

    def _next_discard(self):
        for k in range(self.n):
            q = (self.turn + k) % self.n
            if self.discard_left[q]:
                self.actor, self.phase = q, P_DISCARD
                return
        self.actor, self.phase = self.turn, P_ROBBER

    def _end_turn(self):
        p = self.turn
        for i in range(5):
            self.dev[p][i] += self.dev_new[p][i]
            self.dev_new[p][i] = 0
        self.turn = self.actor = (p + 1) % self.n
        self.turns += 1
        self.phase = P_PREROLL
        self.rolled = self.dev_played = False
        self.offers_made = []
        if self.limited and self.turns >= self.max_turns:
            self.phase = P_OVER                          # drawn-out game: no winner
            self._say("Turn limit reached: no winner")

    def _next_response(self):
        if self.to_ask:
            self.actor, self.phase = self.to_ask[0], P_RESPOND
        elif len(self.accepted) == 1:
            self._do_trade(self.accepted[0])
        elif self.accepted:
            self.actor, self.phase = self.turn, P_CONFIRM
        else:
            self._say("Nobody takes the offer")
            self._close_trade()

    def _do_trade(self, q):
        p = self.turn
        give, ng, get, nr = self.offer
        self._move(p, give, -ng); self._move(q, give, ng)
        self._move(q, get, -nr); self._move(p, get, nr)
        self._say(f"{COLORS[p]} trades with {COLORS[q]}")
        self._close_trade()

    def _close_trade(self):
        self.offer, self.accepted, self.to_ask = None, [], []
        self.actor, self.phase = self.turn, P_MAIN

    # ---- observation, always from the acting player's point of view ----
    def _static_obs(self):
        o = np.zeros(OBS_SIZE, np.float32)
        hx = o[:O_NODE].reshape(NH, FH)
        nd = o[O_NODE:O_EDGE].reshape(NN, FN)
        for h in range(NH):
            hx[h, self.hex_res[h]] = 1
            if self.hex_num[h]:
                hx[h, 6] = PIPS[self.hex_num[h]] / 5
                hx[h, 8 + _NUM_SLOT[self.hex_num[h]]] = 1
        for v in range(NN):
            if self.node_port[v] >= 0:
                nd[v, 8 + self.node_port[v]] = 1
            nd[v, 15:20] = np.array(self.node_pips[v]) / 5
        nd[:, 14] = 1                                    # free to build on
        o[O_EDGE + 4:O_GLOB:FE] = 1
        return o

    def observe(self, out):
        """Write the acting player's observation into the float32 array `out`."""
        p, n = self.actor, self.n
        out[:] = self._static
        out[self.robber * FH + 7] = 1
        for q in range(n):                               # an empty board is the starting point
            k = (q - p) % n
            for v in self.houses[q]:
                base = O_NODE + v * FN
                out[base + k * 2 + self.node_level[v] - 1] = 1
                out[base + 14] = 0
                for u in NODE_NBRS[v]:
                    out[O_NODE + u * FN + 14] = 0
            for e in self.roads[q]:
                out[O_EDGE + e * FE + 4] = 0
                out[O_EDGE + e * FE + k] = 1
        g = []
        for k in range(4):
            if k >= n:
                g += [0.0] * PLAYER_FEATS
                continue
            q = (p + k) % n
            total = sum(self.hand[q])
            cards = self.hand[q] if (k == 0 or self.belief is None) else self.belief[p][q]
            g += [1.0, self.public_vp(q) / self.target]
            g += [c / 5 for c in cards]
            g += [total / 10, (sum(self.dev[q]) + sum(self.dev_new[q])) / 5, self.knights[q] / 5,
                  self.settle_left[q] / 5, self.city_left[q] / 4, self.road_left[q] / 15,
                  self.road_len[q] / 10, float(self.lr_holder == q), float(self.la_holder == q),
                  float(total > self.safe_hand)]
            g += [float(x) for x in self.ports[q]]
        g += [x / 2 for x in self.dev[p]]
        g += [x / 2 for x in self.dev_new[p]]
        g += [self.vp(p) / self.target]
        g += [b / 19 for b in self.bank]
        g += [len(self.deck) / 25]
        g += [float(self.phase == i) for i in range(NUM_PHASES)]
        g += [float(self.dev_played), float(self.rolled), min(1.0, self.turns / self.max_turns), float(n == 4),
              self.discard_left[p] / 5, self.free_roads / 2, len(self.offers_made) / MAX_OFFERS]
        g += [float((self.turn - p) % n == k) for k in range(4)]
        give, get = [0.0] * 5, [0.0] * 5
        if self.offer:
            give[self.offer[0]] = self.offer[1] / 2
            get[self.offer[2]] = self.offer[3] / 2
        g += give + get
        acc = [0.0] * 4
        for q in self.accepted:
            acc[(q - p) % n] = 1.0
        g += acc
        out[O_GLOB:] = g


def tile(g, h):
    return "desert" if g.hex_res[h] == 5 else f"{RES[g.hex_res[h]]} {g.hex_num[h]}"


def place(g, hexes):
    return " / ".join(tile(g, h) for h in hexes)


def describe(g, a):
    """What an action does, in plain words."""
    if a < A_CITY:
        v = a - A_SETTLE
        port = g.node_port[v]
        port = "" if port < 0 else ", 3:1 harbor" if port == 5 else f", {RES[port]} harbor"
        return f"Settlement at {place(g, NODE_HEXES[v])}{port}"
    if a < A_ROAD: return f"City at {place(g, NODE_HEXES[a - A_CITY])}"
    if a < A_ROBBER:
        e = a - A_ROAD
        return f"Road {'between' if len(EDGE_HEXES[e]) > 1 else 'along'} {' and '.join(tile(g, h) for h in EDGE_HEXES[e])}"
    if a < A_ROLL: return f"Robber to {tile(g, a - A_ROBBER)}"
    if a == A_ROLL: return "Roll the dice"
    if a == A_END: return "End turn"
    if a == A_BUYDEV: return "Buy a development card"
    if a == A_KNIGHT: return "Play a knight"
    if a == A_ROADB: return "Play road building"
    if a < A_MONO:
        x, y = PLENTY_PAIRS[a - A_PLENTY]
        return f"Year of plenty: {RES[x]} + {RES[y]}"
    if a < A_BANK: return f"Monopoly on {RES[a - A_MONO]}"
    if a < A_DISCARD:
        x, y = SWAPS[a - A_BANK]
        return f"Bank: {g.rate(g.actor, x)} {RES[x]} for 1 {RES[y]}"
    if a < A_STEAL: return f"Discard {RES[a - A_DISCARD]}"
    if a < A_OFFER: return f"Steal from {COLORS[(g.actor + 1 + a - A_STEAL) % g.n]}"
    if a < A_ACCEPT:
        x, nx, y, ny = OFFERS[a - A_OFFER]
        return f"Offer {nx} {RES[x]} for {ny} {RES[y]}"
    if a == A_ACCEPT: return "Accept the trade"
    if a == A_REJECT: return "Decline the trade"
    if a < A_CANCEL: return f"Trade with {COLORS[(g.actor + 1 + a - A_CONFIRM) % g.n]}"
    return "Withdraw the offer"
