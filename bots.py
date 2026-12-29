"""Scripted players: a random one and a rule-based one (training partner and yardstick)."""
import random

from engine import *


def _node_value(g, p, v):
    have = [0] * 5
    for u in g.houses[p]:
        for r in range(5):
            have[r] += g.node_pips[u][r]
    s = 0.0
    for r in range(5):
        x = g.node_pips[v][r]
        if x:
            s += x + (1.5 if not have[r] else 0)
    port = g.node_port[v]
    if port == 5:
        s += 1
    elif port >= 0:
        s += 0.5 + 0.25 * (have[port] + g.node_pips[v][port])
    return s


def _road_value(g, p, e):
    """Value of the best settlement spot this road leads to."""
    no, best = g.node_owner, 0.0
    free = lambda v: no[v] < 0 and all(no[u] < 0 for u in NODE_NBRS[v])
    for v in EDGES[e]:
        if any(g.edge_owner[x] == p for x in NODE_EDGES[v]) or no[v] >= 0:
            continue                                     # not the new end of the road
        if free(v):
            best = max(best, _node_value(g, p, v))
        for x in NODE_EDGES[v]:
            if x != e and g.edge_owner[x] < 0:
                u = EDGES[x][0] if EDGES[x][1] == v else EDGES[x][1]
                if free(u):
                    best = max(best, 0.6 * _node_value(g, p, u))
    return best


def _goals(g, p):
    out = []
    spots = g.settle_left[p] and g.settle_spots(p)
    if spots:
        out.append(COST_SETTLE)
    if g.city_left[p] and any(g.node_level[v] == 1 for v in g.houses[p]):
        out.append(COST_CITY)
    if not spots and g.road_left[p] and g.settle_left[p] and any(_road_value(g, p, e) for e in g.road_spots(p)):
        out.append(COST_ROAD)
    if g.deck:
        out.append(COST_DEV)
    return out


def random_action(g, rng=random):
    return rng.choice(g.legal())


def heuristic_action(g, rng=random):
    L, p, n = g.legal(), g.actor, g.n
    if len(L) == 1:
        return L[0]
    h, ph = g.hand[p], g.phase
    if ph == P_SETUP_S:
        return max(L, key=lambda a: _node_value(g, p, a - A_SETTLE) + rng.random() * 0.5)
    if ph in (P_SETUP_R, P_FREEROAD):
        return max(L, key=lambda a: _road_value(g, p, a - A_ROAD) + rng.random() * 0.1)
    if ph == P_DISCARD:
        goal = (_goals(g, p) or [COST_DEV])[0]
        return max(L, key=lambda a: h[a - A_DISCARD] - 1.5 * goal[a - A_DISCARD] + rng.random() * 0.1)
    if ph == P_ROBBER:
        def threat(a):
            s = 0.0
            for v in HEX_NODES[a - A_ROBBER]:
                q = g.node_owner[v]
                if q == p:
                    s -= 2.0 * g.node_level[v]
                elif q >= 0:
                    s += g.node_level[v] * (1 + g.public_vp(q) / g.target) + 0.3 * (sum(g.hand[q]) > 0)
            return s * PIPS[g.hex_num[a - A_ROBBER]] + rng.random() * 0.1
        return max(L, key=threat)
    if ph in (P_STEAL, P_CONFIRM):
        off = A_STEAL if ph == P_STEAL else A_CONFIRM
        sign = 1 if ph == P_STEAL else -1
        c = [a for a in L if a != A_CANCEL]
        return max(c, key=lambda a: sign * g.public_vp((p + 1 + a - off) % n) + rng.random() * 0.1)
    goals = _goals(g, p)
    if ph == P_RESPOND:
        give, ng, get, nr = g.offer                      # I would receive `give` and pay `get`
        if g.public_vp(g.turn) >= g.target - 2:
            return A_REJECT
        for goal in goals[:2]:
            if h[give] < goal[give] and h[get] - nr >= goal[get]:
                return A_ACCEPT
        return A_REJECT

    S = set(L)
    if A_KNIGHT in S:
        blocked = any(g.node_owner[v] == p for v in HEX_NODES[g.robber])
        lead = max([2] + [g.knights[q] for q in range(n) if q != p])
        if blocked or (g.la_holder != p and g.knights[p] >= lead - 1):
            return A_KNIGHT
    if ph == P_PREROLL:
        return A_ROLL
    city = [a for a in L if A_CITY <= a < A_ROAD]
    if city:
        return max(city, key=lambda a: sum(g.node_pips[a - A_CITY]))
    settle = [a for a in L if a < A_CITY]
    if settle:
        return max(settle, key=lambda a: _node_value(g, p, a - A_SETTLE))
    if A_ROADB in S:
        return A_ROADB
    lack = lambda goal: sum(max(0, goal[r] - h[r]) for r in range(5))
    if any(A_PLENTY <= a < A_MONO for a in L):
        for goal in goals:
            if 1 <= lack(goal) <= 2:
                need = [r for r in range(5) for _ in range(max(0, goal[r] - h[r]))]
                pair = tuple(sorted((need * 2)[:2]))
                a = A_PLENTY + PLENTY_PAIRS.index(pair)
                if a in S:
                    return a
    if any(A_MONO <= a < A_BANK for a in L):
        seen = g.belief[p] if g.belief is not None else g.hand
        pool = [sum(seen[q][r] for q in range(n) if q != p) for r in range(5)]
        r = max(range(5), key=lambda i: pool[i])
        if pool[r] >= 3:
            return A_MONO + r
    if COST_ROAD in goals:
        roads = [a for a in L if A_ROAD <= a < A_ROBBER]
        if roads:
            best = max(roads, key=lambda a: _road_value(g, p, a - A_ROAD))
            if _road_value(g, p, best - A_ROAD) > 0:
                return best
    if A_BUYDEV in S and (goals[0] == COST_DEV or sum(h) >= 6 or rng.random() < 0.3):
        return A_BUYDEV
    for goal in goals:                                   # trade with the bank if that completes a goal
        need = lack(goal)
        spare = [(h[r] - goal[r]) // g.rate(p, r) if h[r] > goal[r] else 0 for r in range(5)]
        if need and need <= sum(spare):
            want = next(r for r in range(5) if h[r] < goal[r])
            a = A_BANK + SWAPS.index((max(range(5), key=lambda r: spare[r]), want))
            if a in S:
                return a
    if g.trading:
        for goal in goals[:2]:
            if lack(goal) == 1:
                want = next(r for r in range(5) if h[r] < goal[r])
                for r in sorted(range(5), key=lambda i: goal[i] - h[i]):
                    if r != want and h[r] > goal[r]:
                        a = A_OFFER + SWAPS.index((r, want))
                        if a in S:
                            return a
    return A_END
