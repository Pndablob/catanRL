"""Parallel training games in worker processes. Never imports torch, to keep workers light."""
import multiprocessing as mp
import random
import signal
import traceback

import numpy as np

from bots import heuristic_action
from engine import *


LEARNER, FROZEN, SCRIPTED = 0, 1, 2


class Env:
    """One game that restarts itself. Forced moves and scripted seats are played internally."""

    def __init__(self, n, rng, pool_frac, bot_frac):
        self.n, self.rng, self.pool_frac, self.bot_frac = n, rng, pool_frac, bot_frac
        self.reset()

    def reset(self):
        self.g = Game(self.n, self.rng)
        u = self.rng.random()
        self.kind = (FROZEN if u < self.pool_frac else
                     SCRIPTED if u < self.pool_frac + self.bot_frac else LEARNER)
        self.seats = [LEARNER] * self.n
        if self.kind != LEARNER:
            for s in self.rng.sample(range(self.n), self.n // 2):
                self.seats[s] = self.kind
        self._advance()

    def _advance(self):
        g = self.g
        while g.phase != P_OVER:
            if self.seats[g.actor] == SCRIPTED:
                g.step(heuristic_action(g, self.rng))
                continue
            self.actions = g.legal()
            if len(self.actions) > 1:
                return
            g.step(self.actions[0])

    def _potential(self):
        v = [self.g.vp(p) for p in range(self.n)]
        s = sum(v)
        return [0.5 * (x - (s - x) / (self.n - 1)) / self.g.target for x in v]

    def step(self, action, shaping):
        """Returns (reward for each seat, info if the game just ended else None)."""
        before = self._potential()
        self.g.step(action)
        self._advance()
        rew = [shaping * (b - a) for a, b in zip(before, self._potential())]
        g = self.g
        if g.phase != P_OVER:
            return rew, None
        for p in range(self.n):
            rew[p] += 1.0 if p == g.winner else -1.0 / (self.n - 1)
        won = g.winner >= 0 and self.seats[g.winner] == LEARNER
        info = (self.kind, won, g.turns, g.winner < 0)
        self.reset()
        return rew, info


ARRAYS = [("obs", "f", OBS_SIZE), ("mask", "B", NUM_ACTIONS), ("act", "i", 0), ("rew", "f", 4),
          ("done", "B", 0), ("actor", "B", 0), ("ctrl", "B", 0)]
_DT = {"f": np.float32, "B": np.uint8, "i": np.int32}


def _views(raw, N):
    return {k: np.frombuffer(raw[k], _DT[t]).reshape((N, d) if d else (N,)) for k, t, d in ARRAYS}


def _worker(conn, raw, N, lo, hi, n, seed, pool_frac, bot_frac, shaping):
    signal.signal(signal.SIGINT, signal.SIG_IGN)         # the parent handles Ctrl-C
    try:
        A = _views(raw, N)
        envs = [Env(n, random.Random(seed * 1000003 + i), pool_frac, bot_frac) for i in range(lo, hi)]

        def publish(i, env):
            env.g.observe(A["obs"][i])
            m = A["mask"][i]
            m[:] = 0
            m[env.actions] = 1
            A["actor"][i] = env.g.actor
            A["ctrl"][i] = env.seats[env.g.actor]

        for i, env in enumerate(envs, lo):
            publish(i, env)
        conn.send([])
        while conn.recv():
            infos = []
            for i, env in enumerate(envs, lo):
                rew, info = env.step(int(A["act"][i]), shaping.value)
                A["rew"][i, :n] = rew
                A["done"][i] = info is not None
                if info:
                    infos.append(info)
                publish(i, env)
            conn.send(infos)
    except (EOFError, BrokenPipeError):
        pass
    except Exception:
        try:
            conn.send(traceback.format_exc())
        except OSError:
            pass


class VecEnv:
    def __init__(self, n, N, workers, seed, pool_frac, bot_frac):
        ctx = mp.get_context("spawn")
        raw = {k: ctx.RawArray(t, N * (d or 1)) for k, t, d in ARRAYS}
        self.a = _views(raw, N)
        self.shaping = ctx.RawValue("d", 1.0)
        self.conns, self.procs = [], []
        cuts = np.linspace(0, N, min(workers, N) + 1).astype(int)
        for lo, hi in zip(cuts[:-1], cuts[1:]):
            mine, theirs = ctx.Pipe()
            p = ctx.Process(target=_worker, daemon=True,
                            args=(theirs, raw, N, int(lo), int(hi), n, seed, pool_frac, bot_frac, self.shaping))
            p.start()
            theirs.close()
            self.conns.append(mine)
            self.procs.append(p)
        self._gather()

    def _gather(self):
        out = []
        for c in self.conns:
            r = c.recv()
            if isinstance(r, str):
                raise RuntimeError("Environment worker crashed:\n" + r)
            out += r
        return out

    def step(self, actions):
        self.a["act"][:] = actions
        for c in self.conns:
            c.send(True)
        return self._gather()

    def close(self):
        for c in self.conns:
            c.close()
        for p in self.procs:
            p.join(timeout=2)
            if p.is_alive():
                p.terminate()
