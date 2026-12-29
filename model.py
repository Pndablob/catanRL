"""The network, checkpoint loading, and playing games with a trained agent."""
import io
import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from engine import *
from files import replace


def _links(lists, size):
    """Which of `size` things each row is next to, as a 0/1 matrix. Multiplying by it adds up
    the neighbors, which trains much faster than picking them out one by one."""
    m = torch.zeros(len(lists), size)
    for i, x in enumerate(lists):
        m[i, list(x)] = 1
    return m

class Norm(nn.LayerNorm):
    """Layer normalization that can stay in half precision during training, saving conversions."""
    light = False

    def forward(self, x):
        if not (Norm.light and x.dtype == torch.bfloat16):
            return super().forward(x)
        with torch.autocast(x.device.type, enabled=False):
            return F.layer_norm(x, self.normalized_shape, self.weight.to(x.dtype), self.bias.to(x.dtype), self.eps)


def _mlp(d):
    return nn.Sequential(Norm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

class GraphBlock(nn.Module):
    """Residual message passing: corners <-> edges <-> hexes <-> global token."""

    def __init__(self, d):
        super().__init__()
        self.e_n, self.e_g = nn.Linear(d, d), nn.Linear(d, d)
        self.h_n, self.h_g = nn.Linear(d, d), nn.Linear(d, d)
        self.n_e, self.n_h, self.n_g = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)
        self.g_in = nn.Linear(5 * d, d)
        self.fe, self.fh, self.fn, self.fg = _mlp(d), _mlp(d), _mlp(d), _mlp(d)

    def forward(self, h, v, e, g, ix):
        gg = g.unsqueeze(1)
        e = e + self.fe(e + self.e_n(ix.edge_nodes @ v) + self.e_g(gg))
        h = h + self.fh(h + self.h_n(ix.hex_nodes @ v) + self.h_g(gg))
        v = v + self.fn(v + self.n_e(ix.node_edges @ e)
                        + self.n_h(ix.node_hexes @ h) + self.n_g(gg))
        pooled = torch.cat([g, h.mean(1), v.mean(1), v.amax(1), e.mean(1)], -1)
        g = g + self.fg(self.g_in(pooled))
        return h, v, e, g

class CatanNet(nn.Module):
    def __init__(self, dim=128, layers=5):
        super().__init__()
        self.cfg = dict(dim=dim, layers=layers)
        d = dim
        self.in_h, self.in_n = nn.Linear(FH, d), nn.Linear(FN, d)
        self.in_e = nn.Linear(FE, d)
        self.in_g = nn.Sequential(nn.Linear(FG, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.blocks = nn.ModuleList(GraphBlock(d) for _ in range(layers))
        self.norm_h, self.norm_n = Norm(d), Norm(d)
        self.norm_e, self.norm_g = Norm(d), Norm(d)
        self.pi_n, self.pi_e, self.pi_h = nn.Linear(d, 2), nn.Linear(d, 1), nn.Linear(d, 1)
        self.pi_g = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, NUM_GLOBAL_ACTIONS))
        self.val = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, 1))
        for layer in (self.pi_n, self.pi_e, self.pi_h, self.pi_g[-1], self.val[-1]):
            nn.init.normal_(layer.weight, std=0.01)
            nn.init.zeros_(layer.bias)
        self.register_buffer("edge_nodes", _links(EDGES, NN), persistent=False)
        self.register_buffer("hex_nodes", _links(HEX_NODES, NN), persistent=False)
        self.register_buffer("node_edges", _links(NODE_EDGES, NE), persistent=False)
        self.register_buffer("node_hexes", _links(NODE_HEXES, NH), persistent=False)

    def forward(self, obs, mask, blocks=None):
        """obs [B, OBS_SIZE], mask [B, NUM_ACTIONS] bool -> log-probabilities, values.
        `blocks` can stand in for self.blocks (compiled ones, see tune.py)."""
        B = obs.shape[0]
        h = self.in_h(obs[:, :O_NODE].view(B, NH, FH))
        v = self.in_n(obs[:, O_NODE:O_EDGE].view(B, NN, FN))
        e = self.in_e(obs[:, O_EDGE:O_GLOB].view(B, NE, FE))
        g = self.in_g(obs[:, O_GLOB:])
        for block in blocks or self.blocks:
            h, v, e, g = block(h, v, e, g, self)
        g = self.norm_g(g)
        pn = self.pi_n(self.norm_n(v))
        logits = torch.cat([pn[..., 0], pn[..., 1], self.pi_e(self.norm_e(e)).squeeze(-1),
                            self.pi_h(self.norm_h(h)).squeeze(-1), self.pi_g(g)], 1).float()
        logits = logits.masked_fill(~mask, -1e9)
        return F.log_softmax(logits, -1), self.val(g).squeeze(-1).float()


def pick_device(name="auto"):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


WEIGHTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights")


def weights_path(name):
    """'mine' -> weights/mine.pt; real paths are left alone."""
    if os.path.dirname(name):
        return name
    return os.path.join(WEIGHTS, name if name.endswith(".pt") else name + ".pt")


def load_checkpoint(path):
    with open(weights_path(path), "rb") as f:            # let go of the file at once, so training can replace it
        data = io.BytesIO(f.read())
    ck = torch.load(data, map_location="cpu", weights_only=True)
    if ck.get("obs") != OBS_SIZE or ck.get("actions") != NUM_ACTIONS:
        raise ValueError(f"{path} was made by an incompatible version of this project")
    return ck


def recover(path):
    """If a save was cut off between writing and replacing, finish it."""
    tmp = path + ".tmp"
    if not os.path.exists(tmp):
        return
    try:
        new = load_checkpoint(tmp)
        old = load_checkpoint(path) if os.path.exists(path) else None
    except Exception:                                    # incomplete: leave everything as it is
        return
    if old is None or (new["steps"] > old["steps"] and new["players"] == old["players"]):
        replace(tmp, path)
        print(f"Recovered an unfinished save of {os.path.basename(path)[:-3]}", flush=True)


def win_estimate(value, n):
    """Convert the critic's value (+1 win, -1/(n-1) loss) to a win probability."""
    lose = -1 / (n - 1)
    return np.clip((np.asarray(value) - lose) / (1 - lose), 0, 1)


class NetPolicy:
    """The network on its own: picks moves straight from what it learned."""

    def __init__(self, weights=None, device="cpu", temperature=0.25, net=None):
        self.device, self.temperature, self.players = torch.device(device), temperature, None
        if net is not None:
            self.net = net
        elif weights:
            ck = load_checkpoint(weights)
            self.net, self.players = CatanNet(**ck["cfg"]), ck["players"]
            self.net.load_state_dict(ck["model"])
        else:
            self.net = CatanNet()
        self.net.to(self.device).eval()

    def evaluate(self, games, legals=None):
        """(log-probability of every action, value) as numpy arrays, one row per game."""
        obs = np.zeros((len(games), OBS_SIZE), np.float32)
        mask = np.zeros((len(games), NUM_ACTIONS), bool)
        for i, g in enumerate(games):
            g.observe(obs[i])
            mask[i, legals[i] if legals else g.legal()] = True
        with torch.inference_mode():
            lp, v = self.net(torch.from_numpy(obs).to(self.device), torch.from_numpy(mask).to(self.device))
        return lp.cpu().numpy(), v.cpu().numpy()

    def pick(self, lp, temperature=None):
        t = self.temperature if temperature is None else temperature
        if t <= 0:
            return lp.argmax(-1).tolist()
        return (lp / t + np.random.gumbel(size=lp.shape)).argmax(-1).tolist()

    def act(self, games):
        return self.pick(self.evaluate(games)[0])


def play_match(A, B, n, games, seed=0, parallel=64):
    """A in one rotating seat against B in all others. Returns wins of A, games
    decided, A's average points and the best opponent's average points."""
    rng = random.Random(seed)
    act = lambda pol, gs: pol.act(gs) if hasattr(pol, "act") else [pol(g, rng) for g in gs]
    started = wins = decided = ours = theirs = 0
    live = []
    while live or started < games:
        while started < games and len(live) < parallel:
            live.append((Game(n, random.Random(rng.random())), started % n))
            started += 1
        for pol, mine in ((A, True), (B, False)):
            todo = [g for g, seat in live if g.phase != P_OVER and (g.actor == seat) == mine]
            if todo:
                for g, a in zip(todo, act(pol, todo)):
                    g.step(a)
        rest = []
        for g, seat in live:
            if g.phase == P_OVER:
                decided += g.winner >= 0
                wins += g.winner == seat
                ours += g.vp(seat)
                theirs += max(g.vp(q) for q in range(n) if q != seat)
            else:
                rest.append((g, seat))
        live = rest
    return wins, decided, ours / games, theirs / games
