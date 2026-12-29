"""PPO self-play training loop. Run it through train.py."""
import csv
import json
import math
import os
import random
import signal
import sys
import time
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from bots import heuristic_action, random_action
from engine import *
from envs import FROZEN, LEARNER, SCRIPTED, VecEnv
from files import replace
from model import CatanNet, NetPolicy, Norm, load_checkpoint, pick_device, play_match, recover, weights_path
from tune import Runner, tune


def compute_gae(val, rew, done, actor, learner, gamma, lam):
    """
    Advantages for interleaved multi-player trajectories. val/done/actor/learner are [T, N],
    rew is [T, N, 4]. A seat's next state is its own next decision. Its last decision in the
    window has no successor unless the game ended, so it is used as a bootstrap value only.
    """
    T, N = val.shape
    ix = np.arange(N)
    adv = np.zeros((T, N), np.float32)
    ok = np.zeros((T, N), bool)
    nv, na, acc = (np.zeros((N, 4), np.float32) for _ in range(3))
    known = np.zeros((N, 4), bool)
    for t in range(T - 1, -1, -1):
        d = done[t].astype(bool)
        nv[d] = na[d] = acc[d] = 0
        known[d] = True
        acc += rew[t]
        a, L = actor[t], learner[t]
        delta = acc[ix, a] + gamma * nv[ix, a] - val[t]
        good = L & known[ix, a]
        adv[t] = np.where(good, delta + gamma * lam * na[ix, a], 0)
        ok[t] = good
        i, s = ix[L], a[L]
        nv[i, s] = val[t][L]
        na[i, s] = adv[t][L]
        acc[i, s] = 0
        known[i, s] = True
    return adv, adv + val, ok


def train(args):
    dev = pick_device(args.device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        sys.exit("Training needs a GPU, and PyTorch can't see one. Install its CUDA build from pytorch.org.")
    n, N, T = args.players, args.envs, args.horizon
    out = weights_path(args.out or f"catan{n}p")
    name = os.path.basename(out)[:-3]
    folder = os.path.join(os.path.dirname(out), "training")
    os.makedirs(folder, exist_ok=True)
    state, log_path = os.path.join(folder, name + ".pt"), os.path.join(folder, name + ".csv")
    source = weights_path(args.resume) if args.resume else out if os.path.exists(out) and not args.fresh else None
    ck = None
    if source:
        recover(source)
        if not os.path.exists(source):
            sys.exit(f"Can't find {source}")
        ck = load_checkpoint(source)
        if ck["players"] != n:
            sys.exit(f"{args.resume or name} was trained for {ck['players']} players")
        extra = os.path.join(os.path.dirname(source), "training", os.path.basename(source))
        if os.path.exists(extra):                        # optimizer and earlier versions
            more = torch.load(extra, map_location="cpu", weights_only=True)
            kept = [x["exp_avg"].shape for _, x in sorted(more["opt"]["state"].items())]
            fits = len(kept) == len(ck["model"]) and all(a == b.shape for a, b in zip(kept, ck["model"].values()))
            if more["steps"] <= ck["steps"] and fits:
                ck.update(opt=more["opt"], pool=more["pool"])
    if source is None or os.path.abspath(source) != os.path.abspath(out):
        if os.path.exists(out) and not args.fresh:
            sys.exit(f"{out} already exists. Pick another --out name, or add --fresh to set it aside.")
        for f in (out, state, log_path):                 # set an old run aside, never delete it
            if os.path.exists(f):
                replace(f, f + time.strftime(".old-%Y%m%d-%H%M%S"))
    seed = args.seed if args.seed is not None else int(time.time()) % 100000
    torch.manual_seed(seed)
    workers = args.workers or max(1, (os.cpu_count() or 2) - 1)
    print(f"Starting {workers} workers with {N} games...")
    env = VecEnv(n, N, workers, seed, args.pool_frac, args.bot_frac)

    if dev.type == "cuda":
        torch.set_float32_matmul_precision("high")
        print("Training on", torch.cuda.get_device_name(dev))
    net = CatanNet(**(ck["cfg"] if ck else dict(dim=args.dim, layers=args.layers))).to(dev)
    frozen = CatanNet(**net.cfg).to(dev).eval()
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, eps=1e-5, weight_decay=1e-4)
    it = steps = 0
    pool = []
    if ck:
        net.load_state_dict(ck["model"])
        if "opt" in ck:
            opt.load_state_dict(ck["opt"])
        it, steps, pool = ck["iter"], ck["steps"], ck.get("pool", [])
        print(f"Continuing {os.path.basename(source)[:-3]} at iteration {it}, {steps / 1e6:.1f}M decisions")
    print(f"Network: {sum(p.numel() for p in net.parameters()) / 1e6:.2f}M parameters")
    bf16 = args.tune or dev.type == "cuda" and torch.cuda.is_bf16_supported()
    amp = lambda: torch.autocast(dev.type, dtype=torch.bfloat16, enabled=bf16)
    snapshot = lambda: {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    def write(data, to):
        """A save that fails must not end the run: the next one may work."""
        try:
            torch.save(data, to + ".tmp")
            return replace(to + ".tmp", to)
        except OSError as e:
            print(f"WARNING: could not save {to}: {e}", flush=True)

    def save(to=out):
        saved = write(dict(model=snapshot(), cfg=net.cfg, players=n, iter=it, steps=steps,
                   obs=OBS_SIZE, actions=NUM_ACTIONS), to)
        if to == out:
            write(dict(steps=steps, opt=opt.state_dict(), pool=pool), state)
        return saved

    partners = [NetPolicy(f, dev).net for f in args.opponents]
    bench = {"heuristic": heuristic_action, "random": random_action}.get(args.benchmark)
    bench = bench or NetPolicy(args.benchmark, dev)
    bench_name = {"heuristic": "the scripted bot", "random": "the random bot"}.get(args.benchmark, args.benchmark)
    start, begun, last_eval = steps, time.time(), 0.0
    pace = deque(maxlen=30)                              # (time, decisions) after each recent round

    def progress():
        """0 at the start of the run, 1 when it is time to stop."""
        if args.minutes:
            return (time.time() - begun) / 60 / args.minutes
        if args.more:
            return (steps - start) / args.more
        return steps / args.steps

    def time_left():
        """Minutes to go, from the pace of the last rounds (measuring included)."""
        if args.minutes:
            return max(0.0, args.minutes - (time.time() - begun) / 60)
        (t_old, s_old), goal = pace[0], start + args.more if args.more else args.steps
        return max(0.0, goal - steps) * (time.time() - t_old) / max(1, steps - s_old) / 60

    def tell(**what):
        """One line for the Train tab."""
        if args.gui:
            print("@" + json.dumps(dict(minutes=(time.time() - begun) / 60, steps=steps, **what)), flush=True)

    def evaluate():
        net.eval()
        w, _, ours, theirs = play_match(NetPolicy(net=net, device=dev), bench, n, args.eval_games, seed=it)
        score = w / args.eval_games
        print(f"  >> wins {100 * score:.0f}% of {args.eval_games} games against {bench_name} (even = {fair}), "
              f"average points {ours:.1f} to {theirs:.1f}", flush=True)
        tell(score=score, error=1.96 * (max(score * (1 - score), 0.25 / args.eval_games) / args.eval_games) ** 0.5,
             ours=ours, theirs=theirs)
        return score

    o_buf = torch.zeros(T, N, OBS_SIZE, dtype=torch.float16, device=dev)
    m_buf = torch.zeros(T, N, NUM_ACTIONS, dtype=torch.bool, device=dev)
    a_buf = torch.zeros(T, N, dtype=torch.long, device=dev)
    l_buf = torch.zeros(T, N, device=dev)
    v_buf = torch.zeros(T, N, device=dev)
    rew = np.zeros((T, N, 4), np.float32)
    done, actor, ctrl = (np.zeros((T, N), np.uint8) for _ in range(3))

    new_log = not (ck and os.path.exists(log_path))
    log_file = open(log_path, "w" if new_log else "a", newline="")
    log = csv.writer(log_file)
    if new_log:
        log.writerow("iter steps sps turns entropy value_loss kl win_vs_frozen win_vs_bot eval_score".split())
    if dev.type == "cuda" or args.tune:
        run, chunk = tune(net, dev, amp, args.minibatch, N, torch.from_numpy(env.a["obs"]).to(dev).half(),
                          torch.from_numpy(env.a["mask"]).to(dev).bool())
    else:
        run, chunk = Runner(net), min(args.minibatch, 256)
    begun = time.time()                                  # the clock starts after the preparation
    skipped = 0
    recent = {FROZEN: [], SCRIPTED: []}
    turns = []
    fair = {2: "50%", 4: "25%"}[n]
    try:
        last_eval = time.time()
        evaluate()
        eval_took, last_eval = time.time() - last_eval, time.time()
        pace.append((time.time(), steps))
        while progress() < 1 and not (args.stop_file and os.path.exists(args.stop_file)):
            t0 = time.time()
            frac = progress()
            for group in opt.param_groups:
                group["lr"] = args.lr * max(0.1, 1 - frac)
            env.shaping.value = max(0.0, 1 - steps / args.shaping_steps) if args.shaping_steps else 0.0
            pick = random.choice(partners + pool) if partners or pool else net.state_dict()
            rival = pick if isinstance(pick, nn.Module) else frozen
            if rival is frozen:
                frozen.load_state_dict(pick)

            # ---- play ----
            net.eval()
            for t in range(T):
                A = env.a
                obs = torch.from_numpy(A["obs"]).to(dev)
                mask = torch.from_numpy(A["mask"]).to(dev).bool()
                actor[t], ctrl[t] = A["actor"], A["ctrl"]
                with torch.inference_mode(), amp():
                    lp, v = run(obs, mask)
                    fz = np.flatnonzero(ctrl[t] == FROZEN)
                    if len(fz):
                        fi = torch.from_numpy(fz).to(dev)
                        lp[fi] = rival(obs[fi], mask[fi])[0]
                    a = torch.multinomial(lp.exp(), 1)
                o_buf[t], m_buf[t], v_buf[t] = obs, mask, v
                a_buf[t], l_buf[t] = a.squeeze(1), lp.gather(1, a).squeeze(1)
                infos = env.step(a_buf[t].cpu().numpy())
                rew[t], done[t] = env.a["rew"], env.a["done"]
                for kind, won, length, _ in infos:
                    turns.append(length)
                    if kind in recent:
                        recent[kind].append(won)

            # ---- learn ----
            played = time.time() - t0
            adv, ret, ok = compute_gae(v_buf.cpu().numpy(), rew, done, actor.astype(int),
                                       ctrl == LEARNER, args.gamma, args.lam)
            idx = torch.from_numpy(np.flatnonzero(ok.ravel())).to(dev)
            adv = torch.from_numpy(adv.ravel()).to(dev)
            ret = torch.from_numpy(ret.ravel()).to(dev)
            adv = (adv - adv[idx].mean()) / (adv[idx].std() + 1e-8)
            O, M = o_buf.flatten(0, 1), m_buf.flatten(0, 1)
            Ac, Lo = a_buf.flatten(), l_buf.flatten()
            stats = []

            def learn(c, total):
                """Add the gradient of the moves c, as part of a batch of `total`."""
                with amp():
                    lp, v = run(O[c].float(), M[c])
                logp = lp.gather(1, Ac[c].unsqueeze(1)).squeeze(1)
                diff = logp - Lo[c]
                ratio = diff.exp()
                pg = -torch.min(adv[c] * ratio, adv[c] * ratio.clamp(1 - args.clip, 1 + args.clip)).mean()
                vl = F.mse_loss(v, ret[c])
                ent = -(lp.exp() * lp).sum(-1).mean()
                share = len(c) / total
                ((pg + 0.5 * vl - args.entropy * ent) * share).backward()
                return torch.stack([ent, vl, ((ratio - 1) - diff).mean()]).detach() * share

            for _ in range(args.epochs):
                for b in idx[torch.randperm(len(idx), device=dev)].split(args.minibatch):
                    if len(b) < 2:
                        continue
                    while True:                          # in smaller pieces if memory runs out
                        try:
                            opt.zero_grad(set_to_none=True)
                            stat = sum(learn(c, len(b)) for c in (b.split(chunk) if len(b) % chunk == 0 else b.chunk(math.ceil(len(b) / chunk))))
                            break
                        except torch.cuda.OutOfMemoryError:
                            if chunk <= 64:
                                raise
                        chunk //= 2
                        opt.zero_grad(set_to_none=True)
                        torch.cuda.empty_cache()
                        print(f"The GPU ran out of memory. Continuing with pieces of {chunk}.", flush=True)
                    if not nn.utils.clip_grad_norm_(net.parameters(), 0.5).isfinite():
                        # never let an invalid step into the weights
                        opt.zero_grad(set_to_none=True)
                        skipped += 1
                        run.blocks, run.sizes, Norm.light = None, set(), False
                        print("WARNING: skipped an invalid learning step and went back to the basic settings.", flush=True)
                        if skipped > 20:
                            raise RuntimeError("Learning keeps producing invalid numbers. The weights were not affected.")
                        continue
                    opt.step()
                    stats.append(stat)
                if stats and stats[-1][2].item() > args.target_kl:
                    break
            it += 1
            steps += N * T
            ent, vl, kl = torch.stack(stats).mean(0).tolist() if stats else (0, 0, 0)
            if it % args.pool_every == 0:
                pool.append(snapshot())
                if len(pool) > args.pool_size:
                    del pool[random.randrange(len(pool) - 1)]  # keeps a spread of old and new

            # ---- report ----
            for k in recent:
                recent[k] = recent[k][-300:]
            turns = turns[-300:]
            pct = lambda x: f"{100 * np.mean(x):.0f}%" if x else "-"
            took = time.time() - t0
            sps = N * T / took
            score = ""
            if time.time() - last_eval > max(args.eval_minutes * 60, 25 * eval_took) or progress() >= 1:
                last_eval = time.time()
                score = f"{evaluate():.3f}"
                eval_took, last_eval = time.time() - last_eval, time.time()  # keep measuring under 5% of the time
            left = time_left()
            pace.append((time.time(), steps))
            tell(left=left, speed=sps, learning=1 - played / took, turns=float(np.mean(turns)) / n if turns else None, entropy=ent, value_loss=vl,
                 past=float(np.mean(recent[FROZEN])) if recent[FROZEN] else None)
            print(f"it {it:5d} | {steps / 1e6:7.2f}M | {sps:6.0f}/s ({100 * (1 - played / took):.0f}% learning) | {int(left) // 60}h{int(left) % 60:02d}m left | turns {np.mean(turns) if turns else 0:4.0f} | "
                  f"ent {ent:.2f} | vloss {vl:.3f} | kl {kl:.4f} | wins in mixed games: "
                  f"partners {pct(recent[FROZEN])}, bot {pct(recent[SCRIPTED])}", flush=True)
            log.writerow([it, steps, int(sps), np.mean(turns) if turns else 0, ent, vl, kl,
                          pct(recent[FROZEN]), pct(recent[SCRIPTED]), score])
            log_file.flush()
            if it % args.save_every == 0:
                save()
            if args.milestone_every and it % args.milestone_every == 0:
                save(f"{out[:-3]}_{steps / 1e6:.0f}M.pt")
    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        if steps > start:
            print("Saved", save() or "nothing: see the warning above")
        log_file.close()
        env.close()
