"""Finds the fastest way to run the network on this GPU, at the start of training.

The choices only change how the same calculation is carried out. Each one is checked against
the exact result first and dropped if it doesn't match.
"""
import contextlib
import importlib.util
import math
import time

import torch

from model import Norm


class Runner:
    """Calls the network, with compiled blocks for the batch sizes they were prepared for."""

    def __init__(self, net):
        self.net, self.blocks, self.sizes = net, None, set()

    def __call__(self, obs, mask):
        return self.net(obs, mask, self.blocks if len(obs) in self.sizes else None)

    def compile(self, sizes):
        # only the blocks: they are nearly all the work, and compiling the rest gave wrong gradients in tests
        self.blocks, self.sizes = [torch.compile(b) for b in self.net.blocks], set(sizes)


def _learn(run, obs, mask, amp, share=1.0):
    with amp():
        lp, v = run(obs.float(), mask)
    (((lp.exp() * lp).sum(-1).mean() + v.square().mean()) * share).backward()


def _gradient(net):
    return [torch.zeros_like(p) if p.grad is None else p.grad.detach().float().clone() for p in net.parameters()]


def _error(run, size, obs, mask, amp):
    """How far each layer's gradient is from the exact one, for the typical layer and the worst
    tenth: 0 is perfect, 1 is useless. Exact means the plain network in full precision."""
    net, light, Norm.light = run.net, Norm.light, False
    net.zero_grad(set_to_none=True)
    for o, m in zip(obs[:size].split(128), mask[:size].split(128)):
        _learn(net, o, m, contextlib.nullcontext, len(o) / size)
    exact = _gradient(net)
    Norm.light = light
    net.zero_grad(set_to_none=True)
    _learn(run, obs[:size], mask[:size], amp)
    got = _gradient(net)
    net.zero_grad(set_to_none=True)
    floor = 1e-5 * torch.stack([g.norm() for g in exact]).norm()     # ignore gradients that are really zero
    off = torch.stack([(a - b).norm() / (a.norm() + floor) for a, b in zip(exact, got)])
    if not off.isfinite().all():
        return [math.inf, math.inf]
    return torch.quantile(off, torch.tensor([0.5, 0.9], device=off.device)).tolist()


def _speed(run, size, obs, mask, amp, dev, seconds=1.5):
    """Positions learned from per second, in pieces of this size."""
    obs, mask = obs[:size], mask[:size]
    sync = torch.cuda.synchronize if dev.type == "cuda" else lambda: None
    for _ in range(3):
        _learn(run, obs, mask, amp)
    sync()
    t, k = time.time(), 0
    while time.time() - t < seconds or k < 3:
        for _ in range(3):
            _learn(run, obs, mask, amp)
        k += 3
        sync()
    return size * k / (time.time() - t)


def tune(net, dev, amp, minibatch, play_size, obs, mask):
    """Returns a Runner and the size of the pieces to learn in."""
    run = Runner(net)
    n = minibatch // len(obs) + 1
    obs, mask = obs.repeat(n, 1)[:minibatch], mask.repeat(n, 1)[:minibatch]
    sizes = [minibatch // k for k in (8, 4, 2, 1) if minibatch % k == 0 and minibatch // k >= 64] or [minibatch]
    cuda = dev.type == "cuda"
    print("Finding the fastest settings for this GPU...", flush=True)

    usual = {}

    def attempt(label, size):
        """Speed, or 0 if it does not work or leaves too little memory."""
        try:
            if cuda:
                torch.cuda.empty_cache()
            error = _error(run, size, obs, mask, amp)
            if size not in usual:                        # the plain network at this size sets the standard
                light, Norm.light = Norm.light, False
                usual[size] = _error(Runner(net), size, obs, mask, amp)
                Norm.light = light
            if math.isinf(error[0]) or not all(e <= max(0.1, 1.5 * u) for e, u in zip(error, usual[size])):
                print(f"  {label:44s} gives wrong results here, not used", flush=True)
                return 0
            speed = _speed(run, size, obs, mask, amp, dev)
            if cuda and torch.cuda.mem_get_info(dev)[0] < 0.08 * torch.cuda.get_device_properties(dev).total_memory:
                print(f"  {label:44s} {speed:8,.0f} positions/s, but it needs too much memory", flush=True)
                return 0
            print(f"  {label:44s} {speed:8,.0f} positions/s", flush=True)
            return speed
        except Exception as e:                           # try the next option instead
            print(f"  {label:44s} not possible ({type(e).__name__}: {(str(e).splitlines() or [''])[0][:90]})", flush=True)
            return 0
        finally:
            net.zero_grad(set_to_none=True)

    Norm.light = False
    size = sizes[0]
    first = best = attempt(f"as before, pieces of {size}", size)
    Norm.light = True
    speed = attempt("lighter normalization", size)
    if speed > best * 1.02:
        best = speed
    else:
        Norm.light = False
    for s in sizes[1:]:
        speed = attempt(f"pieces of {s}", s)
        if not speed:
            break
        if speed > best * 1.02:
            best, size = speed, s
    if importlib.util.find_spec("triton") or not cuda:
        print("  compiling the network, which can take a few minutes the first time...", flush=True)
        try:
            run.compile({size})
        except Exception as e:
            print(f"  compiling is not possible ({type(e).__name__})", flush=True)
        else:
            speed = attempt(f"compiled, pieces of {size}", size)
            if speed > best * 1.02:
                best = speed
                try:                                     # prepare the version used while playing too
                    k = play_size // len(obs) + 1
                    o, m = obs.repeat(k, 1)[:play_size].float(), mask.repeat(k, 1)[:play_size]
                    with torch.inference_mode(), amp():
                        want = net(o, m)
                        run.sizes = {size, play_size}
                        got = run(o, m)
                    if (want[0].exp() - got[0].exp()).abs().max() > 0.05 or (want[1] - got[1]).abs().max() > 0.1:
                        run.sizes = {size}
                except Exception:
                    run.sizes = {size}
            else:
                run.blocks, run.sizes = None, set()
    else:
        print("  compiled: not tried, because Triton isn't installed (pip install triton-windows, or triton on Linux)", flush=True)
    if cuda:
        torch.cuda.empty_cache()
    if not best:                                         # nothing worked: small pieces, plain network
        return run, max(64, size // 2)
    print(f"Learning will run {best / first:.2f} times as fast as before.\n" if first else "", end="", flush=True)
    return run, size
