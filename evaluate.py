"""
Measure one player against another.

    python evaluate.py --a catan2p --b heuristic
"""
import argparse
import math
import time

from bots import heuristic_action, random_action
from model import NetPolicy, pick_device, play_match


def get_policy(name, device):
    if name == "heuristic":
        return heuristic_action
    if name == "random":
        return random_action
    return NetPolicy(name, device)


def evaluate(args):
    dev = str(pick_device(args.device))
    n = args.players
    t = time.time()
    w, d, ours, theirs = play_match(get_policy(args.a, dev), get_policy(args.b, dev), n, args.games, seed=args.seed or 0)
    p = w / args.games
    err = 1.96 * math.sqrt(max(p * (1 - p), 1e-9) / args.games)
    print(f"{args.a} won {w} of {args.games} {n}-player games against {args.b}: "
          f"{100 * p:.1f}% +/- {100 * err:.1f} (even = {100 // n}%). "
          f"{args.games - d} hit the turn limit. Average points {ours:.1f} to {theirs:.1f}. {time.time() - t:.0f}s")


if __name__ == "__main__":
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--players", type=int, choices=(2, 4), default=2)
    p.add_argument("--a", required=True, help="name of a file in weights/, 'heuristic' or 'random'")
    p.add_argument("--b", default="heuristic", help="fills every other seat")
    p.add_argument("--games", type=int, default=400)
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=0)
    evaluate(p.parse_args())
