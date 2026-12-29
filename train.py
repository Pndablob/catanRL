"""
Train the agent by self-play.

    python train.py                 2 players (15 VP, discard at 10+)
    python train.py --players 4     4 players (10 VP, discard at 8+)

Saves to weights/ and continues from there next time. Ctrl-C saves and stops.
The Train tab of gui.py runs this same script.
"""
import argparse

# Keep heavy imports out of module level: worker processes import this file too.


def main():
    p = argparse.ArgumentParser(description="Train the Catan agent by self-play",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--players", type=int, choices=(2, 4), default=2)
    p.add_argument("--out", help="name to save under, in weights/ (default: catan2p or catan4p)")
    p.add_argument("--resume", help="start from these weights (default: --out, if it exists)")
    p.add_argument("--fresh", action="store_true", help="start over; weights with the same name are renamed, not deleted")
    p.add_argument("--device", default="cuda", help="which GPU to use, such as cuda:1")
    p.add_argument("--minutes", type=float, help="stop after this long")
    p.add_argument("--more", type=float, help="stop after this many more decisions")
    p.add_argument("--steps", type=float, default=1e9, help="otherwise, stop at this many decisions in total")
    p.add_argument("--opponents", nargs="+", default=[], help="weights to practice against, besides earlier versions of itself")
    p.add_argument("--benchmark", default="heuristic", help="what to measure against: heuristic, random or weights")
    p.add_argument("--envs", type=int, default=512, help="games played in parallel")
    p.add_argument("--workers", type=int, default=0, help="CPU processes (0 = all cores but one)")
    p.add_argument("--horizon", type=int, default=128, help="decisions per game per iteration")
    p.add_argument("--minibatch", type=int, default=4096, help="lower this if the GPU runs out of memory")
    p.add_argument("--epochs", type=int, default=3, help="times it studies each round of games")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.999)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--entropy", type=float, default=0.01)
    p.add_argument("--target-kl", type=float, default=0.03)
    p.add_argument("--dim", type=int, default=128, help="network width")
    p.add_argument("--layers", type=int, default=5, help="message-passing layers")
    p.add_argument("--shaping-steps", type=float, default=1e8, help="victory-point bonus fades out over this many decisions")
    p.add_argument("--pool-frac", type=float, default=0.2, help="share of games against frozen past versions")
    p.add_argument("--bot-frac", type=float, default=0.1, help="share of games against the scripted bot")
    p.add_argument("--pool-every", type=int, default=25)
    p.add_argument("--pool-size", type=int, default=12)
    p.add_argument("--eval-minutes", type=float, default=3, help="time between measurements")
    p.add_argument("--eval-games", type=int, default=100)
    p.add_argument("--save-every", type=int, default=10)
    p.add_argument("--milestone-every", type=int, default=0, help="keep a separate copy every this many iterations (0 = never)")
    p.add_argument("--seed", type=int)
    p.add_argument("--tune", action="store_true", help=argparse.SUPPRESS)      # test it without a GPU
    p.add_argument("--stop-file", help=argparse.SUPPRESS)
    p.add_argument("--gui", action="store_true", help=argparse.SUPPRESS)
    from ppo import train
    train(p.parse_args())


if __name__ == "__main__":
    main()
