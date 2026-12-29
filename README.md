# Catan RL Agent

A reinforcement learning agent that learned Catan by playing against itself. You can play against it, ask for hints, and analyze your moves against the agent.

**[Try it in your browser](https://pndablob.github.io/games/catan)**

![A game in progress](catan.png)

It plays 2-player games to 15 points and 4-player games to 10, with a separate network for each.

## How it works

- **Network:** passes messages between the tiles, corners and edges of the board, so what it learns about one spot carries over to the others. It outputs a preference for each legal move and an estimated chance of winning. The standard size has about 2.5 million parameters and the wider one about 5.5 million.
- **Learning:** PPO self-play, with some games against older versions of itself and a scripted bot.
- **Picking a move:** it plays its most promising moves forward several times, with the hidden cards dealt again at random, and picks the best one. It only knows its own cards and what could be worked out by counting.

## Run it

```py
pip install -r requirements.txt
python gui.py
```

This opens the game in your browser, with a tab for training your own agent.

## Train your own

Training needs a GPU and the CUDA version of [PyTorch](https://pytorch.org/get-started/locally/). Use the Train tab, or:

```py
python train.py --players 4 --dim 192 --out new4p
```

`--players` can be 2 or 4, and `--dim` sets how wide the network is. Run the same command again to keep training. Weights are saved in `weights/`.

## Test it

```py
python evaluate.py --a new4p --b catan4p --players 4
```

This plays your agent against three copies of the other one. Above 25% means yours is better (50% with 2 players).