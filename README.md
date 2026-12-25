<div align="center">

<p>
<picture>
  <source media="(prefers-color-scheme:dark)" srcset="assets/readme/wordmark-dark.svg">
  <img src="assets/readme/wordmark-light.svg" width="400" alt="tsetlin-hex">
</picture>
</p>

**Predicting who wins a game of Hex with a Graph Tsetlin Machine,<br>a model that learns logical rules in place of neural network weights.**

[Hex](#the-game) · [Results](#results) · [What the results do not show](#what-the-results-do-not-show) · [Run it](#run-it) · [Report](Tsetlin.pdf)

<p>
<picture>
  <source media="(max-width:640px) and (prefers-color-scheme:dark)" srcset="assets/readme/board-phone-dark.svg">
  <source media="(max-width:640px) and (prefers-color-scheme:light)" srcset="assets/readme/board-phone-light.svg">
  <source media="(prefers-color-scheme:dark)" srcset="assets/readme/board-dark.svg">
  <img src="assets/readme/board-light.svg" width="100%" alt="A finished 11 by 11 game of Hex. Blue has joined the left edge to the right edge, and the winning path is drawn in full colour.">
</picture>
</p>

</div>

## The game

Two players take turns to place a stone on a board of hexagons. Red wins by joining the top edge to the bottom edge, and Blue by joining left to right. One of them always wins, because a full board has room for exactly one such path.

Telling who has won means following a path across the whole board. That makes it a good test for a model that builds its answer from small local rules.

A [Graph Tsetlin Machine](https://github.com/cair/GraphTsetlinMachine) does this on a graph. Here each cell is a node that knows its stone, its row and its column, and is linked to its six neighbours. The machine learns clauses, which are plain AND rules over those facts, and passes messages between neighbours for a few steps. The clauses then vote.

Yasin Hessnawi and Anwar Debes built this in autumn 2025 at the University of Agder, supervised by Ole-Christoffer Granmo and Mayur Kishor Shende.

## Results

<p>
<picture>
  <source media="(max-width:640px) and (prefers-color-scheme:dark)" srcset="assets/readme/steps-phone-dark.svg">
  <source media="(max-width:640px) and (prefers-color-scheme:light)" srcset="assets/readme/steps-phone-light.svg">
  <source media="(prefers-color-scheme:dark)" srcset="assets/readme/steps-dark.svg">
  <img src="assets/readme/steps-light.svg" width="100%" alt="Test accuracy by phase. First settings 54.5 per cent, vote threshold tuned 90.2, all three changes 100.">
</picture>
</p>

- **Finished games:** 100 per cent test accuracy on seven board sizes from 5 by 5 to 20 by 20.
- **Games from Kaggle:** 499,995 of 500,000 held-out 7 by 7 games correct, for a model trained on a mix of Kaggle and generated games.
- **Three settings together** made the last step: no limit on the length of a clause, extra reward for correct positive votes, and rules that become more general with each step of message passing. One or two of them alone gave 88 to 96 per cent.
- **Number of clauses:** n(n − 1)² + 10n was enough for an n by n board up to 13 by 13, which is 322 clauses for 7 by 7. The two largest boards used more than the formula gives.

The [report](Tsetlin.pdf) has the experiments behind each number, and [`evaluation_plots`](evaluation_plots) has the training curves and confusion matrices.

## What the results do not show

The report also gives 100 per cent for boards two and five moves before the end. Those figures need a warning.

<p>
<picture>
  <source media="(max-width:640px) and (prefers-color-scheme:dark)" srcset="assets/readme/parity-phone-dark.svg">
  <source media="(max-width:640px) and (prefers-color-scheme:light)" srcset="assets/readme/parity-phone-light.svg">
  <source media="(prefers-color-scheme:dark)" srcset="assets/readme/parity-dark.svg">
  <img src="assets/readme/parity-light.svg" width="100%" alt="If Red wins, Red has one stone more at the end and two moves before it, and the two are level five moves before it. The count alone gives the winner.">
</picture>
</p>

The [game generator](hex_binaries/hex_datagen_stages.c) stops at the winning move, and the earlier boards are taken a fixed number of moves back. A rule that only compares the number of red and blue stones is therefore right every time. A check on 20,000 generated games for each of four board sizes, at all three stages, found no exception.

So a perfect score on these boards does not prove that the model reads the position. It could have used the count. The generator can also save boards after a fixed number of moves from the start. Every such board has the same number of stones, so the count says nothing, and that is the test to run next.

## Run it

You need Python, `gcc` and, for training at a useful speed, an NVIDIA GPU. The CuPy line in `requirements.txt` has to match your CUDA version.

```bash
pip install -r requirements.txt
```

Train on finished 7 by 7 games with the report's settings. Missing games and graphs are generated first.

```bash
python scripts/2_train_model.py --board-size 7 --stage end \
    --clauses 322 --T 322 --depth 3 --s-tuple 1.6,1.2,1.0
python scripts/3_evaluate.py --board-size 7 --stage end
```

Generate boards after a fixed number of moves, here 20, without the shortcut:

```bash
python scripts/1_generate_games.py --board-size 7 --save-states 20
```

[`validate_kaggle_7x7.sh`](validate_kaggle_7x7.sh) downloads the Kaggle games, converts them and evaluates a trained model. It needs a Kaggle account.

## Where things are

| Path | Content |
| --- | --- |
| `hex_binaries` | The game engine and generators in C, based on code by Ole-Christoffer Granmo |
| `src/data_generation` | Turns boards into graphs |
| `src/models` | The model, training and an ensemble variant |
| `scripts` | The steps from games to evaluation, and the parameter search |
| `tests` | Checks of the data, the graphs and the encoding |
