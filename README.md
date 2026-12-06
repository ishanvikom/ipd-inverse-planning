# Do People Read Minds to Cooperate?

**Inverse planning versus last-round adaptation in the iterated Prisoner's Dilemma**

Final project for 6.4120 / 9.66 (computational cognitive science). All agent cognition is written in [memo](https://github.com/kach/memo), a probabilistic programming language that compiles to JAX.

## AI usage declaration

This project was built with Claude (Anthropic) as an AI coding and writing assistant, as permitted by the course's final-project AI policy. Claude helped implement the models in memo/JAX, the fitting, recovery and bootstrap scripts, and the figures, and helped draft the write-up. The research question, design decisions and interpretation of results are mine to explain and defend.

## Question

Do people cooperate by modeling a partner's mind (inverse planning), or by reacting to the partner's last move? Model A is a last-round-adaptation MDP agent. Model B is an inverse-planning agent that infers its partner's traits (selfishness, patience, volatility) and plans around its own reputation. Model B-R adds partner reciprocity as a fourth latent trait. Both are compared with memory-one baselines.

## Main results

- Inverse-planning agents play differently from last-round agents, e.g. selfish-patient B cooperates 0.05 vs 0.65 for A with prosocial partners.
- They are **not** more human-like. Held-out NLL on 11,476 human decisions: A 4478 (best), memory-one 3-class 4552, memory-one 4612, B 4788, B-R 4793.
- B-R fits no better than B, so the gap is in how the inverse planner chooses, not what it believes.
- Traits are partly recoverable from play. Selfishness is decoded 75-80% of the time (chance 51-55%). Patience is decoded 70% (chance 55-62%).

## Repository layout

```
code/      Python + memo source (models, fitting, analyses, figures)
results/   JSON result files and fitted parameters (.pkl) behind every number in the report
figures/   Figures used in the report
```

| File | Purpose |
| --- | --- |
| `core.py` | memo models: Bellman backup, soft value iteration, Bayesian theory-of-mind update over partner types |
| `agents.py` | Model A (last-round MDP agent) and Model B (inverse-planning POMDP agent, reputation-aware backup) |
| `sim.py` | Simulates two agents playing a 40-round IPD with an unknown end |
| `part1.py` | Part 1: last-round agents at beta = 1, 5, 20 (fig1) |
| `part2.py` | Part 2: 2x2 selfishness x discounting design, trait inference, single-defection probe (fig2, fig3) |
| `extract_data.py` | Step 0: reads `NV_games.rda`, saves `nv2.pkl` |
| `data.py` | Rebuilds each player's game history; 80/20 train/test split, saves `games.pkl` |
| `fit.py` | Likelihoods for Models A, B, B-R and the memory-one baselines |
| `part3.py` | Gradient-descent (Adam) fits of all models |
| `analysis.py` | Simulates fitted models in every experimental treatment |
| `bootstrap.py` | Paired bootstrap confidence intervals on held-out NLL differences |
| `recovery.py` | Parameter, trait and model recovery on simulated data |
| `fig_part3.py`, `fig_schematic.py` | Model-comparison figure (fig4) and model diagram (fig0) |

## Data

Human data come from the meta-dataset of Nay & Vorobeychik (2016), "Predicting human cooperation", *PLoS ONE* 11(5): e0155656, distributed as `NV_games.rda` in the `datafsm` package:

```bash
git clone --depth 1 https://github.com/JohnNay/datafsm.git
```

We use the indefinitely repeated games without implementation noise from Dal Bo (2005), Dal Bo & Frechette (2011), Duffy & Ochs (2009) and Fudenberg, Rand & Dreber (2012). The dataset is not included in this repo.

## Requirements

Python 3.11+ and `pip install -r code/requirements.txt` (memo-lang, jax, optax, numpy, pandas, pyreadr, matplotlib). Everything runs on a CPU. The full pipeline took about 4 hours on 2 cores, mostly fitting Models B and B-R.

## Reproducing

Run inside `code/`:

```bash
python extract_data.py ../datafsm/data/NV_games.rda    # -> nv2.pkl
python data.py                                         # -> games.pkl
python part1.py
python part2.py
python part3.py M1          # memory-one baselines
python part3.py A 30        # Model A
python part3.py B 12        # Model B  (~40 min on 2 cores)
python part3.py BR 10       # Model B-R, warm-started from B
python bootstrap.py
python analysis.py gen A 300; python analysis.py gen B 200; python analysis.py gen BR 200
python fig_part3.py; python fig_schematic.py
python recovery.py A A 20; python recovery.py B B 6; python recovery.py B A 20; python recovery.py A B 6
```
