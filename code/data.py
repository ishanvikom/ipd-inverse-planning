"""Prepare human repeated-PD data (Nay & Vorobeychik 2016 meta-dataset) for model fitting.

We keep indefinitely-repeated games (players do not know when the game ends) without
implementation noise: Dal Bo (2005), Dal Bo & Frechette (2011), Duffy & Ochs (2009),
Fudenberg, Rand & Dreber (2012, no-error treatment).
Each row of the source is one player's decision with lagged history, so each game is
reconstructed per player: my moves a_1..a_L and partner moves b_1..b_{L-1}.
"""
import numpy as np
import pandas as pd

BUCKETS = [(1, 1), (2, 3), (4, 6), (7, 12), (13, 24), (25, 40)]


def load(path='nv2.pkl'):
    df = pd.read_pickle(path)
    df = df[(df.infin == 1) & (df.error == 0)].copy()
    games = []
    for gid, g in df.groupby('gid', sort=False):
        g = g.sort_values('period')
        L = len(g)
        a = 1 - g['md'].to_numpy()                     # 0 = C, 1 = D
        b = np.ones(L, dtype=int) * -1
        if L > 1:
            b[:-1] = 1 - g['other.decision1'].to_numpy()[1:].astype(int)
        r0 = g.iloc[0]
        R, S, T, P = r0['r'], r0['s'], r0['t'], r0['p']
        pay = (np.array([R, S, T, P]) - S) / (T - S)
        games.append(dict(gid=gid, study=r0['data'], delta=float(r0['delta']), pay=pay, L=L, a=a, b=b,
                          treat=f"{r0['data']} δ={r0['delta']:.3g} R={pay[0]:.2f} P={pay[3]:.2f}"))
    return games


def batch(games, Tmax=None):
    """Pad a list of games to arrays."""
    T = Tmax or max(g['L'] for g in games)
    n = len(games)
    a = np.zeros((n, T), int); b = np.zeros((n, T), int); m = np.zeros((n, T), np.float32)
    for i, g in enumerate(games):
        L = g['L']
        a[i, :L] = g['a']; m[i, :L] = 1
        bb = g['b'].copy(); bb[bb < 0] = 0
        b[i, :L] = bb
    pay = np.stack([g['pay'] for g in games]).astype(np.float32)
    delta = np.array([g['delta'] for g in games], np.float32)
    return dict(a=a, b=b, m=m, pay=pay, delta=delta)


def bucketise(games):
    out = []
    for lo, hi in BUCKETS:
        gs = [g for g in games if lo <= g['L'] <= hi]
        if gs:
            out.append(batch(gs, hi))
    return out


if __name__ == '__main__':
    import pickle
    games = load()
    print(len(games), 'player-games', sum(g['L'] for g in games), 'decisions')
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(games))
    ntest = len(games) // 5
    test = [games[i] for i in idx[:ntest]]
    train = [games[i] for i in idx[ntest:]]
    pickle.dump(dict(train=train, test=test, all=games), open('games.pkl', 'wb'))
    import collections
    print(collections.Counter(g['study'] for g in games))
    print('first-round coop', np.mean([g['a'][0] == 0 for g in games]))
