"""Paired bootstrap over held-out games: confidence intervals for differences in held-out
NLL between models (same test games for every model)."""
import pickle, json
import numpy as np
import jax, jax.numpy as jnp
from fit import game_nll_vec, fit_m1, nll_m1, m1_states
from data import batch, bucketise, BUCKETS

G = pickle.load(open('games.pkl', 'rb'))
test = G['test']
from part3 import train   # same training subset as the main fits

def per_game_cog(model, p):
    out = np.zeros(len(test))
    f = jax.jit(lambda p, bt: game_nll_vec(model, p, bt))
    for lo, hi in BUCKETS:
        idx = [i for i, g in enumerate(test) if lo <= g['L'] <= hi]
        for j in range(0, len(idx), 400):
            ii = idx[j:j + 400]
            bt = {k: jnp.asarray(v) for k, v in batch([test[i] for i in ii], hi).items()}
            out[ii] = np.asarray(f(p, bt))
    return out


def per_game_m1(p, nc):
    out = np.zeros(len(test))
    for lo, hi in BUCKETS:
        idx = [i for i, g in enumerate(test) if lo <= g['L'] <= hi]
        bt = {k: jnp.asarray(v) for k, v in batch([test[i] for i in idx], hi).items()}
        s = m1_states(bt)
        pc = jax.nn.sigmoid(p['lg'])
        a = bt['a'][..., None]
        pcs = pc[:, s].transpose(1, 2, 0)
        lp = jnp.where(a == 0, jnp.log(pcs), jnp.log(1 - pcs)) * bt['m'][..., None]
        lw = jax.nn.log_softmax(p['w'])
        out[idx] = -np.asarray(jax.scipy.special.logsumexp(lw + lp.sum(1), -1))
    return out


if __name__ == '__main__':
    nll = {}
    trb = [{k: jnp.asarray(v) for k, v in b.items()} for b in bucketise(train)]
    for nc in (1, 3):
        p, _ = fit_m1(trb, nc)
        nll[f'Memory-one x{nc}'] = per_game_m1(p, nc)
    for m in ('A', 'B', 'BR'):
        p = {k: jnp.asarray(v) for k, v in pickle.load(open(f'params_{m}.pkl', 'rb')).items()}
        nll[m] = per_game_cog(m, p)
    ndec = sum(g['L'] for g in test)
    rng = np.random.default_rng(0)
    B = 10000
    boot = rng.integers(0, len(test), size=(B, len(test)))
    res = dict(n_games=len(test), n_decisions=ndec, totals={k: float(v.sum()) for k, v in nll.items()}, diffs={})
    for m in nll:
        if m == 'A':
            continue
        d = nll[m] - nll['A']                       # positive = A better
        bs = d[boot].sum(1)
        res['diffs'][f'{m} minus A'] = dict(diff=float(d.sum()), ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                                           p_A_better=float((bs > 0).mean()))
    d = nll['BR'] - nll['B']
    bs = d[boot].sum(1)
    res['diffs']['BR minus B'] = dict(diff=float(d.sum()), ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                                      p_B_better=float((bs > 0).mean()))
    print(json.dumps(res, indent=1))
    json.dump(res, open('res_bootstrap.json', 'w'), indent=1)
