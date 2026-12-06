"""Part 3 driver: fit both cognitive models + baselines to human data and compare."""
import pickle, json, time, sys
import numpy as np
import jax, jax.numpy as jnp
import optax
from fit import (init_params, unpack, bucket_nll, predict, fit_m1, nll_m1, to_jnp, TYPES)
from data import bucketise, batch, BUCKETS

rng = np.random.default_rng(0)
G = pickle.load(open('games.pkl', 'rb'))
train_all, test = G['train'], G['test']
# training subset: keep every game from the smaller studies, subsample Dal Bo & Frechette
df = [g for g in train_all if g['study'] == 'DF']
other = [g for g in train_all if g['study'] != 'DF']
train = other + [df[i] for i in rng.permutation(len(df))[:3000]]
print('train games', len(train), 'decisions', sum(g['L'] for g in train),
      '| test games', len(test), 'decisions', sum(g['L'] for g in test), flush=True)


def minibatches(games, size_dec=1200, seed=0):
    """Shuffle games and group them into length buckets, then cut into minibatches with
    roughly `size_dec` decisions each."""
    r = np.random.default_rng(seed)
    out = []
    for lo, hi in BUCKETS:
        gs = [g for g in games if lo <= g['L'] <= hi]
        r.shuffle(gs)
        per = max(4, size_dec // hi)
        for i in range(0, len(gs), per):
            out.append(batch(gs[i:i + per], hi))
    r.shuffle(out)
    return out


def pad_batch(bt, n):
    """Pad a batch to n games (masked) so jit shapes repeat."""
    k = bt['a'].shape[0]
    if k == n:
        return bt
    out = {}
    for key, v in bt.items():
        padv = np.repeat(v[:1], n - k, axis=0)
        if key == 'm':
            padv = np.zeros_like(padv)
        out[key] = np.concatenate([v, padv], 0)
    return out


def fit_sgd(model, games, epochs, lr=0.05, size_dec=1200, log=print, p0=None):
    p = p0 or init_params()
    opt = optax.adam(lr); st = opt.init(p)
    fns = {}
    ndec = sum(g['L'] for g in games)
    for ep in range(epochs):
        tot = 0.0
        mbs = minibatches(games, size_dec, seed=ep)
        t0 = time.time()
        for bt in mbs:
            T = bt['a'].shape[1]
            per = max(4, size_dec // T)
            bt = {k: jnp.asarray(v) for k, v in pad_batch(bt, per).items()}
            if T not in fns:
                fns[T] = jax.jit(jax.value_and_grad(lambda p, bt: bucket_nll(model, p, bt)))
            v, g = fns[T](p, bt)
            up, st = opt.update(g, st)
            p = optax.apply_updates(p, up)
            tot += float(v)
        q = unpack(p)
        log(f'[{model}] epoch {ep:3d} train NLL/decision {tot/ndec:.4f}  beta {float(q["beta"]):.2f} '
            f'alpha {float(q["alpha"]):.2f} rho {float(q["rho"]):.2f} c0 {float(q["c0"]):.2f} '
            f'({time.time()-t0:.0f}s)', flush=True)
    return p


def eval_nll(model, p, games, size_dec=3000):
    tot = 0.0
    f = jax.jit(lambda p, bt: bucket_nll(model, p, bt))
    for bt in minibatches(games, size_dec, seed=123):
        tot += float(f(p, {k: jnp.asarray(v) for k, v in bt.items()}))
    return tot


if __name__ == '__main__':
    which = sys.argv[1]
    epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    if which in ('A', 'B', 'BR'):
        p0 = None
        if which == 'BR':
            # warm start from the fitted Model B; reciprocity prior starts uniform
            p0 = {k: jnp.asarray(v) for k, v in pickle.load(open('params_B.pkl', 'rb')).items()}
            p0['r'] = jnp.zeros(3)
        p = fit_sgd(which, train, epochs, p0=p0)
        pickle.dump(jax.tree_util.tree_map(np.asarray, p), open(f'params_{which}.pkl', 'wb'))
        res = dict(train_nll=eval_nll(which, p, train), test_nll=eval_nll(which, p, test),
                   n_train=sum(g['L'] for g in train), n_test=sum(g['L'] for g in test),
                   params={k: (np.asarray(v).tolist()) for k, v in unpack(p).items()})
        print(json.dumps({k: v for k, v in res.items() if k != 'params'}))
        json.dump(res, open(f'res_fit_{which}.json', 'w'), indent=1)
    elif which == 'M1':
        res = {}
        trb = [{k: jnp.asarray(v) for k, v in b.items()} for b in bucketise(train)]
        teb = [{k: jnp.asarray(v) for k, v in b.items()} for b in bucketise(test)]
        for nc in (1, 3):
            p, v = fit_m1(trb, nc)
            te = sum(float(nll_m1(p, b, nc)) for b in teb)
            res[f'M1x{nc}'] = dict(train_nll=v, test_nll=te, k=nc * 5 + nc - 1,
                                   pC=np.asarray(jax.nn.sigmoid(p['lg'])).round(3).tolist(),
                                   w=np.asarray(jax.nn.softmax(p['w'])).round(3).tolist())
            print(nc, v, te, flush=True)
        json.dump(res, open('res_fit_M1.json', 'w'), indent=1)
