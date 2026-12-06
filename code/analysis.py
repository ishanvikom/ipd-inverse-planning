"""Part 3 analysis: model comparison, human-likeness of fitted models, recovery."""
import pickle, json, sys, time
import numpy as np
import jax, jax.numpy as jnp
from fit import unpack, TYPES, ITERS, ptab_BR
from agents import A_init, A_pc, A_update, B_init, B_step, B_update, B_ptab

G = pickle.load(open('games.pkl', 'rb'))
ALL = G['all']


def treatments(games):
    out = {}
    for g in games:
        out.setdefault(g['treat'], dict(pay=g['pay'], delta=g['delta'], games=[]))['games'].append(g)
    return out


def human_stats(games):
    """Behavioural signatures: round-1 cooperation, P(C | previous outcome), coop by round."""
    r1 = np.mean([g['a'][0] == 0 for g in games])
    cnt = np.zeros((5, 2))
    byr = np.zeros((10, 2))
    for g in games:
        for t in range(g['L']):
            s = 0 if t == 0 else 1 + 2 * g['a'][t - 1] + g['b'][t - 1]
            cnt[s] += [g['a'][t] == 0, 1]
            if t < 10:
                byr[t] += [g['a'][t] == 0, 1]
    return dict(r1=float(r1), cond=(cnt[:, 0] / np.maximum(cnt[:, 1], 1)).tolist(), n_cond=cnt[:, 1].tolist(),
                by_round=(byr[:, 0] / np.maximum(byr[:, 1], 1)).tolist(), coop=float(cnt[:, 0].sum() / cnt[:, 1].sum()))


def generate(model, q, pay, delta, n, key, T=40):
    """Simulate n pairs of fitted model agents (own types drawn from the fitted population
    distribution) in one treatment; game length ~ Geometric(1 - delta), as in the lab."""
    pay = jnp.asarray(pay, jnp.float32); delta = jnp.float32(delta)
    prior = q['logpi']
    if model == 'B':
        ptab = B_ptab(pay, delta, q['beta'], q['rho'], TYPES, ITERS)
    if model == 'BR':
        ptab, prior = ptab_BR(q, pay, delta)

    def act(st):
        if model == 'A':
            return A_pc(st, pay, delta, q['beta'], TYPES, q['rho'], ITERS), None
        return B_step(st, ptab, pay, delta, q['beta'], q['alpha'], TYPES, ITERS)

    def upd(st, aux, a, b):
        if model == 'A':
            return A_update(st, a, b, q['alpha'])
        return B_update(st, aux, a, b, q['alpha'])

    init = (lambda: A_init(q['c0'])) if model == 'A' else (lambda: B_init(q['c0'], prior))

    def one(key):
        k1, k2, k3, key = jax.random.split(key, 4)
        t1 = jax.random.categorical(k1, q['logpi']); t2 = jax.random.categorical(k2, q['logpi'])
        L = jnp.minimum(1 + jax.random.geometric(k3, 1 - delta) - 1, T)

        def step(c, t):
            s1, s2, key = c
            key, u1, u2 = jax.random.split(key, 3)
            p1, x1 = act(s1); p2, x2 = act(s2)
            a1 = (jax.random.uniform(u1) > p1[t1]).astype(jnp.int32)
            a2 = (jax.random.uniform(u2) > p2[t2]).astype(jnp.int32)
            return (upd(s1, x1, a1, a2), upd(s2, x2, a2, a1), key), (a1, a2)
        _, (a1, a2) = jax.lax.scan(step, (init(), init(), key), jnp.arange(T))
        return a1, a2, L, t1, t2
    return jax.jit(jax.vmap(one))(jax.random.split(key, n))


def to_games(a1, a2, L, t1, t2, tr, pay, delta):
    out = []
    for i in range(len(L)):
        l = int(L[i])
        for (x, y, t) in ((a1[i], a2[i], t1[i]), (a2[i], a1[i], t2[i])):
            b = np.array(y[:l]); b[-1] = -1
            out.append(dict(a=np.array(x[:l]), b=b, L=l, pay=np.asarray(pay), delta=delta, treat=tr,
                            study=tr.split()[0], true_type=int(t)))
    return out


def load_q(model):
    p = pickle.load(open(f'params_{model}.pkl', 'rb'))
    return unpack({k: jnp.asarray(v) for k, v in p.items()})


if __name__ == '__main__':
    what = sys.argv[1]
    if what == 'gen':
        model = sys.argv[2]
        n = int(sys.argv[3]) if len(sys.argv) > 3 else 300
        q = load_q(model)
        TR = treatments(ALL)
        out = {}
        key = jax.random.PRNGKey(7)
        sim_all = []
        for tr, d in TR.items():
            key, k = jax.random.split(key)
            t0 = time.time()
            res = generate(model, q, d['pay'], d['delta'], n, k)
            gs = to_games(*map(np.asarray, res), tr, d['pay'], d['delta'])
            sim_all += gs
            out[tr] = dict(human=human_stats(d['games']), model=human_stats(gs), delta=d['delta'],
                           n_human=len(d['games']))
            print(model, tr, 'human r1 %.2f model r1 %.2f | coop %.2f vs %.2f (%.0fs)' % (
                out[tr]['human']['r1'], out[tr]['model']['r1'], out[tr]['human']['coop'],
                out[tr]['model']['coop'], time.time() - t0), flush=True)
        out['_pooled'] = dict(human=human_stats(ALL), model=human_stats(sim_all))
        json.dump(out, open(f'res_gen_{model}.json', 'w'), indent=1)
        pickle.dump(sim_all, open(f'sim_games_{model}.pkl', 'wb'))
