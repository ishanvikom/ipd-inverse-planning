"""Part 3: fit Model A (last-round) and Model B (inverse planning) to human data by gradient
descent (Adam through the memo models), plus descriptive memory-one baselines."""
import jax
import jax.numpy as jnp
import numpy as np
import optax
from agents import Grid, A_init, A_pc, A_update, B_init, B_step, B_update, B_ptab
from data import bucketise

TYPES = Grid.full([0.5, 0.75, 1.0], [0.2, 0.6, 1.0], [0.05, 0.3])   # own and partner traits
ITERS = 40


R_LEVELS = jnp.array([0.0, 0.5, 0.9])     # partner reciprocity levels (Model B-R)


def unpack(p):
    q = dict(logpi=jax.nn.log_softmax(p['pi']), beta=jnp.exp(p['logbeta']),
             alpha=jax.nn.sigmoid(p['alpha']), rho=jax.nn.sigmoid(p['rho']),
             c0=jax.nn.sigmoid(p['c0']))
    if 'r' in p:
        q['logr'] = jax.nn.log_softmax(p['r'])
    return q


def init_params(key=0):
    return dict(pi=jnp.zeros(TYPES.K), logbeta=jnp.log(5.0), alpha=jnp.array(0.0),
                rho=jnp.array(1.0), c0=jnp.array(0.0))


# ---------------- per-game, per-own-type log-likelihoods ---------------------------------
def game_ll_A(q, a, b, m, pay, delta):
    def step(st, x):
        at, bt, mt = x
        pc = jnp.clip(A_pc(st, pay, delta, q['beta'], TYPES, q['rho'], ITERS), 1e-6, 1 - 1e-6)
        lp = jnp.where(at == 0, jnp.log(pc), jnp.log(1 - pc)) * mt
        return A_update(st, at, bt, q['alpha']), (lp, pc)
    _, (lps, pcs) = jax.lax.scan(step, A_init(q['c0']), (a, b, m))
    return lps.sum(0), pcs                                           # (K,), (T,K)


def game_ll_B(q, a, b, m, pay, delta):
    ptab = B_ptab(pay, delta, q['beta'], q['rho'], TYPES, ITERS)
    def step(st, x):
        at, bt, mt = x
        pc, aux = B_step(st, ptab, pay, delta, q['beta'], q['alpha'], TYPES, ITERS)
        pc = jnp.clip(pc, 1e-6, 1 - 1e-6)
        lp = jnp.where(at == 0, jnp.log(pc), jnp.log(1 - pc)) * mt
        return B_update(st, aux, at, bt, q['alpha']), (lp, pc)
    _, (lps, pcs) = jax.lax.scan(step, B_init(q['c0'], q['logpi']), (a, b, m))
    return lps.sum(0), pcs


def tft_table(eps):
    """Partner who copies my last move (tit-for-tat), from the partner's perspective
    (states: start, CC, CD, DC, DD = (partner, me)); my last move was C in CC and DC."""
    my_c = jnp.array([1., 1., 0., 1., 0.])
    return (1 - eps[:, None]) * my_c + eps[:, None] * 0.5                 # (K,5)


def ptab_BR(q, pay, delta):
    """Partner types = (w, gamma, eps) x reciprocity r. A type with reciprocity r copies my
    last move with probability r and otherwise acts as the (w, gamma, eps) planner."""
    base = B_ptab(pay, delta, q['beta'], q['rho'], TYPES, ITERS)          # (K,NC,5)
    tft = tft_table(TYPES.E)[:, None, :]                                   # (K,1,5)
    r = R_LEVELS[None, :, None, None]
    tab = r * tft[:, None] + (1 - r) * base[:, None]                       # (K,R,NC,5)
    prior = (q['logpi'][:, None] + q['logr'][None, :]).reshape(-1)
    return tab.reshape(-1, *base.shape[1:]), prior


def game_ll_BR(q, a, b, m, pay, delta):
    ptab, prior = ptab_BR(q, pay, delta)
    def step(st, x):
        at, bt, mt = x
        pc, aux = B_step(st, ptab, pay, delta, q['beta'], q['alpha'], TYPES, ITERS)
        pc = jnp.clip(pc, 1e-6, 1 - 1e-6)
        lp = jnp.where(at == 0, jnp.log(pc), jnp.log(1 - pc)) * mt
        return B_update(st, aux, at, bt, q['alpha']), (lp, pc)
    _, (lps, pcs) = jax.lax.scan(step, B_init(q['c0'], prior), (a, b, m))
    return lps.sum(0), pcs


def game_nll_vec(model, p, bt):
    """Per-game NLL (own type marginalised) — for bootstrap confidence intervals."""
    q = unpack(p)
    llk, _ = jax.vmap(lambda a, b, m, pay, d: GAME_LL[model](q, a, b, m, pay, d))(
        bt['a'], bt['b'], bt['m'], bt['pay'], bt['delta'])
    return -jax.scipy.special.logsumexp(q['logpi'] + llk, axis=-1)


GAME_LL = dict(A=game_ll_A, B=game_ll_B, BR=game_ll_BR)


def bucket_nll(model, p, bt):
    q = unpack(p)
    llk, _ = jax.vmap(lambda a, b, m, pay, d: GAME_LL[model](q, a, b, m, pay, d))(
        bt['a'], bt['b'], bt['m'], bt['pay'], bt['delta'])
    return -jax.scipy.special.logsumexp(q['logpi'] + llk, axis=-1).sum()


def predict(model, p, bt):
    """Posterior-predictive P(C) for each decision (mixture weights updated by the player's
    own earlier choices in the game), plus per-game posterior over the player's own type."""
    q = unpack(p)
    def one(a, b, m, pay, d):
        _, pcs = GAME_LL[model](q, a, b, m, pay, d)                  # (T,K)
        lp = jnp.where(a[:, None] == 0, jnp.log(pcs), jnp.log(1 - pcs)) * m[:, None]
        cum = jnp.cumsum(lp, 0) - lp                                 # evidence before t
        w = jax.nn.softmax(q['logpi'] + cum, axis=-1)
        post = jax.nn.softmax(q['logpi'] + lp.sum(0))
        return (w * pcs).sum(-1), post
    return jax.vmap(one)(bt['a'], bt['b'], bt['m'], bt['pay'], bt['delta'])


# ---------------- descriptive memory-one baselines --------------------------------------
def m1_states(bt):
    a, b = bt['a'], bt['b']
    prev = 1 + 2 * a[:, :-1] + b[:, :-1]
    return jnp.concatenate([jnp.zeros((a.shape[0], 1), jnp.int32), prev.astype(jnp.int32)], 1)


def nll_m1(p, bt, nclass):
    s = m1_states(bt)
    pc = jax.nn.sigmoid(p['lg'])                                     # (C,5)
    a = jnp.asarray(bt['a'])[..., None]
    pcs = pc[:, s].transpose(1, 2, 0)                                # (n,T,C)
    lp = jnp.where(a == 0, jnp.log(pcs), jnp.log(1 - pcs)) * jnp.asarray(bt['m'])[..., None]
    lw = jax.nn.log_softmax(p['w'])
    return -jax.scipy.special.logsumexp(lw + lp.sum(1), -1).sum()


def fit_m1(buckets, nclass, steps=1500, seed=0):
    key = jax.random.PRNGKey(seed)
    p = dict(lg=jax.random.normal(key, (nclass, 5)) * 0.5, w=jnp.zeros(nclass))
    opt = optax.adam(0.05); st = opt.init(p)
    f = jax.jit(jax.value_and_grad(lambda p: sum(nll_m1(p, bt, nclass) for bt in buckets)))
    for i in range(steps):
        v, g = f(p); up, st = opt.update(g, st); p = optax.apply_updates(p, up)
    return p, float(v)


# ---------------- gradient-descent fitting of A / B --------------------------------------
def fit(model, buckets, steps=150, lr=0.05, p=None, log=print, every=10):
    p = p or init_params()
    opt = optax.adam(lr); st = opt.init(p)
    fs = [jax.jit(jax.value_and_grad(lambda p, bt=bt: bucket_nll(model, p, bt))) for bt in buckets]
    hist = []
    for i in range(steps):
        tot, g = 0.0, None
        for f in fs:
            v, gi = f(p)
            tot += float(v)
            g = gi if g is None else jax.tree_util.tree_map(jnp.add, g, gi)
        up, st = opt.update(g, st)
        p = optax.apply_updates(p, up)
        hist.append(tot)
        if i % every == 0 or i == steps - 1:
            q = unpack(p)
            log(f'[{model}] step {i:4d}  NLL {tot:10.2f}  beta {float(q["beta"]):.2f} '
                f'alpha {float(q["alpha"]):.2f} rho {float(q["rho"]):.2f} c0 {float(q["c0"]):.2f}')
    return p, hist


def total_nll(model, p, buckets):
    return sum(float(jax.jit(lambda p, bt=bt: bucket_nll(model, p, bt))(p)) for bt in buckets)


def to_jnp(buckets):
    return [{k: jnp.asarray(v) for k, v in bt.items()} for bt in buckets]
