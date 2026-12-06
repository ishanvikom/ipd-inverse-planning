"""Simulate pairs of agents playing a 40-round IPD (agents don't know when it ends)."""
import jax
import jax.numpy as jnp
from agents import Grid, A_init, A_pc, A_update, B_init, B_step, B_update, B_ptab

PAY = jnp.array([0.6, 0.0, 1.0, 0.2])   # R,S,T,P = 3,0,5,1 normalised by T-S


def make_agent(kind, w, g, e, beta, alpha=1.0, c0=0.5, rho=0.0, ptypes=None, prior_logits=None,
               delta=0.95, iters=30):
    own = Grid([w], [g], [e])
    if kind == 'A':
        init = lambda: A_init(c0)
        def act(st):
            return A_pc(st, PAY, delta, beta, own, rho, iters)[0], None
        def upd(st, aux, a, b):
            return A_update(st, a, b, alpha)
    else:
        init = lambda: B_init(c0, prior_logits)
        ptab = B_ptab(PAY, delta, beta, rho, ptypes, iters)
        def act(st):
            pc, aux = B_step(st, ptab, PAY, delta, beta, alpha, own, iters)
            return pc[0], aux
        def upd(st, aux, a, b):
            return B_update(st, aux, a, b, alpha)
    return init, act, upd


def simulate(ag1, ag2, key, T=40, n=500, force_defect=None, return_beliefs=False):
    """force_defect=(player, round): that player defects once at that round (an
    exogenous 'slip'), to probe how the pair responds to a single defection."""
    i1, f1, u1 = ag1
    i2, f2, u2 = ag2

    def one(key):
        def step(carry, t):
            s1, s2, key = carry
            key, k1, k2 = jax.random.split(key, 3)
            p1, x1 = f1(s1)
            p2, x2 = f2(s2)
            a1 = (jax.random.uniform(k1) > p1).astype(jnp.int32)   # 0=C,1=D
            a2 = (jax.random.uniform(k2) > p2).astype(jnp.int32)
            if force_defect is not None:
                pl, r = force_defect
                if pl == 1:
                    a1 = jnp.where(t == r, 1, a1)
                else:
                    a2 = jnp.where(t == r, 1, a2)
            s1n = u1(s1, x1, a1, a2)
            s2n = u2(s2, x2, a2, a1)
            lp = s1n.get('logpost', jnp.zeros(1))
            return (s1n, s2n, key), (p1, p2, a1, a2, lp)
        _, out = jax.lax.scan(step, (i1(), i2(), key), jnp.arange(T))
        return out
    keys = jax.random.split(key, n)
    out = jax.jit(jax.vmap(one))(keys)
    return out if return_beliefs else out[:4]
