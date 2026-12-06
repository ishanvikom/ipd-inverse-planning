"""
Agent models for the iterated Prisoner's Dilemma.

Model A  ("last-round" / MDP agent)
    A memory-one, model-based planner.  It represents its partner purely behaviourally:
    theta[s] = P(partner cooperates | last round's outcome s).  It starts at theta = 0.5
    (50-50) and after every round overwrites the entry for the previous outcome with
    learning rate alpha (alpha = 1: it adapts *only* to the previous round).  It plans by
    soft value iteration with discount gamma * delta (delta = continuation probability,
    the agent does not know when the game ends).

Model B  ("inverse planning" / POMDP agent)
    The same planner, plus a theory of mind.  It assumes its partner is a Model-A agent with
    hidden traits tau = (selfishness w, discounting gamma, volatility eps), keeps a
    Bayesian posterior over tau that it updates from every partner move by inverse
    planning, and when choosing it simulates how its own move will change the partner's
    model of *it* (and hence the partner's future play) — i.e. it reasons about reputation.

Both models share the same own-trait space, rationality beta, and number of free
parameters, so any difference in behaviour or fit is due to the partner model alone.
"""
import jax
import jax.numpy as jnp
from memo import memo
from core import plan, util, nxt, A, S, own_pay, p_other

SWAP = jnp.array([0, 1, 3, 2, 4])   # my-perspective state <-> partner-perspective state


def soft_V(Q, beta):
    pi = jax.nn.softmax(beta * Q, axis=-1)
    return (pi * Q).sum(-1)


class Grid:
    """A set of trait vectors (w, gamma, eps). Planning only depends on (w, gamma), so we
    keep the unique (w, gamma) pairs separately to avoid redundant value iteration."""
    def __init__(self, W, G, E):
        W, G, E = map(lambda x: jnp.asarray(x, dtype=jnp.float32), (W, G, E))
        pairs = sorted(set(zip(map(float, W), map(float, G))))
        self.WG = jnp.array(pairs, dtype=jnp.float32)
        self.idx = jnp.array([pairs.index((float(w), float(g))) for w, g in zip(W, G)])
        self.W, self.G, self.E = W, G, E
        self.K = len(W)
        self.M = len(pairs)

    @staticmethod
    def full(ws, gs, es):
        import itertools
        t = list(itertools.product(ws, gs, es))
        return Grid([x[0] for x in t], [x[1] for x in t], [x[2] for x in t])


def tables(theta, pay, delta, beta, grid, iters):
    """Q[m, s, a] for every unique (w, gamma) in grid, against partner model theta."""
    return jax.vmap(lambda w, g: plan(w, g * delta, beta, theta, pay, iters))(
        grid.WG[:, 0], grid.WG[:, 1])


def pc_from_Q(Qm, beta, grid):
    """Map Q[m, ..., a] over unique (w,gamma) to P(C) per full type k (adds tremble)."""
    pi = jax.nn.softmax(beta * Qm, axis=-1)[..., 0][grid.idx]      # (K, ...)
    e = grid.E.reshape((-1,) + (1,) * (pi.ndim - 1))
    return (1 - e) * pi + e * 0.5


# --------------------------------------------------------------------------
# Model A: one decision step
# --------------------------------------------------------------------------
def theta_of(c, rho):
    """Partner model P(partner C | last outcome s) built from two numbers:
    c   = how cooperative the partner seems (learned from its moves),
    rho = how strongly the partner is expected to reciprocate my last move.
    rho = 0 and c = 0.5 gives the 50-50 start of Part 1; rho = 1 is a tit-for-tat
    partner who cooperates with reliability c after I cooperate and defects after I defect."""
    my_last_d = jnp.array([0., 0., 0., 1., 1.])          # states DC, DD (I defected)
    return jnp.clip(c * (1.0 - rho * my_last_d), 0.01, 0.99)


def A_init(c0):
    return dict(c=jnp.asarray(c0, jnp.float32), s=jnp.array(0))


def A_pc(st, pay, delta, beta, own, rho, iters=30):
    """P(C) for each own type in `own`, given agent state."""
    Q = tables(theta_of(st['c'], rho), pay, delta, beta, own, iters)   # (M,5,2)
    return pc_from_Q(Q[:, st['s'], :], beta, own)                      # (K,)


def A_update(st, a, b, alpha):
    """Last-round adaptation: alpha = 1 means only the previous round matters."""
    c = (1 - alpha) * st['c'] + alpha * (b == 0)
    return dict(c=c, s=nxt(a, b))


# --------------------------------------------------------------------------
# Model B: inverse planning + reputation-aware planning
# --------------------------------------------------------------------------
NC = 11                                   # grid for the partner's belief about me (c^p)
CGRID = jnp.linspace(0.0, 1.0, NC)
Z = jnp.arange(5 * NC)                    # augmented planning state z = s * NC + c-index


@jax.jit
def interp_V(V, s2, ci, a, alpha0):
    """Value of next state: outcome s2, and partner's belief about me after it watched my
    move a (c' = (1-alpha0) c + alpha0 [a = C]), linearly interpolated on the c grid."""
    c2 = (1 - alpha0) * CGRID[ci] + alpha0 * (a == 0)
    x = c2 * (NC - 1)
    lo = jnp.clip(jnp.floor(x).astype(jnp.int32), 0, NC - 1)
    hi = jnp.clip(lo + 1, 0, NC - 1)
    f = x - lo
    return (1 - f) * V[s2 * NC + lo] + f * V[s2 * NC + hi]


@memo
def bellman_rep[z: Z, a: A](w, gam, alpha0, theta: ..., V: ..., pay: ...):
    """Bellman backup for the inverse-planning agent. Its state includes what its partner
    currently believes about it; it imagines the partner's move b (from its posterior over
    the partner's traits) and knows its own move a will update the partner's belief."""
    planner: knows(z, a)
    planner: given(b in A, wpp=p_other(b, z, theta))
    return E[util(a, planner.b, w, pay) + gam * interp_V(V, nxt(a, planner.b), z % {NC}, a, alpha0)]


def plan_rep(w, gam, beta, alpha0, theta, pay, iters):
    def body(_, V):
        Q = bellman_rep(w, gam, alpha0, theta, V, pay)
        return soft_V(Q, beta)
    V = jax.lax.fori_loop(0, iters, body, jnp.zeros(5 * NC))
    return bellman_rep(w, gam, alpha0, theta, V, pay)          # (5*NC, 2)


def B_ptab(pay, delta, beta, rho, ptypes, iters=30):
    """Level-0 partner policies P_tau(C | partner-state s', partner's belief c about me),
    for every partner type tau and every c on the grid: (Kp, NC, 5)."""
    Q = jax.vmap(lambda c: tables(theta_of(c, rho), pay, delta, beta, ptypes, iters))(CGRID)  # (NC,Mp,5,2)
    Q = jnp.moveaxis(Q, 0, 1)                                                                # (Mp,NC,5,2)
    return pc_from_Q(Q, beta, ptypes)                                                        # (Kp,NC,5)


def interp_c(tab, c):
    """Interpolate the last-but-one axis (c grid) of tab at continuous c."""
    x = c * (NC - 1)
    lo = jnp.clip(jnp.floor(x).astype(jnp.int32), 0, NC - 1)
    hi = jnp.clip(lo + 1, 0, NC - 1)
    f = x - lo
    return (1 - f) * jnp.take(tab, lo, axis=-2) + f * jnp.take(tab, hi, axis=-2)


def B_init(c0, prior_logits):
    return dict(cp=jnp.asarray(c0, jnp.float32),       # partner's (simulated) estimate of me
                logpost=jax.nn.log_softmax(prior_logits),
                s=jnp.array(0))


def B_step(st, ptab, pay, delta, beta, alpha0, own, iters=30):
    """P(C) per own type, plus what is needed for the belief update."""
    s, cp = st['s'], st['cp']
    sp = SWAP[s]
    post = jax.nn.softmax(st['logpost'])
    pip_now = interp_c(ptab, cp)[:, sp]                          # (Kp,) partner P(C) now
    mix = (post[:, None, None] * ptab).sum(0)                    # (NC, 5) partner persp.
    theta_me = mix[:, SWAP].T.reshape(-1)                        # z = s*NC + ci, my persp.
    Q = jax.vmap(lambda w, g: plan_rep(w, g * delta, beta, alpha0, theta_me, pay, iters))(
        own.WG[:, 0], own.WG[:, 1])                              # (Mo, 5*NC, 2)
    Qs = interp_c(Q.reshape(own.M, 5, NC, 2), cp)[:, s]   # (Mo, 2)
    pc = pc_from_Q(Qs, beta, own)
    return pc, dict(pip_now=pip_now, pb=(post * pip_now).sum())


def B_update(st, aux, a, b, alpha0):
    lik = jnp.where(b == 0, aux['pip_now'], 1 - aux['pip_now'])
    lp = st['logpost'] + jnp.log(lik + 1e-12)
    lp = lp - jax.scipy.special.logsumexp(lp)
    cp = (1 - alpha0) * st['cp'] + alpha0 * (a == 0)
    return dict(cp=cp, logpost=lp, s=nxt(a, b))
