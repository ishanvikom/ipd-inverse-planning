"""
Core cognitive machinery for the iterated Prisoner's Dilemma project, written in memo.

Conventions
-----------
Actions:  0 = Cooperate (C), 1 = Defect (D)
States (from the planner's own perspective, i.e. last round's (my move, other's move)):
    0 = start (no history), 1 = CC, 2 = CD, 3 = DC, 4 = DD
    next state after (a, b) = 1 + 2a + b
Payoffs are normalised per game so that S = 0 and T = 1:  pay = [R, S, T, P].

Agent traits
------------
w     : selfishness. Utility = w * own payoff + (1 - w) * partner payoff.
gamma : delay discounting / patience (multiplied with the game's continuation prob).
eps   : volatility / unpredictability (probability the intended move is replaced by a
        uniformly random one).
beta  : softmax rationality.
"""
import jax
import jax.numpy as jnp
from memo import memo

A = jnp.arange(2)        # C, D
S = jnp.arange(5)        # start, CC, CD, DC, DD


@jax.jit
def nxt(a, b):
    return 1 + 2 * a + b


@jax.jit
def own_pay(a, b, pay):
    # pay = [R, S, T, P]
    return jnp.where(a == 0, jnp.where(b == 0, pay[0], pay[1]),
                             jnp.where(b == 0, pay[2], pay[3]))


@jax.jit
def util(a, b, w, pay):
    return w * own_pay(a, b, pay) + (1.0 - w) * own_pay(b, a, pay)


@jax.jit
def p_other(b, s, theta):
    # theta[s] = believed probability that the other cooperates in state s
    return jnp.where(b == 0, theta[s], 1.0 - theta[s])


@jax.jit
def get(V, s):
    return V[s]


# --------------------------------------------------------------------------
# One Bellman backup of the memory-one planner, expressed in memo.
# The planner knows the current state s and its candidate action a, imagines the
# other player's response b drawn from its partner model theta[s], and evaluates
# immediate utility plus discounted value of the successor state.
# --------------------------------------------------------------------------
@memo
def bellman[s: S, a: A](w, gam, theta: ..., V: ..., pay: ...):
    planner: knows(s, a)
    planner: given(b in A, wpp=p_other(b, s, theta))
    return E[util(a, planner.b, w, pay) + gam * get(V, nxt(a, planner.b))]


def plan(w, gam, beta, theta, pay, iters=40):
    """Soft value iteration (agent assumes its future self is also beta-softmax).
    Returns Q[s, a]."""
    def body(_, V):
        Q = bellman(w, gam, theta, V, pay)
        pi = jax.nn.softmax(beta * Q, axis=-1)
        return (pi * Q).sum(-1)
    V = jax.lax.fori_loop(0, iters, body, jnp.zeros(5))
    return bellman(w, gam, theta, V, pay)


def policy_from_Q(Q, beta, eps):
    """P(C | s) given Q[s, a], softmax beta and tremble eps."""
    pi = jax.nn.softmax(beta * Q, axis=-1)[..., 0]
    return (1 - eps) * pi + eps * 0.5


# --------------------------------------------------------------------------
# Bayesian theory-of-mind update in memo: an observer with a prior over the
# partner's latent type watches the partner's move and updates its beliefs.
# --------------------------------------------------------------------------
K_MAX = 64
Tidx = jnp.arange(K_MAX)


@jax.jit
def lik(tau, b, pc):
    return jnp.where(b == 0, pc[tau], 1.0 - pc[tau])


@jax.jit
def pr(tau, prior):
    return prior[tau]


@memo
def tom_update[tau: Tidx](b, prior: ..., pc: ...):
    observer: knows(tau)
    observer: thinks[
        partner: chooses(tau in Tidx, wpp=pr(tau, prior)),
        partner: chooses(m in A, wpp=lik(tau, m, pc)),
    ]
    observer: observes_that[partner.m == b]
    return observer[Pr[partner.tau == tau]]
