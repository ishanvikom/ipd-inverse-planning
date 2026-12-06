import jax, jax.numpy as jnp, numpy as np, json, time
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sim import make_agent, simulate
from agents import Grid
BETA, ALPHA, RHO, EPS, N = 10., 0.5, 0.8, 0.05, 300
PT = Grid.full([0.5, 0.75, 1.0], [0.2, 0.6, 1.0], [0.05, 0.3])
PRIOR = jnp.zeros(PT.K)
TYPES = {'Prosocial\npatient': (0.5, 1.0), 'Prosocial\nimpatient': (0.5, 0.2),
         'Selfish\npatient': (1.0, 1.0), 'Selfish\nimpatient': (1.0, 0.2)}
names = list(TYPES)
ag = lambda kind, n: make_agent(kind, *TYPES[n], EPS, BETA, alpha=ALPHA, rho=RHO, ptypes=PT, prior_logits=PRIOR)
res = {}
M = {k: np.zeros((4, 4)) for k in 'AB'}
curves = {}
key = jax.random.PRNGKey(1)
for kind in 'AB':
    for i, n1 in enumerate(names):
        for j, n2 in enumerate(names):
            key, k = jax.random.split(key)
            p1, p2, x1, x2 = map(np.asarray, simulate(ag(kind, n1), ag(kind, n2), k, n=N))
            M[kind][i, j] = (x1 == 0).mean()
            if i == j: curves[(kind, n1)] = ((x1 == 0).mean(0) + (x2 == 0).mean(0)) / 2
    print(kind, np.round(M[kind], 2))
res['coop_matrix'] = {k: M[k].round(3).tolist() for k in M}
res['types'] = names

# Figure 2: heatmaps + time courses
fig = plt.figure(figsize=(14, 7.5))
for c, kind in enumerate('AB'):
    ax = fig.add_subplot(2, 3, 1 + c)
    im = ax.imshow(M[kind], vmin=0, vmax=1, cmap='RdYlGn')
    for i in range(4):
        for j in range(4): ax.text(j, i, f'{M[kind][i,j]:.2f}', ha='center', va='center', fontsize=9)
    ax.set_xticks(range(4)); ax.set_xticklabels(names, fontsize=7); ax.set_yticks(range(4)); ax.set_yticklabels(names, fontsize=7)
    ax.set_xlabel('Partner type'); ax.set_ylabel('Row player type')
    ax.set_title(['A: last-round agents', 'B: inverse-planning agents'][c] + '\nrow player cooperation, 40 rounds', fontsize=10)
ax = fig.add_subplot(2, 3, 3)
d = M['B'] - M['A']
ax.imshow(d, vmin=-.5, vmax=.5, cmap='PuOr')
for i in range(4):
    for j in range(4): ax.text(j, i, f'{d[i,j]:+.2f}', ha='center', va='center', fontsize=9)
ax.set_xticks(range(4)); ax.set_xticklabels(names, fontsize=7); ax.set_yticks(range(4)); ax.set_yticklabels(names, fontsize=7)
ax.set_title('Difference (B − A)', fontsize=10)
r = np.arange(1, 41)
for c, kind in enumerate('AB'):
    ax = fig.add_subplot(2, 3, 4 + c)
    for i, n in enumerate(names):
        ax.plot(r, curves[(kind, n)], color=f'C{i}', label=n.replace('\n', ' '))
    ax.set_ylim(0, 1); ax.set_xlabel('Round'); ax.set_ylabel('P(cooperate)')
    ax.set_title(f'Same-type pairs over time — model {kind}', fontsize=10)
    if c == 0: ax.legend(fontsize=7)

# Belief trajectories: B's inference about partner traits
ax = fig.add_subplot(2, 3, 6)
Wk = np.asarray(PT.W); Gk = np.asarray(PT.G)
belief = {}
for i, n2 in enumerate(names):
    key, k = jax.random.split(key)
    out = simulate(ag('B', 'Prosocial\npatient'), ag('B', n2), k, n=N, return_beliefs=True)
    post = np.exp(np.asarray(out[4]))                 # (n, T, K)
    ew = (post * Wk).sum(-1).mean(0); eg = (post * Gk).sum(-1).mean(0)
    belief[n2.replace('\n', ' ')] = dict(E_w=ew[[0, 4, 9, 39]].round(3).tolist(), E_gamma=eg[[0, 4, 9, 39]].round(3).tolist())
    ax.plot(r, ew, color=f'C{i}', label=f'{n2.replace(chr(10)," ")}: selfishness')
    ax.plot(r, eg, color=f'C{i}', ls='--')
ax.set_xlabel('Round'); ax.set_ylabel('Posterior mean'); ax.set_ylim(0.2, 1.05)
ax.set_title('B infers partner traits\n(solid = selfishness w, dashed = patience γ)', fontsize=10)
ax.legend(fontsize=6)
res['belief_trajectories_rounds_1_5_10_40'] = belief
plt.tight_layout(); plt.savefig('fig2_2x2.png', dpi=150)

# Single-defection probe
probe = {}
fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), sharey=True)
for ax, pair in zip(axes, ['Prosocial\npatient', 'Selfish\npatient']):
    for kind, col in zip('AB', ['C0', 'C3']):
        key, k1 = jax.random.split(key)
        base = np.asarray(simulate(ag(kind, pair), ag(kind, pair), k1, n=1000)[0])
        shock = np.asarray(simulate(ag(kind, pair), ag(kind, pair), k1, n=1000, force_defect=(2, 19))[0])
        dlt = shock.mean(0) - base.mean(0)
        ax.plot(r, dlt, col, label=f'Model {kind}')
        probe[f'{kind}_{pair.replace(chr(10)," ")}'] = dict(drop_next_round=float(dlt[20]), mean_drop_rounds21_30=float(dlt[20:30].mean()),
                                                            recovered_by_round=int(20 + 1 + np.argmax(np.abs(dlt[20:]) < 0.05)) if (np.abs(dlt[20:]) < 0.05).any() else None)
    ax.axvline(20, color='gray', ls=':'); ax.axhline(0, color='k', lw=.6)
    ax.set_title(f'{pair.replace(chr(10)," ")} pair: partner defects once at round 20', fontsize=10)
    ax.set_xlabel('Round'); ax.set_xlim(15, 40)
axes[0].set_ylabel('Δ P(C) of the victim vs. no-defection'); axes[0].legend()
plt.tight_layout(); plt.savefig('fig3_single_defection.png', dpi=150)
res['single_defection'] = probe
print(json.dumps(probe, indent=1)); print(json.dumps(belief, indent=1))
json.dump(res, open('res_part2.json', 'w'), indent=1)
