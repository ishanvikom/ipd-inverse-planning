import json, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

M1 = json.load(open('res_fit_M1.json'))
FA, FB, FR = json.load(open('res_fit_A.json')), json.load(open('res_fit_B.json')), json.load(open('res_fit_BR.json'))
BOOT = json.load(open('res_bootstrap.json'))
GA, GB, GR = json.load(open('res_gen_A.json')), json.load(open('res_gen_B.json')), json.load(open('res_gen_BR.json'))
ntest = FA['n_test']; ntrain = FA['n_train']
K = 18
rows = [('Memory-one\n1 class', M1['M1x1']['train_nll'], M1['M1x1']['test_nll'], 5),
        ('Memory-one\n3 classes', M1['M1x3']['train_nll'], M1['M1x3']['test_nll'], 17),
        ('Model A\nlast-round', FA['train_nll'], FA['test_nll'], K - 1 + 4),
        ('Model B\ninv. planning', FB['train_nll'], FB['test_nll'], K - 1 + 4),
        ('Model B-R\n+ reciprocity', FR['train_nll'], FR['test_nll'], K - 1 + 4 + 2)]
table = []
for n, tr, te, k in rows:
    table.append(dict(model=n.replace('\n', ' '), k=k, train_nll=round(tr, 1), test_nll=round(te, 1),
                      test_nll_per_dec=round(te / ntest, 4), bic_train=round(2 * tr + k * np.log(ntrain), 1),
                      test_lik_ratio_vs_chance=round(float(np.exp(-te / ntest) / 0.5), 4)))
json.dump(table, open('res_model_comparison.json', 'w'), indent=1)

tr_names = [k for k in GA if not k.startswith('_')]
def col(G, who, f):
    return np.array([f(G[t][who]) for t in tr_names])
hr1 = col(GA, 'human', lambda s: s['r1']); ar1 = col(GA, 'model', lambda s: s['r1']); br1 = col(GB, 'model', lambda s: s['r1']); rr1 = col(GR, 'model', lambda s: s['r1'])
hco = col(GA, 'human', lambda s: s['coop']); aco = col(GA, 'model', lambda s: s['coop']); bco = col(GB, 'model', lambda s: s['coop']); rco = col(GR, 'model', lambda s: s['coop'])
summ = {}
for name, x, y in (('A', ar1, hr1), ('B', br1, hr1), ('BR', rr1, hr1)):
    summ[f'r1_{name}'] = dict(r=float(np.corrcoef(x, y)[0, 1]), rmse=float(np.sqrt(((x - y) ** 2).mean())))
for name, x, y in (('A', aco, hco), ('B', bco, hco), ('BR', rco, hco)):
    summ[f'coop_{name}'] = dict(r=float(np.corrcoef(x, y)[0, 1]), rmse=float(np.sqrt(((x - y) ** 2).mean())))
H, A, B, BRp = GA['_pooled']['human'], GA['_pooled']['model'], GB['_pooled']['model'], GR['_pooled']['model']
summ['cond_rmse'] = dict(A=float(np.sqrt(((np.array(A['cond']) - H['cond']) ** 2).mean())),
                         B=float(np.sqrt(((np.array(B['cond']) - H['cond']) ** 2).mean())),
                         BR=float(np.sqrt(((np.array(BRp['cond']) - H['cond']) ** 2).mean())))
summ['pooled'] = dict(human=H, A=A, B=B, BR=BRp)
json.dump(summ, open('res_humanlike.json', 'w'), indent=1)

fig, ax = plt.subplots(1, 4, figsize=(19, 4.3))
x = np.arange(len(rows))
ax[0].bar(x, [r[2] / ntest for r in rows], color=['#bbb', '#888', 'C0', 'C3', 'C1'])
ci = {0: 'Memory-one x1 minus A', 1: 'Memory-one x3 minus A', 3: 'B minus A', 4: 'BR minus A'}
for i, k in ci.items():
    lo_, hi_ = BOOT['diffs'][k]['ci95']; a0 = rows[2][2]
    ax[0].errorbar(i, rows[i][2] / ntest, yerr=[[(rows[i][2] - (a0 + lo_)) / ntest], [((a0 + hi_) - rows[i][2]) / ntest]], color='k', capsize=3, lw=1)
ax[0].set_xticks(x); ax[0].set_xticklabels([r[0] for r in rows], fontsize=7)
lo = min(r[2] / ntest for r in rows)
ax[0].set_ylim(lo - 0.02, max(r[2] / ntest for r in rows) + 0.01)
for i, r in enumerate(rows): ax[0].text(i, r[2] / ntest + 0.001, f'{r[2]/ntest:.4f}', ha='center', fontsize=8)
ax[0].set_ylabel('Held-out NLL per decision (lower = better)'); ax[0].set_title('Fit to held-out human games\n(bars: 95% bootstrap CI of the gap to A)', fontsize=10)

ds = np.array([GA[t]['delta'] for t in tr_names])
for a_, x_, lab, c in ((ax[1], ar1, 'Model A', 'C0'), (ax[1], br1, 'Model B', 'C3'), (ax[1], rr1, 'Model B-R', 'C1')):
    a_.scatter(hr1, x_, c=c, label=f"{lab} (r={np.corrcoef(x_, hr1)[0,1]:.2f}, RMSE={np.sqrt(((x_-hr1)**2).mean()):.3f})", s=25 + 60 * (ds - 0.5))
ax[1].plot([0, 1], [0, 1], 'k:'); ax[1].set_xlabel('Human first-round cooperation'); ax[1].set_ylabel('Simulated model')
ax[1].set_title('First-round cooperation, 12 treatments\n(marker size = continuation prob. δ)', fontsize=10); ax[1].legend(fontsize=7)

lab = ['Round 1', 'after CC', 'after CD\n(I was suckered)', 'after DC\n(I exploited)', 'after DD']
w = 0.2
for i, (s, n, c) in enumerate(((H, 'Humans', 'k'), (A, 'Model A', 'C0'), (B, 'Model B', 'C3'), (BRp, 'Model B-R', 'C1'))):
    ax[2].bar(np.arange(5) + (i - 1.5) * w, s['cond'], w, color=c, label=n, alpha=0.8)
ax[2].set_xticks(range(5)); ax[2].set_xticklabels(lab, fontsize=7); ax[2].set_ylabel('P(cooperate)')
ax[2].set_title('Response to the previous round (all games pooled)', fontsize=10); ax[2].legend(fontsize=7)

r = np.arange(1, 11)
for s, n, c in ((H, 'Humans', 'k'), (A, 'Model A', 'C0'), (B, 'Model B', 'C3'), (BRp, 'Model B-R', 'C1')):
    ax[3].plot(r, s['by_round'], color=c, marker='o', ms=3, label=n)
ax[3].set_xlabel('Round'); ax[3].set_ylabel('P(cooperate)'); ax[3].set_ylim(0, 1)
ax[3].set_title('Cooperation over rounds (pooled)', fontsize=10); ax[3].legend(fontsize=7)
plt.tight_layout(); plt.savefig('fig4_fit.png', dpi=150)
print(json.dumps(table, indent=1)); print(json.dumps({k: v for k, v in summ.items() if k != 'pooled'}, indent=1))
print('cond human', np.round(H['cond'], 3), 'A', np.round(A['cond'], 3), 'B', np.round(B['cond'], 3), 'BR', np.round(BRp['cond'], 3)); print('by_round', {k: np.round(v['by_round'][:10:9], 2).tolist() for k, v in dict(H=H, A=A, B=B, BR=BRp).items()})
