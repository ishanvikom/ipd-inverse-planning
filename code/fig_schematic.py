import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
def box(ax, x, y, w, h, text, fc, ec='#333', fs=8.5, bold=False):
    ax.add_patch(FancyBboxPatch((x - w/2, y - h/2), w, h, boxstyle='round,pad=0.02,rounding_size=0.03', fc=fc, ec=ec, lw=1))
    ax.text(x, y, text, ha='center', va='center', fontsize=fs, weight='bold' if bold else 'normal', wrap=True)
def arrow(ax, x0, y0, x1, y1, txt=None, c='#333'):
    ax.annotate('', xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle='->', color=c, lw=1.2))
    if txt: ax.text((x0+x1)/2 + 0.02, (y0+y1)/2, txt, fontsize=7.5, color='#555', va='center')
SH = '#e8e8e8'; AC = '#d6e6f5'; BC = '#f8d9d4'
# Model A
ax = axes[0]; ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')
ax.set_title('Model A: last-round (MDP) agent', fontsize=10, weight='bold')
box(ax, 0.5, 0.88, 0.62, 0.11, "History: partner's last move $b_{t-1}$", SH)
box(ax, 0.5, 0.63, 0.86, 0.16, "Behavioral partner model\n$c \\leftarrow (1-\\alpha)c + \\alpha[b_{t-1}=C]$\n$P(b=C\\mid s) = c\\,(1-\\rho[\\mathrm{I\\ defected}])$", AC)
box(ax, 0.5, 0.36, 0.86, 0.15, "Shared planner (own traits $w,\\gamma,\\varepsilon$)\nsoft value iteration over last outcome $s$", SH)
box(ax, 0.5, 0.11, 0.42, 0.1, 'Choice $a_t$ ~ softmax$(\\beta Q)$', SH)
arrow(ax, 0.5, 0.825, 0.5, 0.715); arrow(ax, 0.5, 0.55, 0.5, 0.44); arrow(ax, 0.5, 0.285, 0.5, 0.165)
# Model B
ax = axes[1]; ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')
ax.set_title('Model B: inverse-planning (POMDP) agent', fontsize=10, weight='bold')
box(ax, 0.5, 0.88, 0.62, 0.11, 'History: all moves $h_t = (a_{1:t-1}, b_{1:t-1})$', SH)
box(ax, 0.265, 0.63, 0.46, 0.17, "Inverse planning\n$P(\\tau\\mid h_t)\\propto P(\\tau)\\prod_k \\pi_\\tau(b_k)$\n$\\tau=(w,\\gamma,\\varepsilon)$ [+ reciprocity $r$ in B-R]", BC, fs=8)
box(ax, 0.77, 0.63, 0.40, 0.17, "Partner's belief\nabout me $c^p$\n(updated by my moves)", BC, fs=8)
box(ax, 0.5, 0.36, 0.86, 0.15, "Shared planner (own traits $w,\\gamma,\\varepsilon$)\nreputation MDP over state $(s, c^p)$", SH)
box(ax, 0.5, 0.11, 0.42, 0.1, 'Choice $a_t$ ~ softmax$(\\beta Q)$', SH)
arrow(ax, 0.4, 0.825, 0.3, 0.72); arrow(ax, 0.6, 0.825, 0.72, 0.72)
arrow(ax, 0.3, 0.545, 0.4, 0.44); arrow(ax, 0.72, 0.545, 0.62, 0.44)
arrow(ax, 0.5, 0.285, 0.5, 0.165)
plt.tight_layout()
plt.savefig('fig0_models.png', dpi=200)
