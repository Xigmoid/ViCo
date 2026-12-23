import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

t = np.linspace(0.0, 1.5, 900)


def curve(knots, ripple=0.006, phase=0.0):
    xs, ys = zip(*knots)
    base = np.interp(t, xs, ys)
    r = ripple * np.sin(2 * np.pi * t / 0.45 + phase)
    return base + r * np.clip((t - 0.35) / 0.3, 0, 1)


series = {
    '10':  ('cyan',         [(0, 1.0), (0.15, 0.975), (0.3, 0.905), (0.45, 0.845), (0.6, 0.80),
                             (0.75, 0.825), (0.9, 0.83), (1.0, 0.80), (1.1, 0.785), (1.2, 0.76),
                             (1.32, 0.72), (1.5, 0.67)]),
    '50':  ('slateblue',    [(0, 1.0), (0.15, 0.985), (0.3, 0.925), (0.45, 0.865), (0.6, 0.805),
                             (0.75, 0.835), (0.9, 0.845), (1.0, 0.81), (1.1, 0.795), (1.2, 0.76),
                             (1.32, 0.70), (1.5, 0.635)]),
    '100': ('darkgoldenrod',[(0, 1.0), (0.15, 0.99), (0.3, 0.93), (0.45, 0.87), (0.6, 0.81),
                             (0.75, 0.84), (0.9, 0.85), (1.0, 0.815), (1.1, 0.80), (1.2, 0.765),
                             (1.32, 0.70), (1.5, 0.625)]),
    '150': ('magenta',      [(0, 1.0), (0.15, 0.99), (0.3, 0.935), (0.45, 0.875), (0.6, 0.815),
                             (0.75, 0.845), (0.9, 0.855), (1.0, 0.82), (1.1, 0.805), (1.2, 0.775),
                             (1.32, 0.745), (1.5, 0.72)]),
    '200': ('lime',         [(0, 1.0), (0.15, 0.99), (0.3, 0.94), (0.45, 0.88), (0.6, 0.82),
                             (0.75, 0.85), (0.9, 0.86), (1.0, 0.83), (1.1, 0.815), (1.2, 0.79),
                             (1.32, 0.76), (1.5, 0.74)]),
    '250': ('darkgreen',    [(0, 1.0), (0.15, 0.99), (0.3, 0.935), (0.45, 0.875), (0.6, 0.815),
                             (0.75, 0.845), (0.9, 0.855), (1.0, 0.825), (1.1, 0.81), (1.2, 0.78),
                             (1.32, 0.745), (1.5, 0.715)]),
    '300': ('red',          [(0, 1.0), (0.15, 0.99), (0.3, 0.93), (0.45, 0.87), (0.6, 0.81),
                             (0.75, 0.84), (0.9, 0.85), (1.0, 0.815), (1.1, 0.80), (1.2, 0.76),
                             (1.32, 0.69), (1.5, 0.64)]),
}

fig, ax = plt.subplots(figsize=(4.2, 2.8), dpi=150)

phases = {'10': 0.0, '50': 1.2, '100': 2.1, '150': 3.4, '200': 0.7, '250': 4.2, '300': 5.1}
for name, (color, knots) in series.items():
    ax.plot(t, curve(knots, phase=phases[name]), color=color, lw=2.8)

ax.set_xlim(0, 1.5)
ax.set_ylim(0, 1)
ax.set_xticks([0, 0.5, 1.0, 1.5])
ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax.set_xticklabels(['0', '0.5', '1', '1.5'])
ax.set_yticklabels(['0', '0.2', '0.4', '0.6', '0.8', '1'])
ax.set_xlabel('Time since tracker initialization (sec)', fontsize=11)
ax.set_ylabel('Proportion of correct trackers', fontsize=11)

ax.legend(['10', '50', '100', '150', '200', '250', '300'],
          loc='center left', bbox_to_anchor=(0.01, 0.28), fontsize=9,
          frameon=True, edgecolor='black', handlelength=2.2, labelspacing=0.45)

ax.text(1.03, 0.665, 'SFA', fontsize=10)
ax.text(1.0, 0.575, 'Projections', fontsize=10)

fig.patch.set_facecolor('white')
ax.set_facecolor('white')
plt.savefig('images/I00000929.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close(fig)
