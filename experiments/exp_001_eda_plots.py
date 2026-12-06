# plot_scores.py

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

# ====================== SCORE DATA ======================

data = [
    # (label, private, public, phase)
    ("Decision Tree",                  0.92779, 0.92852, "Early Models"),
    ("XGBoost",                        0.92517, 0.92769, "Early Models"),
    ("Random Forest",                  0.93336, 0.93507, "Early Models"),
    ("LightGBM (3CV)",                 0.93655, 0.93885, "Early Models"),
    ("LightGBM baseline",              0.93451, 0.93840, "Early Models"),
    ("LGBM + pseudo 0.99",             0.93619, 0.93809, "Pseudo-Labeling"),
    ("LGBM + pseudo 0.95",             0.93661, 0.93913, "Pseudo-Labeling"),
    ("LGBM + pseudo 0.90",             0.93751, 0.93954, "Pseudo-Labeling"),
    ("LGBM + pseudo 0.80",             0.93805, 0.94013, "Pseudo-Labeling"),
    ("LGBM + pseudo 0.75",             0.93820, 0.94025, "Pseudo-Labeling"),
    ("LR + fingerprints + digits",     0.93754, 0.94201, "New Features"),
    ("LR + relabel",                   0.93753, 0.94202, "New Features"),
    ("LR + pseudo + relabel",          0.93753, 0.94201, "New Features"),
    ("Deep LGBM + pseudo",             0.93887, 0.94098, "New Features"),
    ("Deep LGBM + pseudo + relabel",   0.93699, 0.94114, "New Features"),
    ("LR + target encoding",           0.94147, 0.94534, "FE v2"),
    ("Spline GLM",                     0.94312, 0.94624, "FE v2"),
    ("Spline GLM + pseudo",            0.94262, 0.94598, "FE v2"),
    ("GLM Boost (LR base)",            0.94373, 0.94753, "GLM Boost & Tiny Trees"),
    ("Tiny LGBM (4 leaves)",           0.94471, 0.94889, "GLM Boost & Tiny Trees"),
    ("Stack (4 members)",              0.94545, 0.94946, "Stacking"),
    ("Stack + CatBoost (6)",           0.94648, 0.94975, "Stacking"),
    ("Stack subsets n2",               0.94581, 0.94922, "Stacking"),
    ("Stack subsets n4",               0.94650, 0.94977, "Stacking"),
    ("Stack subsets n7",               0.94647, 0.94985, "Stacking"),
    ("Tuned stack (n6)",               0.94679, 0.95001, "Final Tuning"),
    ("Tuned stack (all 7) LR",         0.94678, 0.95002, "Final Tuning"),
    ("Tuned stack (all 7) LGBM",       0.94612, 0.94964, "Final Tuning"),
]

df = pd.DataFrame(data, columns=["label", "private", "public", "phase"])

# ====================== PLOT 1: SCORE PROGRESSION ======================

fig, ax = plt.subplots(figsize=(16, 8))

phase_colors = {
    "Early Models":           "#5b9bd5",
    "Pseudo-Labeling":        "#ed7d31",
    "New Features":           "#70ad47",
    "FE v2":                  "#ffc000",
    "GLM Boost & Tiny Trees": "#7030a0",
    "Stacking":               "#c00000",
    "Final Tuning":           "#00b0f0",
}

x = np.arange(len(df))

for phase in phase_colors:
    mask = df["phase"] == phase
    ax.scatter(x[mask], df.loc[mask, "public"],
               c=phase_colors[phase], s=100, zorder=5, label=phase,
               edgecolors='black')

ax.plot(x, df["public"], color='gray', alpha=0.3, zorder=1)

# annotate best score
best_idx = df["public"].idxmax()
ax.annotate(f'Best: {df.loc[best_idx, "public"]:.5f}',
            xy=(x[best_idx], df.loc[best_idx, "public"]),
            xytext=(x[best_idx] - 4, df.loc[best_idx, "public"] + 0.0015),
            fontsize=11, fontweight='bold',
            arrowprops=dict(arrowstyle='->', color='red'),
            color='red')

# annotate biggest jumps
for i in range(1, len(df)):
    jump = df.loc[i, "public"] - df.loc[i - 1, "public"]
    if jump > 0.002:
        ax.annotate(f'+{jump:.4f}',
                    xy=(x[i], df.loc[i, "public"]),
                    xytext=(x[i] + 0.5, df.loc[i, "public"] + 0.001),
                    fontsize=8, color='green', fontweight='bold')

ax.set_xticks(x)
ax.set_xticklabels(df["label"], rotation=45, ha='right', fontsize=8)
ax.set_ylabel('Public Score (AUC)', fontsize=12)
ax.set_title('S6E11 Credit Card Fraud — Score Progression', fontsize=14, fontweight='bold')
ax.legend(loc='lower right', fontsize=9, framealpha=0.9)
ax.grid(alpha=0.3, axis='y')
ax.set_ylim(0.925, 0.953)

plt.tight_layout()
plt.savefig('score_progression.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: score_progression.png")


# ====================== PLOT 2: PRIVATE vs PUBLIC ======================

fig, ax = plt.subplots(figsize=(10, 10))

for phase in phase_colors:
    mask = df["phase"] == phase
    ax.scatter(df.loc[mask, "public"], df.loc[mask, "private"],
               c=phase_colors[phase], s=100, zorder=5, label=phase,
               edgecolors='black', alpha=0.8)

lims = [0.925, 0.952]
ax.plot(lims, lims, 'k--', alpha=0.3, label='Perfect agreement')

# annotate best private
best_priv_idx = df["private"].idxmax()
ax.annotate(f'Best Private: {df.loc[best_priv_idx, "private"]:.5f}',
            xy=(df.loc[best_priv_idx, "public"], df.loc[best_priv_idx, "private"]),
            xytext=(0.930, 0.949),
            fontsize=11, fontweight='bold',
            arrowprops=dict(arrowstyle='->', color='red'),
            color='red')

ax.set_xlabel('Public Score (AUC)', fontsize=12)
ax.set_ylabel('Private Score (AUC)', fontsize=12)
ax.set_title('Public vs Private Score', fontsize=14, fontweight='bold')
ax.legend(loc='lower right', fontsize=9, framealpha=0.9)
ax.grid(alpha=0.3)
ax.set_xlim(0.925, 0.952)
ax.set_ylim(0.925, 0.952)

plt.tight_layout()
plt.savefig('public_vs_private.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: public_vs_private.png")


# ====================== PLOT 3: PHASE BARS (avg score per phase) ======================

fig, ax = plt.subplots(figsize=(12, 6))

phase_order = ["Early Models", "Pseudo-Labeling", "New Features",
               "FE v2", "GLM Boost & Tiny Trees", "Stacking", "Final Tuning"]

phase_avg = df.groupby('phase')['public'].mean().reindex(phase_order)
phase_max = df.groupby('phase')['public'].max().reindex(phase_order)
phase_min = df.groupby('phase')['public'].min().reindex(phase_order)

colors = [phase_colors[p] for p in phase_order]
bars = ax.bar(phase_order, phase_max.values, color=colors,
              edgecolor='black', linewidth=0.8, alpha=0.85)

# error bars showing range
for i, (lo, hi) in enumerate(zip(phase_min.values, phase_max.values)):
    ax.plot([i, i], [lo, hi], 'k-', linewidth=2, zorder=3)

# annotate max
for bar, val in zip(bars, phase_max.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.0003,
            f'{val:.5f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

ax.set_ylabel('Public Score (AUC)', fontsize=12)
ax.set_title('Best Score per Phase', fontsize=14, fontweight='bold')
ax.set_xticklabels(phase_order, rotation=30, ha='right', fontsize=9)
ax.grid(alpha=0.3, axis='y')
ax.set_ylim(0.925, 0.952)

plt.tight_layout()
plt.savefig('phase_scores.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: phase_scores.png")