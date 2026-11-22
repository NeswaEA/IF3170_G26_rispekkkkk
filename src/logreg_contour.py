import os

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import animation

from models.logistic_regression import LogisticRegression


# log-loss per titik grid
def _loss_grid(x, y, t0, t1):
    out = np.empty(t0.shape)
    for r in range(t0.shape[0]):
        z = t0[r, :, None] + t1[r, :, None] * x
        out[r] = np.mean(np.logaddexp(0, z) - y * z, axis=1)
    return out


# video kontur + lintasan theta
def make_contour_video(x, y, save_path='output/figures/logreg_contour.gif', feature_name='x',
                       lr=0.5, epochs=60, batch_size=None, fps=8, grid=120, random_state=42):
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    model = LogisticRegression(lr=lr, epochs=epochs, batch_size=batch_size, record_history=True,
                               random_state=random_state).fit(x[:, None], y)
    t0s = np.array(model.history_['intercept'])
    t1s = np.array([c[0] for c in model.history_['coef']])
    losses = np.array(model.history_['loss'])

    pad0 = max(1.0, 0.4 * np.ptp(t0s))
    pad1 = max(1.0, 0.4 * np.ptp(t1s))
    g0 = np.linspace(t0s.min() - pad0, t0s.max() + pad0, grid)
    g1 = np.linspace(t1s.min() - pad1, t1s.max() + pad1, grid)
    T0, T1 = np.meshgrid(g0, g1)
    L = _loss_grid(x, y, T0, T1)

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 4.6))
    cs = ax.contour(T0, T1, L, levels=25, cmap='viridis')
    ax.clabel(cs, inline=True, fontsize=7, fmt='%.2f')
    ax.set_xlabel(r'$\theta_0$ (bias)')
    ax.set_ylabel(rf'$\theta_1$ ({feature_name})')
    path, = ax.plot([], [], 'o-', color='crimson', ms=3, lw=1.2)
    head, = ax.plot([], [], 'o', color='crimson', ms=8)

    ax2.set_xlim(0, len(losses) - 1)
    ax2.set_ylim(losses.min() * 0.98, losses.max() * 1.02)
    ax2.set_xlabel('epoch')
    ax2.set_ylabel('log-loss')
    ax2.grid(alpha=0.3)
    curve, = ax2.plot([], [], color='crimson')
    title = fig.suptitle('')
    fig.tight_layout(rect=(0, 0, 1, 0.93))

    def update(i):
        path.set_data(t0s[:i + 1], t1s[:i + 1])
        head.set_data([t0s[i]], [t1s[i]])
        curve.set_data(np.arange(i + 1), losses[:i + 1])
        title.set_text(f'epoch {i}   theta0 = {t0s[i]:.3f}   theta1 = {t1s[i]:.3f}   log-loss = {losses[i]:.4f}')
        return path, head, curve, title

    anim = animation.FuncAnimation(fig, update, frames=len(losses), interval=1000 / fps, blit=False)
    if save_path.endswith('.mp4') and not animation.writers.is_available('ffmpeg'):
        save_path = save_path[:-4] + '.gif'
    writer = animation.FFMpegWriter(fps=fps) if save_path.endswith('.mp4') else animation.PillowWriter(fps=fps)
    os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
    anim.save(save_path, writer=writer)
    plt.close(fig)
    return save_path, model


# contoh pake days_before_arrival
if __name__ == '__main__':
    import pandas as pd

    matplotlib.use('Agg')
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    df = pd.read_csv(os.path.join(root, 'data', 'train.csv'))
    col = 'days_before_arrival'
    x = df[col].fillna(df[col].median()).to_numpy(dtype=float)
    x = (x - x.mean()) / x.std()
    out, _ = make_contour_video(x, df['is_canceled'], feature_name=col,
                                save_path=os.path.join(root, 'output', 'figures', 'logreg_contour.mp4'))
    print('disimpan di', out)
