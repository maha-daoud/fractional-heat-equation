from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

L = 20.0
N = 256
R = 1.0
svals = np.array([0.2, 0.4, 0.6, 0.8, 1.0])
times = np.linspace(0.0, 0.6, 25)
plot_times = (0.10, 0.30, 0.60)
floor = 1e-12
out = Path(__file__).resolve().parent / 'results'


def solve():
    dx = L / N
    x = np.linspace(-L / 2, L / 2, N, endpoint=False)
    X, Y = np.meshgrid(x, x, indexing='xy')
    r = np.hypot(X, Y)
    u0 = np.zeros_like(r)
    mask = r < R
    u0[mask] = np.exp(1 - 1 / (1 - (r[mask] / R)**2))
    k = 2 * np.pi * np.fft.fftfreq(N, d=dx)
    KX, KY = np.meshgrid(k, k, indexing='xy')
    K2 = KX**2 + KY**2
    U0 = np.fft.fft2(u0)
    U = np.empty((len(svals), len(times), N, N))
    for j, s in enumerate(svals):
        multiplier = K2**s
        for n, t in enumerate(times):
            U[j, n] = np.fft.ifft2(np.exp(-t * multiplier) * U0).real
    return x, r, dx, u0, U


def verify(dx, u0, U):
    assert np.isfinite(U).all()
    error_initial = np.max(np.abs(U[:, 0] - u0))
    mass0 = dx**2 * u0.sum()
    mass = dx**2 * U.sum(axis=(-2, -1))
    error_mass = np.max(np.abs(mass - mass0))
    energy = dx**2 * np.sum(U**2, axis=(-2, -1))
    energy_increase = np.max(np.diff(energy, axis=1))
    separation = min(np.max(np.abs(U[j, -1] - U[j+1, -1]))
                     for j in range(len(svals)-1))
    assert error_initial < 1e-12
    assert error_mass < 1e-10
    assert energy_increase <= 1e-10
    assert separation > 1e-3
    assert np.min(U) > -1e-10
    print(f'Initial condition max error: {error_initial:.3e}')
    print(f'Maximum mass conservation error: {error_mass:.3e}')
    print(f'Maximum L2-energy change per frame: {energy_increase:.3e}')
    print(f'Minimum final adjacent-order separation (L-infinity): {separation:.3e}')
    print(f'Minimum solution value: {np.min(U):.3e}')
    print('Numerical checks passed.')


def frame(fig):
    fig.canvas.draw()
    return Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy())


def write_gif(path, frames):
    palette_frames = [im.quantize(colors=256, method=Image.Quantize.MEDIANCUT)
                      for im in frames]
    palette_frames[0].save(path, save_all=True,
                           append_images=palette_frames[1:],
                           duration=250, loop=0, disposal=2, optimize=False)
    with Image.open(path) as gif:
        assert gif.n_frames == len(frames)
        assert gif.info['loop'] == 0
        for n in range(gif.n_frames):
            gif.seek(n)
            assert gif.info.get('duration') == 250


def snapshots(t):
    return any(np.isclose(t, p, atol=1e-12, rtol=0) for p in plot_times)


def render(x, r, dx, u0, U):
    out.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size': 11, 'figure.facecolor': 'white',
                         'axes.facecolor': 'white', 'savefig.facecolor': 'white'})
    colors = plt.colormaps['viridis'](np.linspace(0.10, 0.95, len(svals)))
    extent = [x[0]-dx/2, x[-1]+dx/2, x[0]-dx/2, x[-1]+dx/2]
    fig, axs = plt.subplots(1, len(svals), figsize=(16, 3.2), dpi=150)
    fig.subplots_adjust(left=0.012, right=0.943, bottom=0.035, top=0.83, wspace=0.13)
    title = fig.suptitle('', y=0.98)
    images = []
    for ax, s in zip(axs, svals):
        im = ax.imshow(np.log10(np.maximum(u0, floor)), extent=extent,
                       origin='lower', cmap='magma', vmin=-9, vmax=0,
                       interpolation='nearest')
        images.append(im)
        ax.set_title(f's={s:.1f}')
        ax.set_xticks([])
        ax.set_yticks([])
    cax = fig.add_axes([0.955, 0.17, 0.007, 0.63])
    fig.colorbar(images[-1], cax=cax, ticks=[-8, -6, -4, -2, 0])
    frames = []
    for n, t in enumerate(times):
        title.set_text(f't={t:.2f}')
        for j, im in enumerate(images):
            im.set_data(np.log10(np.maximum(U[j, n], floor)))
        image = frame(fig)
        frames.append(image)
        if snapshots(t):
            image.save(out / f'heatmaps_t{t:.2f}.png')
    write_gif(out / 'fractional_heat_log_heatmaps.gif', frames)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.6, 4.7), dpi=150)
    fig.subplots_adjust(left=0.13, right=0.97, bottom=0.13, top=0.89)
    mid = int(np.argmin(np.abs(x)))
    lines = []
    for j, s in enumerate(svals):
        line, = ax.semilogy(x, np.maximum(U[j, 0, mid], floor), color=colors[j],
                           linewidth=2.2, label=f's={s:.1f}')
        lines.append(line)
    ax.set(xlim=(-8, 8), ylim=(1e-9, 1.2), xlabel='x', ylabel='u(t,x,0)')
    title = ax.set_title('')
    ax.legend(loc='lower center', ncol=3, frameon=False)
    frames = []
    for n, t in enumerate(times):
        title.set_text(f't={t:.2f}')
        for j, line in enumerate(lines):
            line.set_ydata(np.maximum(U[j, n, mid], floor))
        image = frame(fig)
        frames.append(image)
        if snapshots(t):
            image.save(out / f'cross_sections_t{t:.2f}.png')
    write_gif(out / 'fractional_heat_cross_sections.gif', frames)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.6), dpi=150, layout='constrained')
    for j, s in enumerate(svals):
        tail = dx**2 * U[j][:, r > 2].sum(axis=1)
        ax.plot(times, tail, color=colors[j], linewidth=2, label=f's={s:.1f}')
    ax.set(xlabel='t', ylabel='Mass outside r=2')
    ax.legend(frameon=False)
    fig.savefig(out / 'tail_mass.png', dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4.4), dpi=150, layout='constrained')
    im = ax.imshow(u0, extent=extent, origin='lower', cmap='magma', vmin=0, vmax=1)
    ax.set_title('Initial data')
    ax.set_xticks([])
    ax.set_yticks([])
    fig.colorbar(im, ax=ax)
    fig.savefig(out / 'initial_data.png', dpi=150)
    plt.close(fig)
    print(f'Generated GIFs and PNG figures in {out}')


def main():
    x, r, dx, u0, U = solve()
    verify(dx, u0, U)
    render(x, r, dx, u0, U)


if __name__ == '__main__':
    main()
