"""可选绘图。先运行 demo.py。只画 18 自由度名义试算中 201 个原始时间点。"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent / 'results'


def panel(i, t, y, label, unit, color):
    plt.subplot(2, 2, i)
    plt.plot(t, y, color=color, linewidth=2.2)
    plt.title(label, loc='left', fontsize=12, color='#162d44', pad=8)
    plt.xlabel('Time (s)')
    plt.ylabel(unit)
    plt.xlim(t[0], t[-1])
    plt.grid(True, color='#dde5ec', linewidth=.65)
    plt.tick_params(direction='in', top=True, right=True)


def main():
    a = np.loadtxt(OUT/'predicted_18dof.csv', delimiter=',', skiprows=1)
    t = a[:, 0]
    plt.figure(figsize=(9.6, 6.2))
    plt.suptitle('S29-R    |    Free-floating response to a constant 0.05 N m torque at A1',
                 fontsize=14, color='#162d44', y=.97)
    panel(1, t, np.rad2deg(a[:, 8]-a[0, 8]), '(a)  Driven joint A1', 'Angle change (deg)', '#14669b')
    panel(2, t, np.rad2deg(a[:, 16]-a[0, 16]), '(b)  Unactuated joint B1', 'Angle change (deg)', '#af4a22')
    panel(3, t, 1000*np.linalg.norm(a[:, 1:4]-a[0, 1:4], axis=1),
          '(c)  Base origin C', 'Displacement (mm)', '#14669b')
    panel(4, t, a[:, 57], '(d)  Base attitude', 'Rotation angle (deg)', '#af4a22')
    plt.subplots_adjust(left=.1, right=.96, bottom=.11, top=.85, wspace=.31, hspace=.56)
    plt.savefig(OUT/'response.png', dpi=175)
    plt.close()


if __name__ == '__main__':
    main()
