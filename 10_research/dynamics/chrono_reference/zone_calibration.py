"""用独立网格的无阻尼、同向双翼扭转支计算连接架与翼板的应变能权重。"""
import argparse
import json
from pathlib import Path

import numpy as np

from modal_damping import export, pairs
from ringdown import Study
from setup_case import baseline


def root_data(n):
    matrices, tips, _, _, (yoke, base, first) = export(Study(n=n, damping='coupled'))
    k = matrices[1]
    out = {}
    for name in ('T1', 'T2'):
        value, x, force, closure = pairs(matrices, tips, name, False)[name, 'same']
        kx = k@x
        a = x[yoke]@kx[yoke]/value
        panels = (~yoke) & (np.arange(len(x)) >= first)
        b = x[panels]@kx[panels]/value
        base_norm = np.linalg.norm(x[base:base+6])
        tips_t = tips[1]@x
        # 同向扭转两翼的反作用相消。核实基座近零运动、弯曲/铰线参与可忽略。
        if not (abs(a+b-1.) < 1.e-6 and 0. < min(a, b) < .5
                and max(abs(tips[0]@x)) < 1.e-5 and base_norm < 1.e-6
                and abs(tips_t[0]/tips_t[1]-1.) < 1.e-5):
            raise ArithmeticError(f'{name} 非纯扭转或能量异常 {a} {b} {base_norm} {tips_t}')
        out[name] = dict(omega_rad_s=float(np.sqrt(value)), yoke=float(a), panels=float(b),
                         base_norm=float(base_norm), force_rel=float(force), constraint_max=float(closure))
    return dict(ns=n, yoke_nc=2*n, nc=n//2, modes=out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--n', type=int, default=24)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    with baseline():
        data = root_data(args.n)
    with args.output.open('x', encoding='utf8') as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write('\n')
    print(data)
