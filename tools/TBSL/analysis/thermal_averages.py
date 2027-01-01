#!/usr/bin/env python3
"""Flow-subtracted gas temperatures of a TBSL run, as defined in the JCP manuscript (Section 6.3 and Appendix E).

For every sampled configuration of the fix ave/chunk output (bin/sphere shells) this script
  1. merges shells from the center outward into groups of at least --min-count simulated particles,
  2. subtracts the mean radial flow of each group:  T = T_kin (1 - <v_r>^2 / <v^2>),
  3. writes
       T_V   = sum V_j T_j / sum V_j   (volume-weighted; V_j = part of the shell inside the bubble)
       T_M   = sum N_j T_j / sum N_j   (particle- = mass-weighted)
       T_M_kin                         (T_M including the radial flow)
       T_center                        (particle average over r <= R/10)
       T_max                           (largest group value in shells with at least --min-bin particles)
Empty shells are excluded from all sums. Only NumPy is needed.

usage: thermal_averages.py radial.out run.log N_ensem [--window 1.0] [-o averages.csv]
"""
import argparse
import numpy as np

N_REAL = 101325 * 4 / 3 * np.pi * (4.5e-6) ** 3 / (1.380649e-23 * 300)   # atoms in the bubble, R0 = 4.5 um


def read_thermo(path):
    """Step -> (time in ns, bubble radius in Angstrom) from the LAMMPS log."""
    out, col = {}, None
    with open(path) as fh:
        for line in fh:
            f = line.split()
            if f and f[0] == 'Step' and 'Time' in f and 'v_SLradius' in f:
                col = f.index('Time'), f.index('v_SLradius'), len(f)
            elif col and len(f) == col[2] and f[0].isdigit():
                out[int(f[0])] = float(f[col[0]]) * 1e-6, float(f[col[1]])
            elif f and f[0] == 'Loop':
                col = None
    return out


def read_radial(path, wanted):
    """Yield (step, array[bin, (r, N, temp, v_r, v^2)]) for the steps in `wanted`."""
    with open(path) as fh:
        fh.readline(), fh.readline()
        names = fh.readline().lstrip('#').split()
        use = [names.index(k) for k in ('Coord1', 'Ncount', 'temp', 'v_radial_velocity', 'v_speed_squared')]
        while True:
            head = fh.readline().split()
            if not head:
                return
            lines = [fh.readline() for _ in range(int(head[1]))]
            if int(head[0]) in wanted and lines[-1]:
                yield int(head[0]), np.array([[float(f[k]) for k in use] for f in map(str.split, lines)])


def groups(count, minimum):
    """Group index of each shell; an incomplete last group is kept separate, as in the manuscript."""
    index, total, g = np.zeros(len(count), int), 0.0, 0
    for i, c in enumerate(count):
        index[i] = g
        total += c
        if total >= minimum:
            total, g = 0.0, g + 1
    return index


def evaluate(shells, radius, scale, min_count=100, min_bin=10):
    r, n, temp, vr, v2 = shells.T
    g = groups(n, min_count)
    size = np.bincount(g, n)
    mean = lambda x: np.divide(np.bincount(g, n * x), size, out=np.zeros_like(size), where=size > 0)[g]
    t_kin, u, s = mean(temp) / scale, mean(vr), mean(v2)
    t = t_kin * np.clip(1 - np.divide(u * u, s, out=np.zeros_like(s), where=s > 0), 0, 1)
    half = (r[1] - r[0]) / 2
    vol = (np.minimum(r + half, radius) ** 3 - np.minimum(r - half, radius) ** 3) * (n > 0)
    core = n * (r <= radius / 10)
    if core.sum() == 0:
        core = n * (np.arange(len(n)) < np.argmax(n > 0) + 3)
    return ((vol * t).sum() / vol.sum(), (n * t).sum() / n.sum(), (n * t_kin).sum() / n.sum(),
            (core * t).sum() / core.sum(), t[n >= min_bin].max())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('radial'), p.add_argument('log'), p.add_argument('n_ensem', type=float)
    p.add_argument('--window', type=float, default=None, help='only configurations within +- this time (ns) of the minimum radius')
    p.add_argument('--min-count', type=int, default=100)
    p.add_argument('--min-bin', type=int, default=10)
    p.add_argument('-o', '--output', default='thermal_averages.csv')
    a = p.parse_args()
    thermo = read_thermo(a.log)
    t_min = min(thermo.values(), key=lambda x: x[1])[0]
    wanted = {s for s, (t, _) in thermo.items() if a.window is None or abs(t - t_min) <= a.window}
    rows = [(s, *thermo[s], *evaluate(x, thermo[s][1], N_REAL / a.n_ensem, a.min_count, a.min_bin)) for s, x in read_radial(a.radial, wanted)]
    rows = np.array(rows)
    np.savetxt(a.output, rows, delimiter=',', header='step,time_ns,radius_A,T_V,T_M,T_M_kin,T_center,T_max', comments='', fmt='%.10g')
    print('minimum radius %.4f um at %.4f ns' % (min(x[1] for x in thermo.values()) * 1e-4, t_min))
    for k, name in enumerate(('T_V', 'T_M', 'T_M_kin', 'T_center', 'T_max'), 3):
        j = rows[:, k].argmax()
        print('peak %-8s %8.0f K at t - t_min = %+.3f ns' % (name, rows[j, k], rows[j, 1] - t_min))


if __name__ == '__main__':
    main()
