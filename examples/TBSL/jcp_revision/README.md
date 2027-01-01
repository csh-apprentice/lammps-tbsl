# Production inputs of the revised JCP manuscript

These are the inputs of the eleven simulations reported in the revised manuscript
"A Scalable Time-Based Molecular Dynamics Approach for Simulating Single-Bubble Sonoluminescence".
Only file paths and internal job-control lines were changed.

| Input | N_ensem | alpha_t | Ionization |
|---|---|---|---|
| `in.1e6_noio_alpha_0`, `_0_5`, `_1` | 1e6 | 0, 0.5, 1 | none |
| `in.1e6_shortio_alpha_0`, `_0_5`, `_1` | 1e6 | 0, 0.5, 1 | short range |
| `in.1e6_full_alpha_0`, `_0_5`, `_1` | 1e6 | 0, 0.5, 1 | full range |
| `in.1e7_full_alpha_1` | 1e7 | 1 | full range |
| `in.1e8_full_alpha_1` | 1e8 | 1 | full range |

The inputs one level up (`examples/TBSL/in.*`) and in `test_1e4/` are those of the original submission.
They do not set the wall keywords (`coupling wallforce bathframe wall liquidheat real recoiltime 10000 liquidk 0.61`)
and therefore do **not** reproduce the revised results.

## Steps

```bash
# 1. lattice positions (see "Particle Initialization" in the main README)
python tools/TBSL/generate_particles_lattice.py --N 1000000 --parallel --cpus 128 --block 8 --tile 64 \
    --pilot_factor 2.0 --tau_slack 1.02 --avoid_boundary --output initialize_lattice_1e6.lammpsdata
# 2. initial velocities: Maxwell-Boltzmann at the local temperature
mpirun -np 32 lmp -in in.initialize_1e6          # writes initial_1e6.data
# 3. production run, one directory per case; output is written to the working directory
mpirun -np 2048 lmp -in in.1e6_full_alpha_1 -log run.log -screen none
# 4. temperatures as defined in Section 6.3 of the manuscript
python tools/TBSL/analysis/thermal_averages.py radial.out run.log 1e6
```

Full-range ionization is expensive at small N because the ionization radius contains many ensemble particles;
use the short-range model for quick tests. The full-range runs at alpha_t = 1 used 19,400, 77,500 and 533,000 core-hours at
N = 1e6, 1e7 and 1e8. Runs end at 10 ns (`fix tend`) or at the wall-clock limit set by `timer timeout`; continue them as
described in [../RESTART_TUTORIAL.md](../RESTART_TUTORIAL.md) with `tools/TBSL/restart/make_resume.py`.
