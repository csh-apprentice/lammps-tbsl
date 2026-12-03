// Unit tests for src/tbsl_wall_bath.h (wall-frame thermal accommodation).
// Header-only: no LAMMPS instance, no MPI. Exit status 0 only if every check passed.
//
//  T1a  energy identity  dKE_lab = -heat - recoil*U           (every event, rel 1e-12)
//  T1b  radial momentum  m (v'-v).rhat = -recoil              (every event, rel 1e-12)
//  T1c  alpha = 0 leaves v bit-identical, heat = recoil = 0
//  T1d  U = 0 reproduces the legacy lab-frame rescale v' = s v, s^2 = 1-a+a*KEt/KE
//  T1e  frame invariance: v' - U rhat depends only on w = v - U rhat
//  T1f  alpha = 1 sets the wall-frame KE exactly to the target
//  T1h  an event with alpha > 0 and |w| > 0 is always applied
//  T1g  flux-weighted Maxwell gas at T_gas = T_wall (report, plus the expected sign):
//       per-event target 1.5 kT -> net heat > 0 (gas cooled below the wall temperature),
//       per-event target 2.0 kT -> net heat ~ 0 (mean KE of particles crossing a plane is 2 kT).
//
//  T2   recoil reservoir (recoiltime): identity at tau=0, momentum conservation, exponential release

#include "tbsl_wall_bath.h"

#include <cmath>
#include <cstdio>
#include <random>

using LAMMPS_NS::TBSL::wall_frame_accommodate;
using LAMMPS_NS::TBSL::WallBathEvent;
using LAMMPS_NS::TBSL::recoil_deliver;

static int nfail = 0, ncheck = 0;
static void check(bool ok, const char *name, double a, double b)
{
  ++ncheck;
  if (!ok) {
    ++nfail;
    std::printf("FAIL %-34s %.17g vs %.17g\n", name, a, b);
  }
}
static bool close(double a, double b, double rel, double absfloor)
{
  return std::fabs(a - b) <= rel * std::fmax(std::fabs(a), std::fabs(b)) + absfloor;
}

int main()
{
  std::mt19937_64 rng(20261129);
  std::normal_distribution<double> nd(0.0, 1.0);
  std::uniform_real_distribution<double> ud(0.0, 1.0);

  // Realistic magnitudes for 1e6 EP runs (real units): m ~ 3.7e5 g/mol, v ~ 1e-2 A/fs,
  // |U| up to ~1.3e-2 A/fs; target KE uses the same constant as fix wall/mdhb.
  const double KB = 1.380649e-23, NA = 6.02214076e23;
  for (int trial = 0; trial < 200000; ++trial) {
    double rh[3] = {nd(rng), nd(rng), nd(rng)};
    double n = std::sqrt(rh[0] * rh[0] + rh[1] * rh[1] + rh[2] * rh[2]);
    for (double &c : rh) c /= n;
    const double m = 373039.65593627 * (0.5 + ud(rng));
    const double U = 1.3e-2 * (2.0 * ud(rng) - 1.0);
    const double alpha = (trial % 3 == 0) ? 1.0 : ud(rng);
    const double Tbl = 300.0 * 9337.66 * (0.5 + 10.0 * ud(rng));
    const double ket = 1.5 * KB * Tbl * NA / 1e7;
    double v[3] = {1e-2 * nd(rng), 1e-2 * nd(rng), 1e-2 * nd(rng)};
    const double v0[3] = {v[0], v[1], v[2]};
    WallBathEvent e = wall_frame_accommodate(v, rh, U, m, alpha, ket);
    check(e.applied, "T1h accommodation always applied (alpha > 0)", alpha, 0.0);
    if (!e.applied) continue;

    const double ke0 = 0.5 * m * (v0[0] * v0[0] + v0[1] * v0[1] + v0[2] * v0[2]);
    const double ke1 = 0.5 * m * (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    const double scale = std::fabs(e.heat) + std::fabs(e.recoil * U) + ke0;
    check(close(e.dke_lab, -e.heat - e.recoil * U, 0.0, 1e-12 * scale), "T1a energy identity",
          e.dke_lab, -e.heat - e.recoil * U);
    check(close(ke1 - ke0, e.dke_lab, 0.0, 1e-12 * scale), "T1a dke_lab bookkeeping", ke1 - ke0,
          e.dke_lab);
    const double dpr = m * ((v[0] - v0[0]) * rh[0] + (v[1] - v0[1]) * rh[1] + (v[2] - v0[2]) * rh[2]);
    const double pscale = m * 1e-2 * 3.0;
    check(close(dpr, -e.recoil, 0.0, 1e-12 * pscale), "T1b radial momentum", dpr, -e.recoil);

    if (alpha == 1.0) {
      const double w2 = (v[0] - U * rh[0]) * (v[0] - U * rh[0]) +
          (v[1] - U * rh[1]) * (v[1] - U * rh[1]) + (v[2] - U * rh[2]) * (v[2] - U * rh[2]);
      check(close(0.5 * m * w2, ket, 1e-12, 0.0), "T1f alpha=1 hits target", 0.5 * m * w2, ket);
    }

    // T1e: boost wall and particle by the same radial velocity -> same relative outcome
    const double dU = 3e-3 * nd(rng);
    double vb[3] = {v0[0] + dU * rh[0], v0[1] + dU * rh[1], v0[2] + dU * rh[2]};
    WallBathEvent eb = wall_frame_accommodate(vb, rh, U + dU, m, alpha, ket);
    for (int k = 0; k < 3; ++k)
      check(close(vb[k] - (U + dU) * rh[k], v[k] - U * rh[k], 0.0, 1e-13), "T1e frame invariance",
            vb[k] - (U + dU) * rh[k], v[k] - U * rh[k]);
    check(close(eb.heat, e.heat, 1e-9, 1e-12 * scale), "T1e heat invariant", eb.heat, e.heat);
    check(close(eb.recoil, e.recoil, 1e-9, 1e-12 * pscale), "T1e recoil invariant", eb.recoil, e.recoil);

    // T1c
    double vz[3] = {v0[0], v0[1], v0[2]};
    WallBathEvent ez = wall_frame_accommodate(vz, rh, U, m, 0.0, ket);
    check(vz[0] == v0[0] && vz[1] == v0[1] && vz[2] == v0[2], "T1c alpha=0 bit-identical", vz[0], v0[0]);
    check(ez.heat == 0.0 && ez.recoil == 0.0, "T1c alpha=0 no exchange", ez.heat, ez.recoil);

    // T1d: U = 0 equals the legacy formula (same expression order as fix_wall_mdhb.cpp legacy branch)
    double vl[3] = {v0[0], v0[1], v0[2]};
    WallBathEvent el = wall_frame_accommodate(vl, rh, 0.0, m, alpha, ket);
    const double old_kienergy = 1.0 / 2.0 * m * (v0[0] * v0[0] + v0[1] * v0[1] + v0[2] * v0[2]);
    const double vscale = sqrt((1 - alpha + alpha * ket / old_kienergy));
    for (int k = 0; k < 3; ++k)
      check(close(vl[k], v0[k] * vscale, 1e-14, 0.0), "T1d U=0 equals legacy", vl[k], v0[k] * vscale);
    check(close(el.heat, alpha * (old_kienergy - ket), 1e-12, 1e-14 * old_kienergy), "T1d legacy heat",
          el.heat, alpha * (old_kienergy - ket));
  }

  // T1g: flux-weighted Maxwell crossing statistics, T_gas = T_wall, m = kT = 1, alpha = 1.
  {
    const double rh[3] = {1.0, 0.0, 0.0};
    for (double factor : {1.5, 2.0}) {
      double sumq = 0.0, sumq2 = 0.0, sump = 0.0, sumw = 0.0;
      const int N = 4000000;
      for (int i = 0; i < N; ++i) {
        double v[3] = {nd(rng), nd(rng), nd(rng)};
        if (v[0] <= 0.0) continue;       // moving toward the wall
        const double wgt = v[0];         // flux weighting
        WallBathEvent e = wall_frame_accommodate(v, rh, 0.0, 1.0, 1.0, factor);
        sumq += wgt * e.heat; sumq2 += wgt * e.heat * e.heat; sump += wgt * e.recoil; sumw += wgt;
      }
      const double mq = sumq / sumw, sq = std::sqrt((sumq2 / sumw - mq * mq) / (0.5 * N));
      // recoil rate per area / pressure: flux = n <v_x+> = n/sqrt(2 pi); P = n kT = 1
      const double JoverP = (sump / sumw) / std::sqrt(2.0 * M_PI);
      std::printf("T1g target %.1f kT : mean heat/event = %+.5f kT (+-%.5f), recoil/P = %+.4f\n", factor,
                  mq, sq, JoverP);
      if (factor == 1.5) check(mq > 0.45 && mq < 0.55, "T1g 1.5kT cools gas by ~0.5kT/event", mq, 0.5);
      if (factor == 2.0) check(std::fabs(mq) < 5.0 * sq + 1e-3, "T1g 2.0kT zero net heat", mq, 0.0);
    }
  }

  {
    // T2: recoil reservoir. tau<=0 is the identity; tau>0 conserves momentum to round-off for
    // variable dt, releases a single impulse as exp(-t/tau), and caps the one-step delivery at
    // impulse*dt/tau.
    double pend = 0.0;
    check(recoil_deliver(pend, 3.25, 2.0, 0.0) == 3.25 && pend == 0.0, "T2 tau=0 identity", pend, 0.0);
    std::mt19937_64 r(99);
    double sumin = 0.0, sumout = 0.0, maxfrac = 0.0; pend = 0.0;
    const double tau = 5.0e4;
    for (int i = 0; i < 400000; ++i) {
      const double dt = 1.0 + 4.5 * ud(r);
      const double imp = (ud(r) < 0.02) ? 1.0e5 * (ud(r) - 0.3) : 0.0;
      const double before = pend + imp;
      const double d = recoil_deliver(pend, imp, dt, tau);
      sumin += imp; sumout += d;
      if (before != 0.0) maxfrac = std::fmax(maxfrac, std::fabs(d / before) / (dt / tau));
    }
    check(std::fabs(sumin - sumout - pend) < 1e-9 * std::fabs(sumin), "T2 momentum conservation", sumout + pend, sumin);
    check(maxfrac <= 1.0, "T2 delivered <= pending*dt/tau", maxfrac, 1.0);
    pend = 0.0; double d0 = recoil_deliver(pend, 1.0, 2.0, tau), t = 2.0;
    for (int i = 0; i < 24999; ++i) { recoil_deliver(pend, 0.0, 2.0, tau); t += 2.0; }
    check(std::fabs(pend - std::exp(-t / tau)) < 1e-12, "T2 exponential release", pend, std::exp(-t / tau));
    std::printf("T2 reservoir: in %.6e out %.6e pending %.6e, first-step fraction %.3e (dt/tau %.3e)\n", sumin,
                sumout, pend, d0, 2.0 / tau);
  }

  std::printf("test_wall_bath: %d checks, %d failures\n", ncheck, nfail);
  return (nfail == 0 && ncheck > 0) ? 0 : 1;
}
