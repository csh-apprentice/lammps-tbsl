/* -*- c++ -*- ----------------------------------------------------------
   TBSL: deterministic thermal accommodation of one gas particle at the
   moving bubble wall ("bathframe wall" of fix wall/mdhb). Header-only so the
   arithmetic can be unit-tested without a LAMMPS instance.

   Units are those of fix wall/mdhb (LAMMPS "real"): mass g/mol, velocity
   Angstrom/fs, kinetic energy g/mol*Angstrom^2/fs^2 (multiply by 1e7/NA for J).

   The rule is the printed one (T_r = (1-alpha) T_i + alpha T_bl, speeds rescaled),
   with T_i measured in the frame of the wall, which moves radially with speed U:
     w      = v - U rhat
     s^2    = 1 - alpha + alpha * ke_target / (0.5 m |w|^2)
     v'     = U rhat + s w
     heat   = alpha * (0.5 m |w|^2 - ke_target)      gas -> liquid
     recoil = m (1 - s) (w . rhat)                    radial momentum gas -> liquid
   Identity (exact for every event):
     0.5 m |v'|^2 - 0.5 m |v|^2 = -heat - recoil * U
------------------------------------------------------------------------- */

#ifndef LMP_TBSL_WALL_BATH_H
#define LMP_TBSL_WALL_BATH_H

#include <cmath>

namespace LAMMPS_NS {
namespace TBSL {

  struct WallBathEvent {
    bool applied;    // false if |w| == 0 (no well-defined rescale)
    double s;        // velocity scale factor applied to w
    double heat;     // energy given to the liquid
    double recoil;   // radial momentum given to the liquid (outward positive)
    double dke_lab;  // change of the particle's lab-frame kinetic energy
    double wn_in;    // wall-frame normal velocity (w . rhat) before the event (> 0: into the wall)
  };

  // v: particle velocity (modified in place); rhat: unit outward normal at the
  // contact point; U: radial wall velocity; m: particle mass.
  inline WallBathEvent wall_frame_accommodate(double *v, const double *rhat, double U, double m,
                                              double alpha, double ke_target)
  {
    WallBathEvent e{false, 1.0, 0.0, 0.0, 0.0, 0.0};
    if (alpha == 0.0) return e;   // adiabatic wall: leave v bit-identical (U rhat + (v - U rhat) would round)
    const double ux = U * rhat[0], uy = U * rhat[1], uz = U * rhat[2];
    const double wx = v[0] - ux, wy = v[1] - uy, wz = v[2] - uz;
    const double kew = 0.5 * m * (wx * wx + wy * wy + wz * wz);
    e.wn_in = wx * rhat[0] + wy * rhat[1] + wz * rhat[2];
    if (!(kew > 0.0)) return e;
    const double ke_lab_old = 0.5 * m * (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    e.applied = true;
    e.s = std::sqrt(1.0 - alpha + alpha * ke_target / kew);
    e.heat = alpha * (kew - ke_target);
    e.recoil = m * (1.0 - e.s) * (wx * rhat[0] + wy * rhat[1] + wz * rhat[2]);
    v[0] = ux + e.s * wx;
    v[1] = uy + e.s * wy;
    v[2] = uz + e.s * wz;
    e.dke_lab = 0.5 * m * (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) - ke_lab_old;
    return e;
  }

}    // namespace TBSL
}    // namespace LAMMPS_NS

#endif
