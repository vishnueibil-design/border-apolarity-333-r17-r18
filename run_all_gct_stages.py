#!/usr/bin/env python3
r"""Run all 22 GCT Research Suite stages (Stages 1 through 9) sequentially."""
# Author: Vishnu Kumar Panchal (vishnu.eibil@gmail.com) | Kota, Rajasthan, India | 2026

import os
import subprocess
import sys
import time

STAGES = [
    ("Stage 1: Grenet, Lie Stabilizers, Hunter, Murnaghan-Nakayama", ["provers/gct_lab_stage1.py", "--saxl-max-k", "5"]),
    ("Stage 2 (Track B): Plethysm, Foulkes & HWV Proofs", ["provers/gct_lab_stage2_track_b.py", "--max-det3-deg", "6", "--rank-checks", "8"]),
    ("Stage 3 (Frontier 1): Koszul Flattenings & Border Apolarity", ["provers/gct_lab_stage3_frontier1.py"]),
    ("Stage 4: <3,3,3> Border Apolarity (>= 17 Proof)", ["provers/gct_lab_stage4_333_frontier.py"]),
    ("Stage 5: <3,3,3> r=17 Multidegree & Positive Controls", ["provers/gct_lab_stage5_r17_attack.py"]),
    ("Stage 5.2: Smoothability, Massey & Coupled (1,1,1)", ["provers/gct_lab_stage5_2_smoothability.py"]),
    ("Stage 5.3: Frozen-5 & Jacobian Non-Smoothability", ["provers/gct_lab_stage5_3_nonsmoothability.py"]),
    ("Stage 5.4: Complete 16/16 Branch Closure of Ideal #156", ["provers/gct_lab_stage5_4_closure.py"]),
    ("Stage 6: Exhaustive Global r=17 Border Apolarity Atlas", ["provers/gct_lab_stage6_r17_global_map.py"]),
    ("Stage 6.2: Zero-Slack Massey & 53-Ideal Saturation Sweep", ["provers/gct_lab_stage6_2_active_smoothability.py"]),
    ("Stage 6.3: 63 Generic P^1 & Remaining Orbits Closure", ["provers/gct_lab_stage6_3_p1_and_orbits_closure.py"]),
    ("Stage 6.4: Active P^1 & Top Discrete Hubs Closure", ["provers/gct_lab_stage6_4_hub_and_p1_closure.py"]),
    ("Stage 6.5: Final 7 Orbits Closure (424/424 generic)", ["provers/gct_lab_stage6_5_final_7_orbits_closure.py"]),
    ("Stage 7: Parametric Symbolic P^1, #156 16/16 & 3-Prime Verification", ["provers/gct_lab_stage7_parametric_and_multiprime.py"]),
    ("Stage 8: Higher-Order Massey Cone C_2 & 3rd/4th-Order Closure (D#20, D#55)", ["provers/gct_lab_stage8_higher_order_massey.py"]),
    ("Stage 8.2: Exact Rational-Curve Closure of Q_C (5/5 D#20 & D#55)", ["provers/gct_lab_stage8_2_qc_rational_closure.py"]),
    ("Stage 8.3: Exact Formal Closure of Core Hubs D#41 & D#67 (+ D#12, D#54)", ["provers/gct_lab_stage8_3_d41_d67_closure.py"]),
    ("Stage 8.4: Final 5 Symmetry Classes C_2 Cones & Higher-Order Audit", ["provers/gct_lab_stage8_4_final_orbits_and_p1_closure.py"]),
    ("Stage 8.5: Vector Pade & Deg-6 Arc Closure (P1g#193/205 & D#157/177)", ["provers/gct_lab_stage8_5_pade_and_final_closures.py"]),
    ("Stage 8.7: D#223/D#225 Q_0 Exact Z[t,y3] Conic & QQ Proof", ["provers/gct_lab_stage8_7_d223_q0_exact_conic.py"]),
    ("Stage 8.8: P^1 Jump-Pole Audit, P1#207 L_0 & [1:1] Special Classes", ["provers/gct_lab_stage8_8_p1_poles_and_207_closure.py"]),
    ("Stage 9: Exact Characteristic-0 QQ Verification Certificate", ["provers/gct_lab_stage9_exact_qq_certificate.py"]),
]


def main() -> None:
    root = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.join(root, "output_reports")
    os.makedirs(out_dir, exist_ok=True)
    t_start = time.perf_counter()

    for label, cmd in STAGES:
        print(f"\n>>> RUNNING {label} ...")
        t0 = time.perf_counter()
        full_cmd = [sys.executable, os.path.join(root, cmd[0])] + cmd[1:]
        res = subprocess.run(full_cmd, cwd=out_dir)
        if res.returncode != 0:
            print(f"FAILED: {label} (exit code {res.returncode})")
            sys.exit(res.returncode)
        print(f"<<< PASSED {label} in {time.perf_counter() - t0:.2f}s")

    print(f"\nALL {len(STAGES)} GCT STAGES (1 THROUGH 9) PASSED SUCCESSFULLY in {time.perf_counter() - t_start:.2f}s!")


if __name__ == "__main__":
    main()
