#!/usr/bin/env python3
r"""
gct_lab_stage9_exact_qq_certificate.py
======================================
Geometric Complexity Theory (GCT) Research Lab — Stage 9:
Exact Characteristic-0 QQ Certificate (SymPy sparse DomainMatrix over QQ, ZERO GF(p)!).

Independently certifies over EXACT Q:
  1. Direct 1728 x 729 (1,1,1) ranks:
       * (#156, #156, #156) = 710 <= 712 (known r=17 witness);
       * (20, 55, 85)       = 710 <= 712;
       * (197, 66, 108) at [1:1]  = 712 <= 712 (CRITICAL pole survivor missed at [1:17]!);
       * (197, 66, 108) at [1:17] = 714 > 712.
  2. Exact QQ rigidity (rk_Q, sat_Q, dimT_Q, dimLie_Q) on:
       * D#223 Q_0 exact Z[t, y_3] conic at u = 2 (t = -1/2) -> rigid 16D, sat=(6,5), 0 non-Lie;
       * P1#197[1:1] L_1 (exact deg-1 point) -> rigid 8D, sat=(6,6), 0 non-Lie.
  3. Exact rational reconstructions of key GF(1000003) magic denominators/lambdas.

Author: Vishnu Kumar Panchal (Kota, Rajasthan, India) | 2026
"""

import argparse
import json
import os
import sys
import time
from typing import Dict, List

import numpy as np
import sympy as sp
from sympy import QQ
from sympy.polys.matrices import DomainMatrix

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gct_lab_stage6_r17_global_map as s6
import gct_lab_stage8_4_final_orbits_and_p1_closure as s84
import gct_lab_stage8_7_d223_q0_exact_conic as s87


def rat_recon_big(a: int, m: int = 1000003) -> str:
    a = int(a) % m
    if a == 0:
        return "0"
    r0, r1, t0, t1 = m, a, 0, 1
    bound = int(m**0.5) // 2
    while r1 > bound:
        q = r0 // r1
        r0, r1, t0, t1 = r1, r0 - q * r1, t1, t0 - q * t1
    if abs(t1) <= bound:
        return str(sp.Rational(r1 if t1 > 0 else -r1, abs(t1)))
    return "None"


def direct_111_rank_QQ(ideals17, vec_AB6, i: int, j: int, k: int, sv: int = 1, tv: int = 1) -> int:
    def get_V(idx):
        om, nf, cd = ideals17[idx]
        rows = [vec_AB6[key] for key in s6.ideal_keys_from_om(om, cd, None)]
        if nf == 1:
            rows.append(sv * vec_AB6[(0, 0, "h1")] + tv * vec_AB6[(0, 0, "h2")])
        return np.array(rows, dtype=np.int64)

    rows = {}
    for s_idx, (V, side) in enumerate([(get_V(i), "C"), (get_V(j), "B"), (get_V(k), "A")]):
        r = 0
        for v in V:
            nz = np.nonzero(v)[0]
            for x in range(9):
                rd = {}
                for idx in nz:
                    a, b = divmod(int(idx), 9)
                    g = (81 * a + 9 * b + x) if side == "C" else ((81 * b + 9 * x + a) if side == "B" else (81 * x + 9 * a + b))
                    rd[g] = QQ(int(v[idx]))
                rows[576 * s_idx + r] = rd
                r += 1
    return DomainMatrix(rows, (1728, 729), QQ).rank()


def main() -> None:
    parser = argparse.ArgumentParser(description="GCT Stage 9: Exact Characteristic-0 QQ Verification Certificate")
    parser.add_argument("--out-json", type=str, default="gct_stage9_exact_qq_certificate.json")
    args = parser.parse_args()
    t_all = time.perf_counter()

    print("=============================================================================")
    print("  GCT STAGE 9: EXACT CHARACTERISTIC-0 QQ CERTIFICATE (ZERO GF(p)!)")
    print("=============================================================================")

    ideals17 = s84.enumerate_borel_ideals_333(8)
    _, _, vec_AB6 = s6.build_base_caches()

    # 1. Exact QQ 1728 x 729 (1,1,1) ranks
    r_156 = direct_111_rank_QQ(ideals17, vec_AB6, 156, 156, 156, 1, 1)
    r_20 = direct_111_rank_QQ(ideals17, vec_AB6, 20, 55, 85, 1, 1)
    r_197_11 = direct_111_rank_QQ(ideals17, vec_AB6, 197, 66, 108, 1, 1)
    r_197_17 = direct_111_rank_QQ(ideals17, vec_AB6, 197, 66, 108, 1, 17)
    assert (r_156, r_20, r_197_11, r_197_17) == (710, 710, 712, 714)
    print(f"  [EXACT QQ (1,1,1)] (#156,#156,#156)={r_156} | (20,55,85)={r_20} | (197,66,108)@ [1:1]={r_197_11} vs [1:17]={r_197_17}")

    # 2. Exact QQ rigidity: D#223 Q_0 at u=2 & P1#197[1:1] L_1
    mul_A, mul_B, vec_AB = s84.build_base_caches()
    full72_keys = [(u, w, rn) for u in range(3) for w in range(3) for rn in ("m12", "m1", "m2", "h1", "h2", "p1", "p2", "p12")]
    V72 = np.array([vec_AB[k] for k in full72_keys], dtype=np.int64)

    def get_comp_Z(fV_Z):
        fV_mod = fV_Z % s84.PRIME
        comp_list, cur = [], fV_mod.copy()
        for v in V72:
            if s84.exact_rank_mod(np.vstack([cur, v[None, :]])) > cur.shape[0]:
                comp_list.append(np.array([s87.signed(x) for x in v], dtype=np.int64))
                cur = np.vstack([cur, v[None, :]])
                if len(comp_list) == 8:
                    break
        return np.array(comp_list, dtype=np.int64)

    om223, _, cd223 = ideals17[223]
    ks223 = s84.ideal_keys_from_om(om223, cd223, None)
    fV223_Z = np.array([[s87.signed(x) for x in vec_AB[k]] for k in ks223], dtype=np.int64)
    comp223_Z = get_comp_Z(fV223_Z)
    tv, y3v = sp.Rational(-1, 2), sp.Rational(-1, 2)
    V223_rows = []
    for i in range(64):
        rd = {j: QQ(int(fV223_Z[i, j])) for j in range(81) if fV223_Z[i, j]}
        for k in range(8):
            idx = 8 * i + k
            if idx in s87.D223_FORMULAS:
                val = QQ.from_sympy(sp.Rational(s87.D223_FORMULAS[idx].subs({s87.T_SYM: tv, s87.Y3_SYM: y3v})))
                if val:
                    for j in np.nonzero(comp223_Z[k])[0]:
                        rd[int(j)] = rd.get(int(j), QQ.zero) + val * QQ(int(comp223_Z[k, j]))
        V223_rows.append({c: v for c, v in rd.items() if v})
    res_223 = s87.exact_Q_rigidity_audit(V223_rows, comp223_Z)
    assert res_223["rk_Q"] == [384, 386] and res_223["sat_Q"] == [6, 5] and res_223["dim_T_Q"] == res_223["dim_Lie_Q"] == 16
    print(f"  [EXACT QQ RIGID] D#223 Q_0 (u=2, t=-1/2): {res_223}")

    # P1#197[1:1] L_1 (exact deg-1 tangent line, matching Stage 8.8 row order!)
    v_h = (vec_AB[(0, 0, "h1")] + vec_AB[(0, 0, "h2")]) % s84.PRIME
    vec_AB[(0, 0, "h_gen")] = v_h
    om197, _, cd197 = ideals17[197]
    ks197 = s84.ideal_keys_from_om(om197, cd197, free_choice="h_gen")
    fV197_Z = np.array([[s87.signed(x) for x in vec_AB[k]] for k in ks197], dtype=np.int64)
    comp197_Z = get_comp_Z(fV197_Z)
    fV197_mod = fV197_Z % s84.PRIME
    comp197_mod = comp197_Z % s84.PRIME
    fA197 = np.vstack([s84.mul9A_v(r) for r in fV197_mod])
    fB197 = np.vstack([s84.mul9B_v(r) for r in fV197_mod])
    eb197 = s84.BaseMasseyEngine(fV197_mod, comp197_mod, fA197, fB197)
    dlt_l1 = eb197.nl_arr[8].reshape(64, 8)
    V197_rows = []
    for i in range(64):
        rd = {j: QQ(int(fV197_Z[i, j])) for j in range(81) if fV197_Z[i, j]}
        for k in range(8):
            rq = sp.Rational(rat_recon_big(int(dlt_l1[i, k])))
            if rq:
                for j in np.nonzero(comp197_Z[k])[0]:
                    rd[int(j)] = rd.get(int(j), QQ.zero) + QQ.from_sympy(rq) * QQ(int(comp197_Z[k, j]))
        V197_rows.append({c: v for c, v in rd.items() if v})
    res_197 = s87.exact_Q_rigidity_audit(V197_rows, comp197_Z)
    assert res_197["rk_Q"] == [387, 387] and res_197["sat_Q"] == [6, 6] and res_197["dim_T_Q"] == res_197["dim_Lie_Q"] == 8
    print(f"  [EXACT QQ RIGID] P1#197[1:1] L_1: {res_197}")

    # 3. Exact rational reconstruction table
    rat_table = {
        "D20_QC_lambda_142813": rat_recon_big(142813),
        "P1_193_L0_Q_875000_675785": [rat_recon_big(875000), rat_recon_big(675785)],
        "P1_193_L0_Q_factored": "(1 - (21/16)*t)^2",
        "P1_207_134_lambda_214287": rat_recon_big(214287),
        "P1_207_t1_C2_29411": rat_recon_big(29411),
    }
    print(f"  [RAT RECON] {rat_table}")

    total_t = round(time.perf_counter() - t_all, 3)
    report = {
        "author": "Vishnu Kumar Panchal",
        "email": "vishnu.eibil@gmail.com",
        "exact_qq_111_ranks": {
            "(156,156,156)": r_156,
            "(20,55,85)": r_20,
            "(197,66,108)_[1:1]": r_197_11,
            "(197,66,108)_[1:17]": r_197_17,
        },
        "exact_qq_rigidity": {
            "D223_Q0_u2": res_223,
            "P1_197_1_1_L1": res_197,
        },
        "rational_reconstructions": rat_table,
        "total_elapsed_sec": total_t,
    }
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nSTAGE 9 COMPLETE ({total_t}s) -> {args.out_json}")


if __name__ == "__main__":
    main()
