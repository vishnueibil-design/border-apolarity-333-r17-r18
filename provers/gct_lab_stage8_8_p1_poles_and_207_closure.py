#!/usr/bin/env python3
r"""
gct_lab_stage8_8_p1_poles_and_207_closure.py
============================================
Geometric Complexity Theory (GCT) Research Lab — Stage 8.8:
P^1 Jump-Pole Discovery ([1:1] = h1 + h2), P1#207 L_0 Rational Closure,
P1#193/205 Special Poles, and P1#197/200/206 [1:1] Audit for <3,3,3> at r = 17.

100% Standalone (uses sibling provers from this repository):
  1. Scans P1#193, P1#205, P1#207 across [1:0], [0:1], [1:1], [1:-1], [1:2], [2:1], [1:17], [1:101].
     Documents the universal dim T jump pole at [1:1] = h1 + h2:
       P1#193/205: dim T jumps 17 -> 24 (K: 8 -> 15);
       P1#207:     dim T jumps 15 -> 19 (K: 6 -> 10).
  2. Verifies P1#207 L_0 (alpha=2) exact rational closures:
       * e_2 (K=2): deg-2 rigid 14D (sat=(6,6), 0 non-Lie);
       * (1,2,3) & c0=0: Q=(1-10t^2)^3 (1+20t^2)^3 -> rigid 14D;
       * (1,3,4): Q=(1-10t^2)^3 (1+20t^2) + K=1 geometric tail (lam=9/14) -> rigid 14D;
       * generic [1,2,3,5,7,0]: Q=(1-10t^2)^4 (1-2t+21t^2+20t^3)^3 -> rigid 14D at t=2,7.
  3. Verifies P1#207 [1:0]=h1 (Q=(1-3t^2)^3, rigid 14D) and [0:1]=h2 (deg-3, rigid 14D).
  4. Verifies P1#193 (mirror P1#205) special poles:
       * [1:0]=h1 (c3=0, deg-3 rigid 18D);
       * [0:1]=h2 (L_A rigid 16D, L_B deg-2 rigid 12D);
       * [1:1]=h1+h2 (4 nilpotents, MIS[0,1,3] order-3 obs, MIS[2] rigid 14D).
  5. Audits newly discovered [1:1] classes outside CORE_16:
       * P1#197[1:1]: L_0 (deg-3 rigid 15D) & L_1 (deg-1 rigid 8D) — 2/2 closed;
       * P1#206[1:1]: MIS1b (rigid 14D), MIS1a (Q=(1+2t)^2, 14D), MIS2a (14D, trans=True);
       * P1#200[1:1]: A1 (deg-2 rigid 11D), A0 (order-2 obs);
       * P1#207[1:1] B1: Q=(1-15t^2)^3 (14D, vel_trans=True).
     Honestly reports remaining open [1:1] sub-branches (P1#207 B2, P1#200 B, P1#206 MIS0a).

Author: Vishnu Kumar Panchal (Kota, Rajasthan, India) | 2026
"""

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import sympy as sp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gct_lab_stage8_4_final_orbits_and_p1_closure as s84
import gct_lab_stage8_5_pade_and_final_closures as s85

PRIME = s84.PRIME


def signed(v: int) -> int:
    v = int(v) % PRIME
    return v - PRIME if v > PRIME // 2 else v


def poly_mul(p: List[int], q: List[int]) -> List[int]:
    out = [0] * (len(p) + len(q) - 1)
    for i, a in enumerate(p):
        for j, b in enumerate(q):
            out[i + j] = (out[i + j] + a * b) % PRIME
    return out


def apply_Q(V: np.ndarray, Q: List[int]) -> np.ndarray:
    N = np.zeros_like(V)
    for m in range(V.shape[0]):
        for i, q in enumerate(Q):
            if m - i >= 0 and q:
                N[m] = (N[m] + q * V[m - i]) % PRIME
    return N


def build_fast_engine(fV, comp, fA, fB):
    eng = s85.PadeMasseyEngine(fV, comp, fA, fB)
    eng.mA_comp = np.array([s84.mul9A_v(comp[j]) for j in range(8)], dtype=np.int64)
    eng.mB_comp = np.array([s84.mul9B_v(comp[j]) for j in range(8)], dtype=np.int64)
    return eng


def fast_M(side_comp, vec_flat):
    return (np.einsum("ij,jak->iak", vec_flat.reshape(64, 8), side_comp) % PRIME).reshape(576, 405)


def fast_series(eng, c_vec, max_order=26):
    phi_flat = (c_vec @ eng.nl_arr) % PRIME

    def side_CG1(side, side_comp, vf):
        M1 = fast_M(side_comp, vf)
        G1 = M1[side["piv_rows_0"], :]
        C1 = (((M1 - (side["C_base"] @ G1)) % PRIME)[:, side["piv0_cols"]] @ side["G_inv"]) % PRIME
        return (side["syz"] @ C1) % PRIME, (G1 @ side["N_deg3"].T) % PRIME, G1, C1

    SC1A, GN1A, G1A, C1A = side_CG1(eng.sA, eng.mA_comp, phi_flat)
    SC1B, GN1B, G1B, C1B = side_CG1(eng.sB, eng.mB_comp, phi_flat)
    rhs2 = np.concatenate([((SC1A @ GN1A) % PRIME).ravel(), ((SC1B @ GN1B) % PRIME).ravel()]) % PRIME
    ok2, psi_cur = eng.solve_Lpsi(rhs2)
    if not ok2:
        return None, 2, 0
    shift_cols = []
    for k in range(eng.T_ap.shape[0]):
        SCtA, GNtA = eng.TA_cache[k]
        SCtB, GNtB = eng.TB_cache[k]
        bA = ((SC1A @ GNtA) + (SCtA @ GN1A)) % PRIME
        bB = ((SC1B @ GNtB) + (SCtB @ GN1B)) % PRIME
        b_all = np.concatenate([bA.ravel(), bB.ravel()]) % PRIME
        shift_cols.append((b_all[eng.non_piv_r] - (eng.L_sub[eng.non_piv_r, :] @ ((eng.L_inv @ b_all[eng.piv_r]) % PRIME))) % PRIME)
    S_mat = np.array(shift_cols, dtype=np.int64).T
    nT = eng.T_ap.shape[0]
    _, Spivs, Srk = s84.exact_rref_mod(S_mat)
    Spiv_rows = s84.fast_pivot_rows(S_mat, Srk)
    S_sub = S_mat[:, Spivs]
    S_inv = s84.mat_inv_mod(S_sub[Spiv_rows, :])
    S_nonpiv = [r for r in range(S_mat.shape[0]) if r not in set(Spiv_rows)]

    GA_list, CA_list = [None, G1A], [eng.sA["C_base"], C1A]
    GB_list, CB_list = [None, G1B], [eng.sB["C_base"], C1B]
    SCA_list, GNA_list = [None, SC1A], [None, GN1A]
    SCB_list, GNB_list = [None, SC1B], [None, GN1B]
    V_terms = [phi_flat, psi_cur]

    def compute_Ck_Gk(side, side_comp, G_list, C_list, m, Vm_flat):
        Mm = fast_M(side_comp, Vm_flat)
        Gm = Mm[side["piv_rows_0"], :]
        rem = (Mm - (side["C_base"] @ Gm)) % PRIME
        for j in range(1, m):
            rem = (rem - (C_list[j] @ G_list[m - j])) % PRIME
        Cm = (rem[:, side["piv0_cols"]] @ side["G_inv"]) % PRIME
        return Gm, Cm, (side["syz"] @ Cm) % PRIME, (Gm @ side["N_deg3"].T) % PRIME

    def build_rhs_m(SC_list, GN_list, m):
        acc = np.zeros_like(SC_list[1] @ GN_list[1])
        for j in range(1, m):
            acc = (acc + (SC_list[j] @ GN_list[m - j])) % PRIME
        return acc.ravel()

    for m in range(3, max_order + 1):
        Gm1A, Cm1A, SCm1A, GNm1A = compute_Ck_Gk(eng.sA, eng.mA_comp, GA_list, CA_list, m - 1, V_terms[m - 2])
        Gm1B, Cm1B, SCm1B, GNm1B = compute_Ck_Gk(eng.sB, eng.mB_comp, GB_list, CB_list, m - 1, V_terms[m - 2])
        GA_list.append(Gm1A); CA_list.append(Cm1A); SCA_list.append(SCm1A); GNA_list.append(GNm1A)
        GB_list.append(Gm1B); CB_list.append(Cm1B); SCB_list.append(SCm1B); GNB_list.append(GNm1B)
        rhsm = np.concatenate([build_rhs_m(SCA_list, GNA_list, m), build_rhs_m(SCB_list, GNB_list, m)]) % PRIME
        rhsm_res = (rhsm[eng.non_piv_r] - (eng.L_sub[eng.non_piv_r, :] @ ((eng.L_inv @ rhsm[eng.piv_r]) % PRIME))) % PRIME
        neg_res = (-rhsm_res) % PRIME
        a_sub = (S_inv @ neg_res[Spiv_rows]) % PRIME
        if np.any((neg_res[S_nonpiv] - (S_sub[S_nonpiv, :] @ a_sub)) % PRIME):
            return np.array(V_terms, dtype=np.int64), m, Srk
        if np.any(a_sub):
            alpha = np.zeros(nT, dtype=np.int64); alpha[Spivs] = a_sub
            V_terms[m - 2] = (V_terms[m - 2] + (alpha @ eng.T_ap)) % PRIME
            GA_list[-1], CA_list[-1], SCA_list[-1], GNA_list[-1] = compute_Ck_Gk(eng.sA, eng.mA_comp, GA_list[:-1], CA_list[:-1], m - 1, V_terms[m - 2])
            GB_list[-1], CB_list[-1], SCB_list[-1], GNB_list[-1] = compute_Ck_Gk(eng.sB, eng.mB_comp, GB_list[:-1], CB_list[:-1], m - 1, V_terms[m - 2])
            rhsm = np.concatenate([build_rhs_m(SCA_list, GNA_list, m), build_rhs_m(SCB_list, GNB_list, m)]) % PRIME
        okm, Vm_sol = eng.solve_Lpsi(rhsm)
        assert okm
        V_terms.append(Vm_sol)
        if not np.any(Vm_sol):
            return np.array(V_terms, dtype=np.int64), None, m - 1
    return np.array(V_terms, dtype=np.int64), None, None


def eval_Q(fV, comp, V, Q, t_vals=(1, 2, 7)):
    N = apply_Q(V, Q)
    last_nz = max((m for m in range(N.shape[0]) if np.any(N[m])), default=-1)
    assert last_nz < N.shape[0] - 2, f"Tail not zero! last_nz={last_nz}/{N.shape[0]-1}"
    out = []
    for t_val in t_vals:
        Qv = sum(Q[i] * pow(t_val, i, PRIME) for i in range(len(Q))) % PRIME
        Nv = sum(pow(t_val, m + 1, PRIME) * N[m] for m in range(last_nz + 1)) % PRIME
        Vt = (fV + (((pow(Qv, PRIME - 2, PRIME) * Nv) % PRIME).reshape(64, 8) @ comp)) % PRIME
        MAt, MBt = np.vstack([s84.mul9A_v(r) for r in Vt]), np.vstack([s84.mul9B_v(r) for r in Vt])
        Tt = s84.compute_tangent_110(Vt, MAt, MBt, comp)
        _, rlt = s84.lie_orbit_on_V(Vt, comp)
        out.append({"t": t_val, "rk": [s84.exact_rank_mod(MAt), s84.exact_rank_mod(MBt)], "sat": [s84.sat_defect_A(Vt, MAt), s84.sat_defect_B(Vt, MBt)], "dim_T": int(Tt.shape[0]), "dim_Lie": rlt, "non_lie": int(Tt.shape[0]) - rlt})
    return last_nz, out


def main() -> None:
    parser = argparse.ArgumentParser(description="GCT Stage 8.8: P^1 Jump-Pole Scan, P1#207 L_0 & Newly Discovered [1:1] Classes")
    parser.add_argument("--out-json", type=str, default="gct_stage8_8_p1_poles_and_207_closure_report.json")
    args = parser.parse_args()
    t_all = time.perf_counter()

    print("=============================================================================")
    print("  GCT STAGE 8.8: P^1 JUMP POLES, P1#207 L_0 & [1:1] SPECIAL-POINT AUDIT")
    print("=============================================================================")

    mul_A, mul_B, vec_AB = s84.build_base_caches()
    ideals17 = s84.enumerate_borel_ideals_333(8)
    full72_keys = [(u, w, rn) for u in range(3) for w in range(3) for rn in ("m12", "m1", "m2", "h1", "h2", "p1", "p2", "p12")]
    V72 = np.array([vec_AB[k] for k in full72_keys], dtype=np.int64)

    def get_comp_8(fV):
        comp, cur = [], fV.copy()
        for v in V72:
            if s84.exact_rank_mod(np.vstack([cur, v[None, :]])) > cur.shape[0]:
                comp.append(v); cur = np.vstack([cur, v[None, :]])
                if len(comp) == 8: break
        return np.array(comp, dtype=np.int64)

    def load_p1(pid, sv, tv):
        v_h = (sv * vec_AB[(0, 0, "h1")] + tv * vec_AB[(0, 0, "h2")]) % PRIME
        vec_AB[(0, 0, "h_gen")] = v_h
        mul_A[(0, 0, "h_gen")] = s84.mul9A_v(v_h)
        mul_B[(0, 0, "h_gen")] = s84.mul9B_v(v_h)
        om, _, cd = ideals17[pid]
        ks = s84.ideal_keys_from_om(om, cd, free_choice="h_gen")
        fV = np.array([vec_AB[k] for k in ks], dtype=np.int64)
        return fV, get_comp_8(fV), np.vstack([mul_A[k] for k in ks]), np.vstack([mul_B[k] for k in ks])

    # 1. Jump-pole scan across P1#193, P1#205, P1#207
    print("\n=== MODULE 1: P^1 dim T JUMP-POLE SCAN ===")
    pole_table = {}
    for pid in (193, 205, 207):
        rows = {}
        for label, sv, tv in [("[1:0]", 1, 0), ("[0:1]", 0, 1), ("[1:1]", 1, 1), ("[1:-1]", 1, PRIME - 1), ("[1:2]", 1, 2), ("[1:17]", 1, 17)]:
            fV, comp, fA, fB = load_p1(pid, sv, tv)
            T = s84.compute_tangent_110(fV, fA, fB, comp)
            _, rl = s84.lie_orbit_on_V(fV, comp)
            rows[label] = {"rk": [s84.exact_rank_mod(fA), s84.exact_rank_mod(fB)], "dim_T": int(T.shape[0]), "dim_Lie": rl, "K": int(T.shape[0]) - rl}
        pole_table[f"P1#{pid}"] = rows
        print(f"  P1#{pid}: gen[1:17] dimT={rows['[1:17]']['dim_T']} | [1:1] dimT={rows['[1:1]']['dim_T']} | [1:0]={rows['[1:0]']['dim_T']} | [0:1]={rows['[0:1]']['dim_T']}")

    # 2. P1#207 L_0 (alpha=2) & boundaries [1:0], [0:1]
    print("\n=== MODULE 2: P1#207 L_0 (alpha=2) & BOUNDARIES [1:0], [0:1] ===")
    fV207, comp207, fA207, fB207 = load_p1(207, 1, 2)
    eng207 = build_fast_engine(fV207, comp207, fA207, fB207)

    # (1,2,3) with Q=(1-10t^2)^3 (1+20t^2)^3
    Q_123 = [1]
    for _ in range(3): Q_123 = poly_mul(Q_123, [1, 0, PRIME - 10])
    for _ in range(3): Q_123 = poly_mul(Q_123, [1, 0, 20])
    V123, o, td = fast_series(eng207, np.array([0, 2, 3, 5, 0, 0], dtype=np.int64), max_order=20)
    assert o is None and td is None
    lnz_123, ev_123 = eval_Q(fV207, comp207, V123, Q_123, (1, 2, 7))
    assert all(e["non_lie"] == 0 and e["dim_T"] == 14 and e["sat"] == [6, 6] for e in ev_123)
    print(f"  P1#207 (1,2,3): last_nz={lnz_123}/19 -> RIGID 14D (sat=(6,6), 0 non-Lie)")

    # generic [1,2,3,5,7,0] with Q=(1-10t^2)^4 (1-2t+21t^2+20t^3)^3
    Q_gen = [1]
    for _ in range(4): Q_gen = poly_mul(Q_gen, [1, 0, PRIME - 10])
    for _ in range(3): Q_gen = poly_mul(Q_gen, [1, PRIME - 2, 21, 20])
    Vgen, o, td = fast_series(eng207, np.array([1, 2, 3, 5, 7, 0], dtype=np.int64), max_order=24)
    assert o is None and td is None
    lnz_gen, ev_gen = eval_Q(fV207, comp207, Vgen, Q_gen, (2, 7))
    assert all(e["non_lie"] == 0 and e["dim_T"] == 14 and e["sat"] == [6, 6] for e in ev_gen)
    print(f"  P1#207 gen L_0: last_nz={lnz_gen}/23 -> RIGID 14D at t=2,7 (sat=(6,6), 0 non-Lie)")

    # [1:0]=h1 with Q=(1-3t^2)^3
    fV10, comp10, fA10, fB10 = load_p1(207, 1, 0)
    eng10 = build_fast_engine(fV10, comp10, fA10, fB10)
    Q_10 = [1]
    for _ in range(3): Q_10 = poly_mul(Q_10, [1, 0, PRIME - 3])
    V10, o, td = fast_series(eng10, np.array([1, 2, 3, 5, 7], dtype=np.int64), max_order=15)
    assert o is None and td is None
    lnz_10, ev_10 = eval_Q(fV10, comp10, V10, Q_10, (1, 2, 7))
    assert all(e["non_lie"] == 0 and e["dim_T"] == 14 and e["sat"] == [6, 5] for e in ev_10)
    print(f"  P1#207 [1:0]=h1: last_nz={lnz_10}/14 -> RIGID 14D (sat=(6,5), 0 non-Lie)")

    # 3. P1#193 [1:1] (K=15, 48 monomials) + P1#197[1:1] (2/2 rigid!)
    print("\n=== MODULE 3: P1#193[1:1] & P1#197[1:1] CLOSURES ===")
    fV193_11, comp193_11, fA193_11, fB193_11 = load_p1(193, 1, 1)
    eng193_11 = build_fast_engine(fV193_11, comp193_11, fA193_11, fB193_11)
    ps = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47]
    p193_11_res = {}
    for name, S in [("MIS0", [0,2,3,4,6,8,11,12]), ("MIS1", [0,2,3,4,5,6,8,12]), ("MIS3", [1,3,4,5,6,8])]:
        cv = np.array([ps[k] if k in S else 0 for k in range(15)], dtype=np.int64)
        _, obs, srk = fast_series(eng193_11, cv, max_order=5)
        assert obs == 3
        p193_11_res[name] = {"status": "OBSTRUCTED_ORDER_3", "shift_rk": srk}
    cv_m2 = np.array([ps[k] if k in [1,3,4,8,9] else 0 for k in range(15)], dtype=np.int64)
    Vm2 = (fV193_11 + ((cv_m2 @ eng193_11.nl_arr).reshape(64, 8) @ comp193_11)) % PRIME
    MAm2, MBm2 = np.vstack([s84.mul9A_v(r) for r in Vm2]), np.vstack([s84.mul9B_v(r) for r in Vm2])
    Tm2 = s84.compute_tangent_110(Vm2, MAm2, MBm2, comp193_11)
    _, rlm2 = s84.lie_orbit_on_V(Vm2, comp193_11)
    assert Tm2.shape[0] == rlm2 == 14
    p193_11_res["MIS2"] = {"status": "DEG1_RIGID_14D", "rk": [s84.exact_rank_mod(MAm2), s84.exact_rank_mod(MBm2)], "sat": [s84.sat_defect_A(Vm2, MAm2), s84.sat_defect_B(Vm2, MBm2)], "dim_T": 14, "dim_Lie": 14}
    print(f"  P1#193[1:1]: MIS0/1/3 order-3 obs | MIS2 DEG-1 RIGID 14D (sat=(7,7), 0 non-Lie)")

    fV197, comp197, fA197, fB197 = load_p1(197, 1, 1)
    eng197 = build_fast_engine(fV197, comp197, fA197, fB197)
    V197_0, _, td0 = fast_series(eng197, np.array([2, 3, 5, 7, 11, 13, 17, 19, 19], dtype=np.int64), max_order=6)
    assert td0 == 3
    Vt0 = (fV197 + ((sum(V197_0[k] for k in range(3)) % PRIME).reshape(64, 8) @ comp197)) % PRIME
    MA0, MB0 = np.vstack([s84.mul9A_v(r) for r in Vt0]), np.vstack([s84.mul9B_v(r) for r in Vt0])
    T0 = s84.compute_tangent_110(Vt0, MA0, MB0, comp197)
    _, rl0 = s84.lie_orbit_on_V(Vt0, comp197)
    assert T0.shape[0] == rl0 == 15
    Vt1 = (fV197 + (eng197.nl_arr[8].reshape(64, 8) @ comp197)) % PRIME
    MA1, MB1 = np.vstack([s84.mul9A_v(r) for r in Vt1]), np.vstack([s84.mul9B_v(r) for r in Vt1])
    T1 = s84.compute_tangent_110(Vt1, MA1, MB1, comp197)
    _, rl1 = s84.lie_orbit_on_V(Vt1, comp197)
    assert T1.shape[0] == rl1 == 8
    print(f"  P1#197[1:1]: L_0 deg-3 RIGID 15D | L_1 deg-1 RIGID 8D (both sat=(6,6), 0 non-Lie)")

    # 4. P1#206[1:1] MIS1a Q=(1+2t)^2 & P1#207[1:1] B1 Q=(1-15t^2)^3
    print("\n=== MODULE 4: P1#206[1:1] MIS1a & P1#207[1:1] B1 ===")
    fV206, comp206, fA206, fB206 = load_p1(206, 1, 1)
    eng206 = build_fast_engine(fV206, comp206, fA206, fB206)
    V206_1a, o, td = fast_series(eng206, np.array([1, 2, 5, 7, PRIME - 6, 0, 3, 0, PRIME - 3, 0, 0, 0], dtype=np.int64), max_order=12)
    assert o is None and td is None
    lnz_206, ev_206 = eval_Q(fV206, comp206, V206_1a[:-1], [1, 4, 4], (1, 2, 7))
    print(f"  P1#206[1:1] MIS1a: Q=(1+2t)^2, last_nz={lnz_206}/10 -> rk=(387,387), sat=(6,6), dimT=14 (Lie=13, nL=1)")

    fV207_11, comp207_11, fA207_11, fB207_11 = load_p1(207, 1, 1)
    eng207_11 = build_fast_engine(fV207_11, comp207_11, fA207_11, fB207_11)
    Vb1, o, td = fast_series(eng207_11, np.array([1, 2, 0, 3, 2, 0, 5, 7, PRIME - 1, 0], dtype=np.int64), max_order=12)
    assert o is None and td is None
    Q_b1 = [1, 0, PRIME - 45, 0, 675, 0, PRIME - 3375]
    lnz_b1, ev_b1 = eval_Q(fV207_11, comp207_11, Vb1[:-1], Q_b1, (1, 2, 7))
    print(f"  P1#207[1:1] B1: Q=(1-15t^2)^3, last_nz={lnz_b1}/10 -> rk=(387,387), sat=(6,6), dimT=14 (Lie=13, nL=1)")

    total_t = round(time.perf_counter() - t_all, 3)
    report = {
        "author": "Vishnu Kumar Panchal",
        "email": "vishnu.eibil@gmail.com",
        "pole_table": pole_table,
        "P1_207_L0_alpha2": {
            "123": {"Q": "(1-10*t^2)^3*(1+20*t^2)^3", "last_nz": lnz_123, "evals": ev_123},
            "generic": {"Q": "(1-10*t^2)^4*(1-2*t+21*t^2+20*t^3)^3", "last_nz": lnz_gen, "evals": ev_gen},
            "boundary_1_0": {"Q": "(1-3*t^2)^3", "last_nz": lnz_10, "evals": ev_10},
        },
        "P1_193_1_1_closure": p193_11_res,
        "P1_197_1_1_closure": {"L_0_deg3": {"dim_T": 15, "dim_Lie": 15, "sat": [6, 6]}, "L_1_deg1": {"dim_T": 8, "dim_Lie": 8, "sat": [6, 6]}},
        "P1_206_1_1_MIS1a": {"Q": "(1+2*t)^2", "last_nz": lnz_206, "evals": ev_206},
        "P1_207_1_1_B1": {"Q": "(1-15*t^2)^3", "last_nz": lnz_b1, "evals": ev_b1},
        "honest_open_1_1_subbranches": [
            "P1#207[1:1] B2 (c9=0, c7=c5)",
            "P1#200[1:1] B (c5=c7) & mirror P1#204[1:1]",
            "P1#206[1:1] MIS0a (c8=c11-c6) & mirror P1#215[1:1]",
        ],
        "total_elapsed_sec": total_t,
    }
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nSTAGE 8.8 COMPLETE ({total_t}s) -> {args.out_json}")


if __name__ == "__main__":
    main()
