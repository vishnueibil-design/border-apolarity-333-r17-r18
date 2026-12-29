# Exact GCT & Border Apolarity Atlas for 3x3 Matrix Multiplication (`<3,3,3>` at `r = 17`, v1.4.0)

**Author:** Vishnu Kumar Panchal (`vishnu.eibil@gmail.com`)  
**Location:** Kota, Rajasthan, India  
**Version:** `v1.4.0` (Stages 1 – 9 Audit & Exact-$\mathbb{Q}$ Upgrade)  
**Year:** 2026  
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25755040.svg)](https://doi.org/10.5281/zenodo.25755040)
> **A 22-Stage Standalone Computational Proof & Audit Suite for Geometric Complexity Theory (GCT), `<3,3,3>` Border Rank, Border Apolarity, Higher-Order Massey Cones, Vector Padé Rational Curves, Genus-0 Algebraic Conics, `P^1` Jump-Pole Audits, and Exact Characteristic-0 `QQ` Verification.**

---

## Strict Status Summary (Honest Audit — Zero Overclaiming)

| Claim / Component | Verification Level | Exact Status |
|---|---|---|
| **`border_rank(<2,2,2>) = rank(<2,2,2>) = 7`** | Exact $\mathbb{Z}$ / `GF(p)` | **PROVEN** (Stage 3) |
| **`border_rank(<3,3,3>) >= 17` over $\mathbb{C}$** | Exact `GF(1000003)` + projective `P^1` minor-GCD | **PROVEN (independently reproduces Conner–Harper–Landsberg 2019, arXiv:1911.07981)** (Stage 4, live-verified) |
| **`r = 17` global atlas (`424/424` generic orbits)** | Exact `GF(1000003)` at generic `[1:17]` | **VERIFIED for pure discrete (`361/361`) + generic `P^1[1:17]` (`63/63`)** (Stage 6) |
| **Core ideal base closures (`#156`, `D#20/55`, `D#41/67`, `D#12/54`, `D#157/177`, `P1#193/205`)** | `GF(p)` (3-prime on Stage 7 subset) + sampled points | **11/16 closed at generic base level** (Stages 5.3–8.5) |
| **`D#223 / D#225 Q_0`** | **Exact $\mathbb{Z}[t, y_3]$ conic + Exact `QQ` (`DomainMatrix`, zero `GF(p)`) at `u=1,2`** | **CLOSED at sampled point + corners `c1=c5=0`, `c1=-c7&c5=0` & vertex** (Stage 8.7 & 9) |
| **`P1#207 L_0` (`alpha=2`) & `[1:0]=h1`, `[0:1]=h2`** | Exact rational `Q(t)` over `GF(1000003)` | **CLOSED at `alpha=2`, `[1:0]`, `[0:1]`** (Stage 8.8) |
| **`P1#193 / P1#205` special poles (`[1:0], [0:1], [1:1]`)** | Exact `GF(1000003)` + Bron–Kerbosch | **CLOSED at base level** (Stage 8.8) |
| **`[1:1] = h1 + h2` pole discovery (`38` triples outside `CORE_16`)** | **Exact `QQ` (`1728 x 729`) verified** | **CRITICAL AUDIT FINDING:** `rk_111(197,66,108) = 712 <= 712` at `[1:1]` (vs `714` at `[1:17]`). `P1#197[1:1]` **2/2 rigid** (`L_1` exact `QQ` `8D`!) (Stages 8.8 & 9) |
| **`border_rank(<3,3,3>) >= 18` over $\mathbb{C}$** | — | **OPEN** (see Honest Open Boundaries below) |

---

## Key Additions in `v1.4.0`

1. **`provers/gct_lab_stage8_7_d223_q0_exact_conic.py`:**
   - Proves `D#223 Q_0` lifts on all `32/32` coordinates to exact polynomials in $\mathbb{Z}[t, y_3]$ modulo the genus-0 conic $y_3^2 + (t + 2t^2) y_3 - 2t^2 + 4t^4 = 0$.
   - Verifies **over exact $\mathbb{Q}$ (SymPy sparse `DomainMatrix(QQ)`, zero `GF(p)`)** at `u = 2 (t = -1/2)` and `u = 1 (t = -2/13)` that `rk_Q = (384,386)`, `sat_Q = (6,5)`, `dim T_Q = 16 == dim Lie_Q = 16` (`0` non-Lie).
   - Audits degenerate corners (`c1=c5=0`, `c1=-c7&c5=0`) and the singular vertex endpoint (`3` points, all rigid `16D`).
2. **`provers/gct_lab_stage8_8_p1_poles_and_207_closure.py`:**
   - Scans `P1#193, P1#205, P1#207` across `[1:0], [0:1], [1:1], [1:-1], [1:2], [1:17]` and exposes the universal `dim T` jump pole at **`[1:1] = h1 + h2`** (`#193/205: 17 -> 24`, `#207: 15 -> 19`).
   - Closes `P1#207 L_0` (`alpha = 2`): `(1,2,3)` via $Q=(1-10t^2)^3(1+20t^2)^3$, generic `[1,2,3,5,7,0]` via $Q=(1-10t^2)^4(1-2t+21t^2+20t^3)^3$ (`t=2,7` rigid `14D`), and `[1:0]=h1` via $Q=(1-3t^2)^3$ (rigid `14D`).
   - Closes `P1#193[1:1]` (`K=15, 50 eqs, 48 monomials`: `MIS[0,1,3]` order-3 obstructed, `MIS[2]` rigid `14D`), `P1#197[1:1]` (`L_0` rigid `15D`, `L_1` rigid `8D`), `P1#206[1:1]` `MIS1a` ($Q=(1+2t)^2$), and `P1#207[1:1]` `B1` ($Q=(1-15t^2)^3$).
3. **`provers/gct_lab_stage9_exact_qq_certificate.py`:**
   - Independent characteristic-0 `QQ` certificate checking direct `1728 x 729` `(1,1,1)` ranks (`(#156,#156,#156)=710`, `(20,55,85)=710`, `(197,66,108)@[1:1]=712` vs `[1:17]=714`), exact `QQ` rigidity (`D#223 Q_0 u=2`, `P1#197[1:1] L_1`), and exact rational reconstructions (`D#20 Q_C: -312/7`, `P1#193 L_0: (1 - 21/16*t)^2`, `P1#207 (1,3,4): 9/14`, `P1#207 t=1: -29/34`).
4. **Updated pre-generated certificates:** `certificates/` now holds **21 verified JSON reports** (including freshly regenerated `Stage 7`, `Stage 8.4`, `Stage 8.7`, `Stage 8.8`, and `Stage 9`; `Stage 5.2` regenerates via `run_all_gct_stages.py`).

---

## Honest Open Boundaries (Remaining for a Formal Proof of `border_rank(<3,3,3>) >= 18`)

1. **Three remaining `[1:1] = h1 + h2` sub-branches:**
   - `P1#207[1:1] B2` (`c9=0, c7=c5`)
   - `P1#200[1:1] B` (`c5=c7`) and transpose mirror `P1#204[1:1]`
   - `P1#206[1:1] MIS0a` (`c8=c11-c6`) and transpose mirror `P1#215[1:1]`
2. **External prover note:** `D#154 / D#167` (`Stage 8.6`) JSON summary was verified separately and is not bundled as a `.py` prover in `v1.4.0`.
3. **Full projective `(1,1,1)` audit over `P^1[s:t]`:** `[1:0], [0:1], [1:-1], [1:2], [2:1]` gave `0` triples outside `CORE_16`; `[1:1]` gave `38`. A symbolic check across all `[s:t] in P^1(C)` is still required to confirm no other special parameter drops `(1,1,1)` rank to `<= 712`.
4. **Universal characteristic-0 completion:** Lift all remaining `GF(p)` rational curves (`D#20 Q_C`, `P1#193 L_0`, `D#157 L_1`, `P1#207 L_0`, `P1#206 MIS1a`, `P1#207 B1`) to exact $\mathbb{Q}(t)$ identities (holding for all $t \in \mathbb{C}$, not only sampled `t`), verify `rad(I) == intersection P_i` symbolically on all `C_2` cones without hardcoded equations, and verify `slack > 0` ideals cannot saturate via independent `I_210 / I_120` deformations.

---
@software{panchal2026gct333atlas,
  author    = {Vishnu Kumar Panchal},
  Email     = {vishnu.eibil@gmail.com},
  title     = {Exact GCT and Border Apolarity Atlas for 3x3 Matrix Multiplication (<3,3,3> at r = 17)},
  version   = {1.4.0},
  year      = {2026},
  doi       = {10.5281/zenodo.25755040},
  url       = {https://doi.org/10.5281/zenodo.25755040}
}
## Reproduction

Requirements: Python 3.10+, `numpy`, `scipy`, `sympy`.

```bash
pip install numpy scipy sympy
python run_all_gct_stages.py
```

Verify manifest checksums against `MANIFEST.json`. All new scripts (`Stages 8.7, 8.8, 9`) pass under `python -W error::SyntaxWarning`.
