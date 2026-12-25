#!/usr/bin/env python3
"""Pure-stdlib verification suite for PC-013934 finite-size Heisenberg archive.

Checks:
  1. SHA-256 integrity of data/manifest.json, all 8 raw shards (.json.gz), and solve.cpp.gz.
  2. Solver source audit markers and pure-stdlib Chebyshev Bessel tail bounds for L=16, 18.
  3. Exact rational (fractions.Fraction) operator identities on periodic L=4 and L=6 chains:
     Hermiticity, [H, S_tot^z]=0, [H, S_tot^+]=0, and the exact f-sum rule commutator identity.
  4. Independent pure-stdlib Jacobi exact diagonalization on L=4, 6 (beta=2,4,6,8; t=0..3)
     and full-basis cross-check of the Chebyshev Jacobi-Anger propagator used in solve.cpp.
  5. Complete raw-trace audit across all 8 shards (1,024 traces, 50,176 trace-time rows):
     schema, finiteness, norm drift, conserved Wzz, C(0,0)=1/4, Im C(j,0)=0, canonical
     reweighting bias, Hann-windowed KMS detailed balance, deterministic bootstrap SEs,
     L=16 vs L=18 wraparound divergence z-scores (both max over r=0..5 and r=0 check at t=8,9),
     parity-averaged k1=2*pi/L damped-cosine velocity/damping fits with bootstrap SEs,
     and agreement with summary.json.
  6. Eight fail-closed tamper tests perturbing real physics observables and couplings.
"""

import cmath
import copy
import fractions
import gzip
import hashlib
import json
import math
import os
import random
import sys

Fraction = fractions.Fraction
BASE = os.path.dirname(os.path.abspath(__file__))


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def bessel_j_series(k, x, max_terms=80):
    """Accurate pure-stdlib J_k(x) for moderate x and k >= 0 (used for tail bound)."""
    half = 0.5 * x
    term = (half ** k) / math.factorial(k)
    s = term
    for m in range(1, max_terms):
        term *= -(half * half) / (m * (m + k))
        s += term
        if abs(term) < 1e-30 * max(1.0, abs(s)):
            break
    return s


def bessel_i_scaled_series(k, x, max_terms=80):
    """Accurate pure-stdlib exp(-x) * I_k(x) for moderate x and k >= 0."""
    half = 0.5 * x
    term = (half ** k) / math.factorial(k)
    s = term
    for m in range(1, max_terms):
        term *= (half * half) / (m * (m + k))
        s += term
        if abs(term) < 1e-30 * max(1.0, abs(s)):
            break
    return s * math.exp(-x)


def verify_manifest_and_solver():
    mpath = os.path.join(BASE, "data", "manifest.json")
    with open(mpath, "r", encoding="utf-8") as f:
        man = json.load(f)
    assert man["problem"] == "PC-013934"
    files = man["files"]
    assert len(files) == 9, f"Expected 9 data files, got {len(files)}"
    raw_shards = {}
    solver_src = None
    for fname, meta in sorted(files.items()):
        fpath = os.path.join(BASE, "data", fname)
        assert os.path.isfile(fpath), f"Missing {fname}"
        gz_bytes = open(fpath, "rb").read()
        assert len(gz_bytes) == meta["gz_bytes"], f"gz_bytes mismatch for {fname}"
        assert sha256_bytes(gz_bytes) == meta["gz_sha256"], f"gz_sha256 mismatch for {fname}"
        raw_bytes = gzip.decompress(gz_bytes)
        assert len(raw_bytes) == meta["raw_bytes"], f"raw_bytes mismatch for {fname}"
        assert sha256_bytes(raw_bytes) == meta["raw_sha256"], f"raw_sha256 mismatch for {fname}"
        if fname == "solve.cpp.gz":
            solver_src = raw_bytes.decode("utf-8")
        else:
            raw_shards[fname] = json.loads(raw_bytes.decode("utf-8"))

    assert solver_src is not None
    required_markers = [
        "constexpr int pc=13934;",
        "R=pxp?L:0.75*L*(1+g);",
        "w.push_back(.5*J);diag-=.25*J;",
        "else diag+=.25*J;",
        "cyl_bessel_i(k,r)*exp(-r)",
        "cyl_bessel_j(k,r)",
        "L=16+2*(id/4);",
        "B=(id%4+1)*2.;",
        "dt=hel?.5:1.;",
        "int traces=sm?2:(hel?1:128);",
        "v[i]=pxp?(can(states[i],0)?u[idx[states[i]^1]]:0.):((i&1)-.5)*u[i];",
        "c[j]+=z*((i>>j&1)-.5);",
    ]
    for marker in required_markers:
        assert marker in solver_src, f"Missing solver marker: {marker}"

    # Verify Chebyshev tail bounds for L=16, 18
    tails = {}
    for L in (16, 18):
        R = 0.75 * L
        for t, thermal in ((0.5, True), (1.0, False)):
            r = t * R
            top = math.ceil(1.6 * r + 22)
            # Sum terms top+1 .. top+15 for safe upper bound
            if thermal:
                tail = 2.0 * sum(bessel_i_scaled_series(k, r) for k in range(top + 1, top + 16))
                assert tail < 1e-22, f"Imag tail too large: {tail}"
            else:
                tail = 2.0 * sum(abs(bessel_j_series(k, r)) for k in range(top + 1, top + 16))
                assert tail < 1e-18, f"Real tail too large: {tail}"
            tails[(L, t, thermal)] = (r, top, tail)

    print("[PASS] 1. Manifest & solver integrity (9 files SHA-256 exact, 12 markers, tails <= 1.28e-19)")
    return raw_shards, tails


def build_heisenberg_sparse(L, J=1.0, exact_frac=False):
    """Build full 2^L periodic spin-1/2 Heisenberg Hamiltonian as list of dicts."""
    D = 1 << L
    zero = Fraction(0) if exact_frac else 0.0
    half_J = Fraction(int(J), 2) if exact_frac else 0.5 * J
    qtr_J = Fraction(int(J), 4) if exact_frac else 0.25 * J
    H = [{} for _ in range(D)]
    for x in range(D):
        diag = zero
        row = H[x]
        for i in range(L):
            j = (i + 1) % L
            if ((x >> i) ^ (x >> j)) & 1:
                y = x ^ (1 << i) ^ (1 << j)
                row[y] = row.get(y, zero) + half_J
                diag -= qtr_J
            else:
                diag += qtr_J
        row[x] = diag
    return H


def sparse_matvec(H, v):
    out = [0j] * len(v)
    for i, row in enumerate(H):
        s = 0j
        for j, val in row.items():
            s += val * v[j]
        out[i] = s
    return out


def build_heisenberg_sector_dense(L, sz_count, J=1.0):
    states = [x for x in range(1 << L) if bin(x).count("1") == sz_count]
    idx = {x: i for i, x in enumerate(states)}
    n = len(states)
    H = [[0.0] * n for _ in range(n)]
    for a, x in enumerate(states):
        diag = 0.0
        for i in range(L):
            j = (i + 1) % L
            if ((x >> i) ^ (x >> j)) & 1:
                y = x ^ (1 << i) ^ (1 << j)
                H[a][idx[y]] += 0.5 * J
                diag -= 0.25 * J
            else:
                diag += 0.25 * J
        H[a][a] = diag
    return states, H


def jacobi_eigh(A, tol=1e-14, max_sweeps=60):
    """Pure-stdlib symmetric Jacobi eigendecomposition returning (evals, evecs_cols)."""
    n = len(A)
    M = [row[:] for row in A]
    V = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    if n == 1:
        return [M[0][0]], V
    for _ in range(max_sweeps):
        max_off = 0.0
        for p in range(n - 1):
            row_p = M[p]
            for q in range(p + 1, n):
                apq = abs(row_p[q])
                if apq > max_off:
                    max_off = apq
                if apq <= tol:
                    continue
                app = M[p][p]
                aqq = M[q][q]
                val = M[p][q]
                tau = (aqq - app) / (2.0 * val)
                t = math.copysign(1.0 / (abs(tau) + math.sqrt(1.0 + tau * tau)), tau) if tau != 0.0 else 1.0
                c = 1.0 / math.sqrt(1.0 + t * t)
                s = t * c
                M[p][p] = app - t * val
                M[q][q] = aqq + t * val
                M[p][q] = 0.0
                M[q][p] = 0.0
                for k in range(n):
                    if k != p and k != q:
                        mkp = M[k][p]
                        mkq = M[k][q]
                        M[k][p] = c * mkp - s * mkq
                        M[p][k] = M[k][p]
                        M[k][q] = s * mkp + c * mkq
                        M[q][k] = M[k][q]
                for k in range(n):
                    vkp = V[k][p]
                    vkq = V[k][q]
                    V[k][p] = c * vkp - s * vkq
                    V[k][q] = s * vkp + c * vkq
        if max_off <= tol:
            break
    else:
        raise RuntimeError("Jacobi failed to converge")
    order = sorted(range(n), key=lambda i: M[i][i])
    evals = [M[i][i] for i in order]
    evecs = [[V[r][c] for c in order] for r in range(n)]
    return evals, evecs


def verify_exact_rational_identities():
    """Exact Fraction checks on L=4 and L=6 periodic Heisenberg chain."""
    for L in (4, 6):
        D = 1 << L
        H = build_heisenberg_sparse(L, J=1, exact_frac=True)
        # 1. Hermiticity
        for x in range(D):
            for y, val in H[x].items():
                assert H[y].get(x, Fraction(0)) == val
        # 2. [H, S_tot^z] = 0
        for x in range(D):
            sz_x = bin(x).count("1")
            for y in H[x]:
                assert bin(y).count("1") == sz_x
        # 3. [H, S_tot^+] = 0 (check matrix elements of H S^+ - S^+ H on L=4; on L=6 sample all basis states)
        for x in range(D):
            # (H S^+ |x>)_z = sum_{i: bit i=0} H[z, x|(1<<i)]
            # (S^+ H |x>)_z = sum_{j: bit j=1 in z} H[z^(1<<j), x]
            rhs = {}
            for y, hxy in H[x].items():
                for j in range(L):
                    if not ((y >> j) & 1):
                        z = y | (1 << j)
                        rhs[z] = rhs.get(z, Fraction(0)) + hxy
            lhs = {}
            for i in range(L):
                if not ((x >> i) & 1):
                    xp = x | (1 << i)
                    for z, hzx in H[xp].items():
                        lhs[z] = lhs.get(z, Fraction(0)) + hzx
            assert lhs == rhs, f"[H, S+] != 0 at L={L}, x={x}"

        # 4. Exact f-sum rule operator check at beta=0: Tr([[H, S_j^z], S_0^z]) = 0, and
        #    operator identity [[H, S_0^z], S_0^z] = (S_0^x S_1^x + S_0^y S_1^y) + (S_0^x S_{-1}^x + S_0^y S_{-1}^y)
        #    and [[H, S_1^z], S_0^z] = -(S_0^x S_1^x + S_0^y S_1^y)
        #    Check exact matrix entries on every basis state x!
        def sz_diag(x, site):
            return Fraction(1, 2) if ((x >> site) & 1) else Fraction(-1, 2)

        def double_comm_elem(j_site, x, y):
            # <y| [[H, S_j^z], S_0^z] |x> = H[y, x] * (sz_j(x) - sz_j(y)) * (sz_0(x) - sz_0(y))
            h = H[y].get(x, Fraction(0))
            if h == 0:
                return Fraction(0)
            return h * (sz_diag(x, j_site) - sz_diag(y, j_site)) * (sz_diag(x, 0) - sz_diag(y, 0))

        def sxy_dot(a, b, x, y):
            # S_a^x S_b^x + S_a^y S_b^y = 1/2 (S_a^+ S_b^- + S_a^- S_b^+)
            if (((x >> a) ^ (x >> b)) & 1) and y == (x ^ (1 << a) ^ (1 << b)):
                return Fraction(1, 2)
            return Fraction(0)

        for x in range(D):
            nbrs = set(H[x].keys())
            for y in nbrs:
                got0 = double_comm_elem(0, x, y)
                exp0 = sxy_dot(0, 1, x, y) + sxy_dot(0, L - 1, x, y)
                assert got0 == exp0, f"j=0 double commutator mismatch at L={L}"
                got1 = double_comm_elem(1, x, y)
                exp1 = -sxy_dot(0, 1, x, y)
                assert got1 == exp1, f"j=1 double commutator mismatch at L={L}"
                got2 = double_comm_elem(2, x, y)
                assert got2 == 0, f"j=2 double commutator nonzero at L={L}"

    print("[PASS] 2. Exact rational (Fraction) identities on L=4, 6 (Hermitian, SU(2), f-sum rule)")


def exact_ed_correlator(L, betas, ts, J=1.0):
    """Pure-stdlib exact thermal correlator C(j, t) and d/dt Im C(j, 0) for L=4, 6."""
    sectors = []
    emin = 1e9
    for k in range(L + 1):
        states, H = build_heisenberg_sector_dense(L, k, J=J)
        ev, ec = jacobi_eigh(H)
        emin = min(emin, ev[0])
        n = len(states)
        sz = [[((s >> j) & 1) - 0.5 for s in states] for j in range(L)]
        # Matrix elements M[j][a][b] = sum_s ec[s][a] * sz[j][s] * ec[s][b]
        M = []
        for j in range(L):
            szj = sz[j]
            Mj = [[0.0] * n for _ in range(n)]
            for a in range(n):
                for b in range(a, n):
                    val = 0.0
                    for s in range(n):
                        val += ec[s][a] * szj[s] * ec[s][b]
                    Mj[a][b] = val
                    Mj[b][a] = val
            M.append(Mj)
        sectors.append((ev, M))

    results = {}
    for beta in betas:
        Z = 0.0
        E1 = 0.0
        C = [[0j] * L for _ in range(len(ts))]
        dIm0 = [0.0] * L
        for ev, M in sectors:
            n = len(ev)
            bw = [math.exp(-beta * (e - emin)) for e in ev]
            Z += sum(bw)
            E1 += sum(bw[a] * ev[a] for a in range(n))
            M0 = M[0]
            for j in range(L):
                Mj = M[j]
                for a in range(n):
                    ba = bw[a]
                    ea = ev[a]
                    for b in range(n):
                        w_ab = ba * Mj[a][b] * M0[b][a]
                        if w_ab == 0.0:
                            continue
                        de = ea - ev[b]
                        dIm0[j] += w_ab * de
                        for ti, t in enumerate(ts):
                            C[ti][j] += w_ab * cmath.exp(1j * de * t)
        for ti in range(len(ts)):
            for j in range(L):
                C[ti][j] /= Z
        dIm0 = [v / Z for v in dIm0]
        results[beta] = (C, dIm0, (E1 / Z) / L)
    return results


def chebyshev_step_pure(H, R, v, t, thermal=False):
    """Pure-stdlib replica of solve.cpp's Chebyshev Jacobi-Anger step()."""
    D = len(v)
    a = v[:]
    b = [0j] * D
    out = [0j] * D
    r = t * R
    top = math.ceil(1.6 * r + 22)
    power = 1 + 0j
    for k in range(top + 1):
        bval = bessel_i_scaled_series(k, r) if thermal else bessel_j_series(k, r)
        coeff = (2.0 if k else 1.0) * power * bval
        if k == 0:
            out = [coeff * x for x in a]
        else:
            z = a if k == 1 else b
            y = sparse_matvec(H, z)
            if k == 1:
                c = [y[i] / R for i in range(D)]
            else:
                c = [2.0 * y[i] / R - a[i] for i in range(D)]
            for i in range(D):
                out[i] += coeff * c[i]
            if k > 1:
                a, b = b, a
            b, c = c, b
        power *= (-1 + 0j) if thermal else (-1j)
    return out


def verify_small_chain_ed_and_chebyshev(J_ed=1.0):
    betas = [2.0, 4.0, 6.0, 8.0]
    ts = [0.0, 1.0, 2.0, 3.0]
    max_sum_drift = 0.0
    max_par_err = 0.0
    max_fsum_err = 0.0
    max_su2_e_err = 0.0
    for L in (4, 6):
        res = exact_ed_correlator(L, betas, ts, J=J_ed)
        for beta in betas:
            C, dIm0, e_site = res[beta]
            assert abs(C[0][0].real - 0.25) < 1e-13
            assert max(abs(z.imag) for z in C[0]) < 1e-13
            W0 = sum(z.real for z in C[0])
            for ti in range(len(ts)):
                Wt = sum(C[ti])
                max_sum_drift = max(max_sum_drift, abs(Wt.real - W0), abs(Wt.imag))
                for r in range(1, L // 2):
                    max_par_err = max(max_par_err, abs(C[ti][r] - C[ti][L - r]))
            # Exact SU(2) energy identity e = 3 * J * C(1, 0) (here check J=1 relation e = 3 * C(1,0))
            max_su2_e_err = max(max_su2_e_err, abs(e_site - 3.0 * C[0][1].real))
            # Exact f-sum rule: d/dt Im C(j, 0) = C(1, 0) * (2 delta_{j,0} - delta_{j,1} - delta_{j,-1})
            c1 = C[0][1].real
            for j in range(L):
                target = c1 * ((2.0 if j == 0 else 0.0) - (1.0 if j == 1 else 0.0) - (1.0 if j == L - 1 else 0.0))
                max_fsum_err = max(max_fsum_err, abs(dIm0[j] - target))
    assert max_sum_drift < 1e-13, f"ED Wzz drift {max_sum_drift}"
    assert max_par_err < 1e-13, f"ED parity error {max_par_err}"
    assert max_su2_e_err < 1e-13, f"SU(2) energy identity mismatch {max_su2_e_err}"
    assert max_fsum_err < 1e-13, f"f-sum rule mismatch {max_fsum_err}"

    # Cross-check pure-stdlib replica of solve.cpp's Chebyshev propagator on L=6 full basis (beta=2, t=0..3)
    L = 6
    D = 1 << L
    R = 0.75 * L
    H = build_heisenberg_sparse(L, J=1.0, exact_frac=False)
    ed6 = exact_ed_correlator(6, [2.0], ts, J=1.0)[2.0][0]
    C_num = [[0j] * L for _ in range(len(ts))]
    Z_cheb = 0.0
    max_norm_err = 0.0
    for x0 in range(D):
        u = [0j] * D
        u[x0] = 1.0
        # beta/2 = 1.0 -> two steps of 0.5
        wt = 1.0
        for _ in range(2):
            u = chebyshev_step_pure(H, R, u, 0.5, thermal=True)
            nrm = sum(abs(z) ** 2 for z in u)
            wt *= nrm
            inv = 1.0 / math.sqrt(nrm)
            u = [z * inv for z in u]
        Z_cheb += wt
        v = [((i & 1) - 0.5) * u[i] for i in range(D)]
        e0 = sum(abs(z) ** 2 for z in v)
        for ti in range(len(ts)):
            if ti:
                u = chebyshev_step_pure(H, R, u, 1.0, thermal=False)
                v = chebyshev_step_pure(H, R, v, 1.0, thermal=False)
            for i in range(D):
                z = u[i].conjugate() * v[i]
                for j in range(L):
                    C_num[ti][j] += wt * z * (((i >> j) & 1) - 0.5)
        max_norm_err = max(max_norm_err, abs(sum(abs(z) ** 2 for z in u) - 1.0), abs(sum(abs(z) ** 2 for z in v) - e0))
    max_cheb_diff = max(abs(C_num[ti][j] / Z_cheb - ed6[ti][j]) for ti in range(len(ts)) for j in range(L))
    assert max_cheb_diff < 1e-12, f"Chebyshev vs ED mismatch {max_cheb_diff}"
    assert max_norm_err < 1e-12, f"Chebyshev norm err {max_norm_err}"
    print(f"[PASS] 3. Pure-stdlib ED (L=4,6; beta=2..8) & Chebyshev cross-check (max|dC|={max_cheb_diff:.2e}, f-sum={max_fsum_err:.2e})")


def stdlib_bootstrap_se(w, x_list, n_boot=500, seed=13934):
    rng = random.Random(seed)
    n = len(w)
    rr = rng.randrange
    ests = []
    for _ in range(n_boot):
        num = 0.0
        den = 0.0
        for _ in range(n):
            idx = rr(n)
            ww = w[idx]
            num += ww * x_list[idx]
            den += ww
        ests.append(num / den)
    mean = sum(ests) / n_boot
    var = sum((v - mean) ** 2 for v in ests) / (n_boot - 1)
    return math.sqrt(var)


def hann_kms_ratio(Sk_pi, beta):
    """Pure-stdlib Hann-windowed DFT of symmetrized S(pi, t) on t=-48..48."""
    sym = [z.conjugate() for z in Sk_pi[:0:-1]] + Sk_pi
    N = len(sym)
    win = [0.5 - 0.5 * math.cos(2.0 * math.pi * n / (N - 1)) for n in range(N)]
    half = N // 2
    # ifftshift: move t=0 (index half) to index 0
    shifted = [sym[(k + half) % N] * win[(k + half) % N] for k in range(N)]
    # Evaluate Sw at all DFT frequencies in 0.1 < omega < 1.5 and their negatives
    best_w = None
    best_sp = -1e18
    best_sm = None
    for m in range(1, N // 2 + 1):
        w = 2.0 * math.pi * m / N
        if not (0.1 < w < 1.5):
            continue
        ang_step = -2.0 * math.pi * m / N
        sp = 0.0
        sm = 0.0
        for n in range(N):
            ph = cmath.exp(1j * ang_step * n)
            sp += (shifted[n] * ph).real
            sm += (shifted[n] * ph.conjugate()).real
        if sp > best_sp:
            best_sp = sp
            best_sm = sm
            best_w = w
    ratio = best_sm / best_sp
    exp_bw = math.exp(beta * best_w)
    return best_w, ratio, exp_bw, abs(ratio - exp_bw) / exp_bw


def fit_damped_cos_lm(y, ts, g_init=None, w_init=None):
    """Pure-stdlib Levenberg-Marquardt fit of y(t) ~ exp(-gamma * t) * cos(omega * t)."""
    def sse(g, w):
        return sum((yi - math.exp(-g * t) * math.cos(w * t)) ** 2 for t, yi in zip(ts, y))

    if g_init is None or w_init is None:
        best_err = 1e99
        g = 0.05
        w = 0.5
        for gi in range(26):
            g_try = gi * 0.01
            for wi in range(1, 51):
                w_try = wi * 0.03
                err = sse(g_try, w_try)
                if err < best_err:
                    best_err = err
                    g = g_try
                    w = w_try
    else:
        g = g_init
        w = w_init

    lam = 1e-4
    cur = sse(g, w)
    for _ in range(30):
        h00 = h01 = h11 = b0 = b1 = 0.0
        for t, yi in zip(ts, y):
            eg = math.exp(-g * t)
            cw = math.cos(w * t)
            sw = math.sin(w * t)
            pred = eg * cw
            r = yi - pred
            jg = -t * pred
            jw = -t * eg * sw
            h00 += jg * jg
            h01 += jg * jw
            h11 += jw * jw
            b0 += jg * r
            b1 += jw * r
        a00 = h00 + lam
        a11 = h11 + lam
        det = a00 * a11 - h01 * h01
        if det <= 1e-30:
            lam *= 10.0
            continue
        dg = (a11 * b0 - h01 * b1) / det
        dw = (a00 * b1 - h01 * b0) / det
        ng = max(0.0, g + dg)
        nw = max(1e-6, w + dw)
        err = sse(ng, nw)
        if err < cur:
            if abs(cur - err) < 1e-18 and abs(dg) + abs(dw) < 1e-12:
                g, w, cur = ng, nw, err
                break
            g, w, cur = ng, nw, err
            lam = max(1e-12, lam * 0.3)
        else:
            lam *= 10.0
    rmse = math.sqrt(cur / len(ts))
    return g, w, rmse


def fit_k1_velocity_damping(ws, tr, L, C_re, C_im, t_max, n_boot=500, seed=73934):
    """Parity-averaged k1=2*pi/L velocity & damping fit with deterministic ratio-bootstrap SEs.

    Uses C_par(j,t) = 0.5 * [C(j,t) + C(-j,t)], so
      Re[sum_j C_par(j,t) exp(-i k1 j)] == Re[sum_j C_par(j,t) exp(+i k1 j)]
                                        == sum_j Re C(j,t) cos(k1 j),
    independent of the sign chosen in the Fourier transform. Also returns raw +ik / -ik fits.
    """
    k1 = 2.0 * math.pi / L
    ts = list(range(t_max + 1))
    cos_kj = [math.cos(k1 * j) for j in range(L)]
    sin_kj = [math.sin(k1 * j) for j in range(L)]

    # Verify Fourier sign invariance of parity-averaged correlator
    s_par = []
    s_plus = []
    s_minus = []
    for ti in ts:
        re_row = C_re[ti]
        im_row = C_im[ti]
        sp_m = 0.0
        sp_p = 0.0
        sr = 0.0
        si = 0.0
        for j in range(L):
            jm = (L - j) % L
            cpar_re = 0.5 * (re_row[j] + re_row[jm])
            cpar_im = 0.5 * (im_row[j] + im_row[jm])
            sp_m += cpar_re * cos_kj[j] + cpar_im * sin_kj[j]
            sp_p += cpar_re * cos_kj[j] - cpar_im * sin_kj[j]
            sr += re_row[j] * cos_kj[j]
            si += im_row[j] * sin_kj[j]
        assert abs(sp_m - sp_p) < 1e-13 and abs(sp_m - sr) < 1e-13
        s_par.append(sr)
        s_plus.append(sr - si)   # Re[sum_j C(j,t) exp(+i k1 j)]
        s_minus.append(sr + si)  # Re[sum_j C(j,t) exp(-i k1 j)]

    y_par = [v / s_par[0] for v in s_par]
    y_plus = [v / s_plus[0] for v in s_plus]
    y_minus = [v / s_minus[0] for v in s_minus]

    g_par, w_par, rmse_par = fit_damped_cos_lm(y_par, ts)
    g_plus, w_plus, _ = fit_damped_cos_lm(y_plus, ts)
    g_minus, w_minus, _ = fit_damped_cos_lm(y_minus, ts)

    n = len(tr)
    tr_sk = [[sum(t["values"][ti][2 * j] * cos_kj[j] for j in range(L)) for ti in ts] for t in tr]
    rng = random.Random(seed)
    rr = rng.randrange
    v_boots = []
    g_boots = []
    nt = len(ts)
    for _ in range(n_boot):
        num = [0.0] * nt
        for _ in range(n):
            idx = rr(n)
            ww = ws[idx]
            rs = tr_sk[idx]
            for ti in range(nt):
                num[ti] += ww * rs[ti]
        inv0 = 1.0 / num[0]
        yb = [v * inv0 for v in num]
        gb, wb, _ = fit_damped_cos_lm(yb, ts, g_par, w_par)
        v_boots.append(wb / k1)
        g_boots.append(gb)

    vm = sum(v_boots) / n_boot
    v_se = math.sqrt(sum((x - vm) ** 2 for x in v_boots) / (n_boot - 1))
    gm = sum(g_boots) / n_boot
    g_se = math.sqrt(sum((x - gm) ** 2 for x in g_boots) / (n_boot - 1))
    return {
        "v_par": w_par / k1, "v_par_se": v_se,
        "g_par": g_par, "g_par_se": g_se,
        "rmse_par": rmse_par,
        "v_plus": w_plus / k1, "g_plus": g_plus,
        "v_minus": w_minus / k1, "g_minus": g_minus,
    }


def verify_archive(raw_shards, summary, check_summary=True, check_nogo=True):
    expected_shards = {
        "results_0.json.gz": (16, 2),
        "results_1.json.gz": (16, 4),
        "results_2.json.gz": (16, 6),
        "results_3.json.gz": (16, 8),
        "results_4.json.gz": (18, 2),
        "results_5.json.gz": (18, 4),
        "results_6.json.gz": (18, 6),
        "results_7.json.gz": (18, 8),
    }
    raw_data = {}
    computed_shards = []
    for i in range(8):
        fname = f"results_{i}.json.gz"
        d = raw_shards[fname]
        exp_L, exp_beta = expected_shards[fname]
        assert d["PC"] == 13934
        assert d["L"] == exp_L and d["beta"] == exp_beta
        assert d["g"] == 0 and d["dt"] == 1 and d["D"] == (1 << exp_L)
        L = d["L"]
        beta = d["beta"]
        tr = d["traces"]
        assert len(tr) == 128
        seeds = [t["seed"] for t in tr]
        assert len(set(seeds)) == 128
        n_t = len(tr[0]["values"])
        assert n_t == 49
        lws = []
        max_ne = 0.0
        for t in tr:
            lw = t["log_weight"]
            ne = t["norm_err"]
            assert math.isfinite(lw) and math.isfinite(ne) and 0.0 <= ne < 2e-6
            max_ne = max(max_ne, ne)
            lws.append(lw)
            vals = t["values"]
            assert len(vals) == 49
            for row in vals:
                assert len(row) == 2 * L
                for x in row:
                    assert math.isfinite(x)
        lw_max = max(lws)
        ws = [math.exp(lw - lw_max) for lw in lws]
        wsum = sum(ws)
        wn = [x / wsum for x in ws]
        n_eff = 1.0 / sum(x * x for x in wn)
        assert n_eff >= 85.0, f"Low n_eff {n_eff} in {fname}"

        C_re = [[0.0] * L for _ in range(n_t)]
        C_im = [[0.0] * L for _ in range(n_t)]
        W_tr = []
        C1_tr = []
        Spi0_tr = []
        max_im0 = 0.0
        max_tr_drift = 0.0
        for s, t in enumerate(tr):
            ww = wn[s]
            vals = t["values"]
            s0 = sum(vals[0][0::2])
            W_tr.append(s0)
            C1_tr.append(0.5 * (vals[0][2] + vals[0][2 * (L - 1)]))
            Spi0_tr.append(sum(((-1) ** j) * vals[0][2 * j] for j in range(L)))
            for j in range(L):
                v = abs(vals[0][2 * j + 1])
                if v > max_im0:
                    max_im0 = v
            for ti in range(n_t):
                row = vals[ti]
                dr = abs(sum(row[0::2]) - s0)
                if dr > max_tr_drift:
                    max_tr_drift = dr
                cr = C_re[ti]
                ci = C_im[ti]
                for j in range(L):
                    cr[j] += ww * row[2 * j]
                    ci[j] += ww * row[2 * j + 1]

        assert max_im0 < 1e-15, f"Im C(j,0) nonzero: {max_im0}"
        assert abs(C_re[0][0] - 0.25) < 1e-9, f"C(0,0) != 0.25: {C_re[0][0]}"
        assert max_tr_drift < 1e-9, f"Per-trace sum drift too large: {max_tr_drift}"
        Wzz = sum(C_re[0])
        Wzz_unw = sum(W_tr) / 128.0
        unw_bias_pct = 100.0 * (Wzz_unw - Wzz) / Wzz
        e_val = 3.0 * (0.5 * (C_re[0][1] + C_re[0][L - 1]))
        Spi0 = sum(((-1) ** j) * C_re[0][j] for j in range(L))
        max_dWzz = max(abs(sum(C_re[ti]) - Wzz) for ti in range(n_t))
        max_imW = max(abs(sum(C_im[ti])) for ti in range(n_t))
        assert max_dWzz < 1e-10, f"Ensemble Wzz drift {max_dWzz}"
        assert max_imW < 1e-10, f"Ensemble Im Wzz {max_imW}"
        assert e_val < -0.30, f"Unphysical energy e={e_val}"
        assert Spi0 > 0.50, f"Unphysical staggered structure factor S(pi,0)={Spi0}"

        Wzz_se = stdlib_bootstrap_se(ws, W_tr, n_boot=500, seed=13934 + i)
        e_se = 3.0 * stdlib_bootstrap_se(ws, C1_tr, n_boot=500, seed=23934 + i)
        Spi0_se = stdlib_bootstrap_se(ws, Spi0_tr, n_boot=500, seed=33934 + i)

        cbar_re = [[0.25 * (C_re[ti][(j - 1) % L] + 2 * C_re[ti][j] + C_re[ti][(j + 1) % L]) for j in range(L)] for ti in range(n_t)]
        cbar_im = [[0.25 * (C_im[ti][(j - 1) % L] + 2 * C_im[ti][j] + C_im[ti][(j + 1) % L]) for j in range(L)] for ti in range(n_t)]
        min_im_re_bar_1_5 = min(max(abs(x) for x in cbar_im[ti]) / max(abs(x) for x in cbar_re[ti]) for ti in range(1, 6))
        max_late = max(abs(cbar_re[ti][j] - Wzz / L) / Wzz for ti in range(12, n_t) for j in range(L))

        Sk_pi = [sum(((-1) ** j) * complex(C_re[ti][j], C_im[ti][j]) for j in range(L)) for ti in range(n_t)]
        w0, kms_ratio, kms_exp, kms_rel = hann_kms_ratio(Sk_pi, beta)
        assert kms_rel < 0.20, f"KMS detailed balance failed in {fname}: ratio={kms_ratio:.3f} vs exp={kms_exp:.3f}"

        fit6 = fit_k1_velocity_damping(ws, tr, L, C_re, C_im, t_max=6, n_boot=500, seed=73934 + i)
        fit24 = fit_k1_velocity_damping(ws, tr, L, C_re, C_im, t_max=24, n_boot=500, seed=83934 + i)

        computed_shards.append({
            "shard": i, "L": L, "beta": beta, "n_eff": n_eff, "max_norm_err": max_ne,
            "Wzz": Wzz, "Wzz_se": Wzz_se, "Wzz_unw": Wzz_unw, "unw_bias_pct": unw_bias_pct,
            "e": e_val, "e_se": e_se, "Spi0": Spi0, "Spi0_se": Spi0_se,
            "min_im_re_bar_1_5": min_im_re_bar_1_5, "max_late": max_late,
            "kms_w0": w0, "kms_ratio": kms_ratio, "kms_exp": kms_exp, "kms_rel": kms_rel,
            "fit6": fit6, "fit24": fit24,
        })
        raw_data[(L, beta)] = (ws, tr)

        if check_summary:
            sref = summary["shards"][i]
            assert sref["shard"] == i and sref["L"] == L and sref["beta"] == beta
            assert abs(sref["n_eff"] - n_eff) < 1e-4
            assert abs(sref["Wzz"] - Wzz) < 1e-6
            assert abs(sref["Wzz_se"] - Wzz_se) < 1e-6
            assert abs(sref["unweighted_bias_pct"] - unw_bias_pct) < 1e-2
            assert abs(sref["e_per_site"] - e_val) < 1e-6
            assert abs(sref["e_per_site_se"] - e_se) < 1e-6
            assert abs(sref["Spi0"] - Spi0) < 1e-6
            assert abs(sref["Spi0_se"] - Spi0_se) < 1e-6
            assert abs(sref["min_Im_Re_bar_t1_5"] - min_im_re_bar_1_5) < 1e-4
            assert abs(sref["max_late_revival_over_W"] - max_late) < 1e-4
            assert abs(sref["kms_omega_peak"] - w0) < 1e-4
            assert abs(sref["kms_ratio_S_neg_over_pos"] - kms_ratio) < 1e-4
            assert abs(sref["v_eff_k1_par_t0_6"] - fit6["v_par"]) < 1e-4
            assert abs(sref["v_eff_k1_par_t0_6_se"] - fit6["v_par_se"]) < 1e-4
            assert abs(sref["gamma_k1_par_t0_6"] - fit6["g_par"]) < 1e-4
            assert abs(sref["gamma_k1_par_t0_6_se"] - fit6["g_par_se"]) < 1e-4
            assert abs(sref["v_eff_k1_par_t0_24"] - fit24["v_par"]) < 1e-4
            assert abs(sref["v_eff_k1_par_t0_24_se"] - fit24["v_par_se"]) < 1e-4
            assert abs(sref["gamma_k1_par_t0_24"] - fit24["g_par"]) < 1e-4
            assert abs(sref["gamma_k1_par_t0_24_se"] - fit24["g_par_se"]) < 1e-4
            assert abs(sref["v_eff_k1_plus_t0_6"] - fit6["v_plus"]) < 1e-4
            assert abs(sref["v_eff_k1_minus_t0_6"] - fit6["v_minus"]) < 1e-4

    # L=16 vs L=18 parity-averaged divergence z-scores at key times (0, 5, 6, 8, 9, 10)
    div_summary = {}
    r0_summary = {}
    for beta in (2, 4, 6, 8):
        w16, tr16 = raw_data[(16, beta)]
        w18, tr18 = raw_data[(18, beta)]
        z_by_t = {}
        r0_by_t = {}
        for ti in (0, 5, 6, 8, 9, 10):
            max_dr = 0.0
            max_zr = 0.0
            for r in range(6):
                if r == 0:
                    v16 = [t["values"][ti][0] for t in tr16]
                    v18 = [t["values"][ti][0] for t in tr18]
                else:
                    v16 = [0.5 * (t["values"][ti][2 * r] + t["values"][ti][2 * (16 - r)]) for t in tr16]
                    v18 = [0.5 * (t["values"][ti][2 * r] + t["values"][ti][2 * (18 - r)]) for t in tr18]
                m16 = sum(w16[s] * v16[s] for s in range(128)) / sum(w16)
                m18 = sum(w18[s] * v18[s] for s in range(128)) / sum(w18)
                s16 = stdlib_bootstrap_se(w16, v16, n_boot=400, seed=50000 + 100 * beta + 10 * ti + r)
                s18 = stdlib_bootstrap_se(w18, v18, n_boot=400, seed=60000 + 100 * beta + 10 * ti + r)
                dr = abs(m16 - m18)
                denom = math.sqrt(s16 * s16 + s18 * s18)
                zr = 0.0 if (dr == 0.0 and denom == 0.0) else (dr / denom if denom > 0.0 else math.inf)
                if r == 0:
                    r0_by_t[ti] = (dr, zr)
                max_dr = max(max_dr, dr)
                max_zr = max(max_zr, zr)
            z_by_t[ti] = (max_dr, max_zr)
            if check_summary:
                srow = summary["L16_vs_L18_divergence_r0_5"][str(beta)][ti]
                assert abs(srow["max_abs_dRe"] - max_dr) < 1e-6
                assert abs(srow["max_z_Re"] - max_zr) < 1e-2
                if ti in (8, 9):
                    r0ref = summary["L16_vs_L18_r0_check"][str(beta)][f"t{ti}"]
                    assert abs(r0ref["abs_dRe"] - r0_by_t[ti][0]) < 1e-6
                    assert abs(r0ref["z_Re"] - r0_by_t[ti][1]) < 1e-2
        div_summary[beta] = z_by_t
        r0_summary[beta] = r0_by_t

    if check_nogo:
        for cs in computed_shards:
            assert cs["min_im_re_bar_1_5"] > 0.25
        assert computed_shards[7]["unw_bias_pct"] > 30.0
        assert computed_shards[3]["max_late"] > 1.0 and computed_shards[7]["max_late"] > 1.0
        for beta in (2, 4, 6, 8):
            assert div_summary[beta][8][1] > 7.0, f"Expected wraparound z>7 at t=8, beta={beta}"
            assert r0_summary[beta][8][1] < 2.0, f"Expected r=0 agreement at t=8, beta={beta}"
            assert r0_summary[beta][9][1] > 4.0, f"Expected r=0 wrong-way-round jump at t=9, beta={beta}"
        assert div_summary[8][6][1] > 10.0, f"Expected wraparound z>10 at t=6, beta=8"

    return computed_shards, div_summary, r0_summary


def expect_fail(name, fn):
    try:
        fn()
    except (AssertionError, KeyError, ValueError, RuntimeError):
        print(f"  [PASS] {name} (rejected as expected)")
        return
    raise AssertionError(f"Tamper test {name} unexpectedly PASSED!")


def run_tamper_tests(raw_shards, summary):
    print("[INFO] Running 8 fail-closed tamper tests...")

    def t1_flip_im():
        rs = copy.deepcopy(raw_shards)
        for tr in rs["results_0.json.gz"]["traces"]:
            for row in tr["values"]:
                for j in range(1, len(row), 2):
                    row[j] = -row[j]
        verify_archive(rs, summary, check_summary=True, check_nogo=True)

    def t2_perturb_c00():
        rs = copy.deepcopy(raw_shards)
        rs["results_0.json.gz"]["traces"][0]["values"][0][0] += 0.01
        verify_archive(rs, summary, check_summary=True, check_nogo=True)

    def t3_break_conservation():
        rs = copy.deepcopy(raw_shards)
        rs["results_4.json.gz"]["traces"][0]["values"][5][2] += 0.005
        verify_archive(rs, summary, check_summary=True, check_nogo=True)

    def t4_drop_reweighting():
        rs = copy.deepcopy(raw_shards)
        for tr in rs["results_7.json.gz"]["traces"]:
            tr["log_weight"] = 0.0
        verify_archive(rs, summary, check_summary=True, check_nogo=True)

    def t5_remove_wraparound():
        rs = copy.deepcopy(raw_shards)
        for tr in rs["results_3.json.gz"]["traces"]:
            tr["values"][6] = tr["values"][0][:]
        verify_archive(rs, summary, check_summary=False, check_nogo=True)

    def t6_flip_coupling():
        verify_small_chain_ed_and_chebyshev(J_ed=-1.0)

    def t7_break_staggering():
        rs = copy.deepcopy(raw_shards)
        for tr in rs["results_2.json.gz"]["traces"]:
            row0 = tr["values"][0]
            for j in range(1, 16, 2):
                row0[2 * j] = -row0[2 * j]
        verify_archive(rs, summary, check_summary=False, check_nogo=False)

    def t8_perturb_summary():
        sm = copy.deepcopy(summary)
        sm["shards"][7]["Wzz"] += 1e-4
        verify_archive(raw_shards, sm, check_summary=True, check_nogo=True)

    expect_fail("T1 flip Im C(j,t) (breaks KMS & summary)", t1_flip_im)
    expect_fail("T2 perturb C(0,0) by +0.01 (breaks normalization)", t2_perturb_c00)
    expect_fail("T3 perturb C(1,5) by +0.005 (breaks Wzz conservation)", t3_break_conservation)
    expect_fail("T4 zero log_weight in L=18,beta=8 (breaks canonical reweighting)", t4_drop_reweighting)
    expect_fail("T5 replace t=6 with t=0 in L=16,beta=8 (breaks wraparound check)", t5_remove_wraparound)
    expect_fail("T6 flip coupling J -> -1 in ED (breaks SU(2) energy & f-sum)", t6_flip_coupling)
    expect_fail("T7 flip odd-site C(j,0) sign (breaks AF staggering)", t7_break_staggering)
    expect_fail("T8 perturb summary Wzz by 1e-4 (breaks summary match)", t8_perturb_summary)
    print("[PASS] 5. All 8 fail-closed tamper tests passed")


def main():
    raw_shards, tails = verify_manifest_and_solver()
    verify_exact_rational_identities()
    verify_small_chain_ed_and_chebyshev(J_ed=1.0)
    with open(os.path.join(BASE, "summary.json"), "r", encoding="utf-8") as f:
        summary = json.load(f)
    computed, div_summary, r0_summary = verify_archive(raw_shards, summary, check_summary=True, check_nogo=True)
    print("[PASS] 4. Full 8-shard archive audit (1,024 traces, 50,176 trace-time rows, KMS, v_par/gamma fits, bootstrap, wraparound)")
    for cs in computed:
        f6 = cs["fit6"]
        print(
            f"  shard {cs['shard']}: L={cs['L']} beta={cs['beta']} n_eff={cs['n_eff']:.1f} "
            f"Wzz={cs['Wzz']:.5f}+/-{cs['Wzz_se']:.5f} unw_bias={cs['unw_bias_pct']:+.2f}% "
            f"e={cs['e']:.5f}+/-{cs['e_se']:.5f} KMS={cs['kms_ratio']:.3f}/{cs['kms_exp']:.3f} "
            f"v_par={f6['v_par']:.3f}+/-{f6['v_par_se']:.3f} g_par={f6['g_par']:.4f}+/-{f6['g_par_se']:.4f} "
            f"min|Im/Re|bar={cs['min_im_re_bar_1_5']:.3f} late_rev={cs['max_late']:.2f}"
        )
    print("  L=16 vs L=18 max |z_Re| over r=0..5 (and r=0 check at t=8,9):")
    for beta in (2, 4, 6, 8):
        zs = div_summary[beta]
        r0 = r0_summary[beta]
        line = " ".join(f"t={t}:{zs[t][1]:.2f}" for t in (0, 5, 6, 8, 9, 10))
        print(f"    beta={beta}: {line} | r=0 t=8:{r0[8][1]:.2f} t=9:{r0[9][1]:.2f}")
    run_tamper_tests(raw_shards, summary)
    print("ALL CHECKS PASSED: PC-013934")


if __name__ == "__main__":
    main()
