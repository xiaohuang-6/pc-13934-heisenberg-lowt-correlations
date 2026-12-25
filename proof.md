# PC-013934: Solver Audit, Exact Identities, and Finite-Size Crossover Analysis

## 1. Problem Statement and Scope

`PC-013934` asks whether, for the infinite nearest-neighbor isotropic spin-$1/2$ antiferromagnetic Heisenberg chain
$$H = J \sum_j \mathbf{S}_j \cdot \mathbf{S}_{j+1} \quad (J = 1,\ \hbar = k_B = 1)$$
in zero magnetic field at fixed low positive temperature $0 < T \ll J$ ($\beta = 1/T$), the longitudinal equilibrium dynamical spin correlation function
$$C(j, t) = \langle S_j^z(t)\, S_0^z(0) \rangle_\beta = \frac{\mathrm{Tr}\!\left(e^{-\beta H} e^{i H t} S_j^z e^{-i H t} S_0^z\right)}{\mathrm{Tr}\!\left(e^{-\beta H}\right)}$$
converges to the stationary 1D Kardar–Parisi–Zhang (Prähofer–Spohn) scaling function $f_{\mathrm{KPZ}}(u)$ on superdiffusive scales $|j| \sim (\lambda_{\mathrm{KPZ}}(T) t)^{2/3}$ in the regime $t \gg t^*(j, T) \sim \beta + c |j|^{3/2}$, where $|\operatorname{Im} C(j, t)| \ll |\operatorname{Re} C(j, t)|$ and staggered correlations have decayed over $\xi(T) \propto 1/T$.

**Scope (partial result — negative window / benchmark).** This package verifies all 8 archived finite-size canonical-typicality shards ($L \in \{16, 18\}$, $\beta \in \{2, 4, 6, 8\}$, $t = 0, 1, \dots, 48$, $\Delta t = 1$, 128 independent random-phase traces per shard = 1,024 traces / 50,176 trace-time rows) together with the archived solver source `data/solve.cpp.gz`. It proves exact small-chain identities and provides verified finite-size error bars for the pre-wraparound dynamical window, canonical reweighting bias, KMS detailed balance, parity-averaged ballistic mode velocity/damping fits, and $L = 16$ vs $L = 18$ wraparound divergence (the wraparound mechanism itself being already known from Fabricius, Löw, and Stolze, *Phys. Rev. B* **55**, 5833 (1997), `arXiv:cond-mat/9611077`, Section IV). It does **not** reach the asymptotic hydrodynamic regime $t \gg t^*(j, T)$ and does **not** test, confirm, or distinguish $f_{\mathrm{KPZ}}(u)$ from Gaussian or other $z = 3/2$ shapes.

---

## 2. Line-by-Line Audit of `solve.cpp` (Zero Bugs Found)

With `pc = 13934`, both compile-time branch flags `pxp` (`pc == 6384`) and `hel` (`pc == 3309`) are `false`, and global coupling `g` defaults to `0.0`.

1. **Hamiltonian and Hilbert space (`build()`, lines 10–27):**
   - Full Hilbert space `D = 2^L` (`L = 16` gives `65,536`; `L = 18` gives `262,144`), required for the canonical thermal trace.
   - Nearest-neighbor periodic coupling (`a = 1`, `j = (i + 1) % L`, `J = 1`): opposite spins get off-diagonal amplitude $+0.5$ ($\frac{1}{2}(S_i^+ S_j^- + S_i^- S_j^+)$) and diagonal $-0.25$; parallel spins get diagonal $+0.25$. Exact $H = \sum_{i=0}^{L-1} \mathbf{S}_i \cdot \mathbf{S}_{i+1}$.
   - Weights are stored as IEEE 754 `float`. Every bond contributes $\pm 1/4$ or $+1/2$, and for $L \le 18$ the diagonal lies in $[-4.5, 4.5]$ in multiples of $1/4$; all values are **exact** in binary32.
   - Spectral radius bound `R = 0.75 * L`. Each bond $\mathbf{S}_i \cdot \mathbf{S}_{i+1}$ has eigenvalues $-3/4$ (singlet) and $+1/4$ (triplet), so $\|H\|_2 \le 0.75 L = R$, ensuring $h = H/R$ has spectrum inside $[-1, 1]$.

2. **Chebyshev Jacobi–Anger propagation (`step()`, lines 29–46):**
   - Real time (`thermal = false`): computes $e^{-i r h} = J_0(r) T_0(h) + 2 \sum_{k=1}^{K} (-i)^k J_k(r) T_k(h)$ with $r = t R$.
   - Imaginary time (`thermal = true`): computes $e^{-r(1+h)} = e^{-r} \bigl[I_0(r) T_0(h) + 2 \sum_{k=1}^{K} (-1)^k I_k(r) T_k(h)\bigr]$, preventing exponential overflow.
   - Cutoff $K = \lceil 1.6 r + 22 \rceil$. Pure-stdlib series bounds confirm negligible truncation error:
     - $L = 16$, $\Delta\tau = 0.5$ ($r = 6.00$, $K = 32$): tail $\le 4.1 \times 10^{-24}$.
     - $L = 16$, $\Delta t = 1.0$ ($r = 12.00$, $K = 42$): tail $\le 4.2 \times 10^{-20}$.
     - $L = 18$, $\Delta\tau = 0.5$ ($r = 6.75$, $K = 33$): tail $\le 1.0 \times 10^{-23}$.
     - $L = 18$, $\Delta t = 1.0$ ($r = 13.50$, $K = 44$): tail $\le 1.3 \times 10^{-19}$.

3. **Canonical typicality estimator (`run()`, lines 47–80):**
   - Draws a random-phase state $|\psi\rangle = D^{-1/2} \sum_x e^{i \phi_x} |x\rangle$ with i.i.d. $\phi_x \sim \mathrm{Unif}[0, 2\pi)$ from a per-trace `mt19937_64(139340000 + 1000*id + i)` (thread-safe; read-only Hamiltonian arrays).
   - Evolves in imaginary time in steps of at most $0.5$ to total $\beta / 2$, accumulating `log_weight` $= \ln \langle \psi | e^{-\beta(H+R)} | \psi \rangle$ and normalizing $|u(0)\rangle$. The common factor $e^{-\beta R}$ cancels identically in within-shard normalized ratios.
   - Sets $|v(0)\rangle = S_0^z |u(0)\rangle$ (`(i & 1) - 0.5`) with initial norm squared `e0 = 0.25`.
   - At $t = n \Delta t$ ($n = 0, \dots, 48$), outputs $\langle u(t) | S_j^z | v(t) \rangle = \langle \psi | e^{-\beta(H+R)/2} S_j^z(t) S_0^z(0) e^{-\beta(H+R)/2} | \psi \rangle / w$. Thus $\sum_s e^{\log w_s} c_s(j, t) / \sum_s e^{\log w_s}$ is a consistent ratio estimator of the complex correlator $C(j, t) = \langle S_j^z(t) S_0^z(0) \rangle_\beta$ (interleaved real, imaginary order).
   - Norm drift is checked against `2e-6`; across all 1,024 archived traces, $\max|\mathrm{drift}| = 1.15 \times 10^{-13}$.

4. **Independent Exact Diagonalization Cross-Checks:**
   - **Recorded build-time C++ / SciPy ED checks:** Compiling the exact `build()` and `step()` routines from `solve.cpp` against independent `scipy.linalg.eigh` sector ED gives:
     - $L = 8$, full basis trace, $\beta \in \{2, 4, 6, 8\}$, $t \in \{0, 1, 2, 3\}$: $\max |\Delta C| = 3.581 \times 10^{-15}$.
     - $L = 10$, 8 basis states, $\beta = 4$, $t \in \{0, 1, 2, 3\}$: $\max |\Delta \log w| = 4.619 \times 10^{-14}$, $\max |\Delta C| = 2.072 \times 10^{-15}$.
     - $L = 12$, 8 basis states, $\beta = 4$, $t \in \{0, 1, 2, 3\}$: $\max |\Delta \log w| = 4.263 \times 10^{-14}$, $\max |\Delta C| = 3.512 \times 10^{-15}$.
   - **Live pure-stdlib replay (`verify.py`):** Exact Jacobi ED on $L = 4, 6$ ($\beta \in \{2, 4, 6, 8\}$, $t \in \{0, 1, 2, 3\}$) plus a pure-stdlib replica of `solve.cpp`'s Chebyshev propagator on the full $L = 6$ basis agree to machine precision (recorded in `check_output.txt`).

---

## 3. Exact Algebraic Identities and Sum Rules

For the periodic isotropic Heisenberg chain $H = \sum_{j=0}^{L-1} \mathbf{S}_j \cdot \mathbf{S}_{j+1}$ ($J = 1$):

1. **Normalization, reality at $t=0$, and conservation:**
   - $C(0, 0) = \langle (S_0^z)^2 \rangle_\beta = 1/4$, identically for every state and trace.
   - $\operatorname{Im} C(j, 0) = 0$ identically.
   - Because $[H, S_{\mathrm{tot}}^z] = 0$, the spatial sum $W_{zz}(\beta) = \sum_{j=0}^{L-1} C(j, t) = \frac{1}{L}\langle (S_{\mathrm{tot}}^z)^2 \rangle_\beta = T \chi_{zz}(T)$ is purely real and conserved in $t$ **even within each individual typicality trace**.
2. **$SU(2)$ energy–correlation identity:**
   - By exact $SU(2)$ invariance ($[H, S_{\mathrm{tot}}^+] = 0$), $\langle \mathbf{S}_0 \cdot \mathbf{S}_1 \rangle_\beta = 3 \langle S_0^z S_1^z \rangle_\beta = 3 C(1, 0)$, so the internal energy per site is $e(\beta) = 3 C(1, 0)$.
3. **Exact short-time lattice $f$-sum rule:**
   - Differentiating $C(j, t) = \langle e^{iHt} S_j^z e^{-iHt} S_0^z \rangle_\beta$ at $t = 0$ and using cyclicity of the trace ($\langle [H, S_j^z S_0^z] \rangle_\beta = 0$) gives
     $$\left.\frac{d}{dt} C(j, t)\right|_{t=0} = \frac{i}{2} \langle [[H, S_j^z], S_0^z] \rangle_\beta.$$
   - Explicit operator evaluation (verified entry-by-entry over `fractions.Fraction` on $L = 4, 6$ in `verify.py`) yields
     $$[[H, S_0^z], S_0^z] = (S_0^x S_1^x + S_0^y S_1^y) + (S_0^x S_{-1}^x + S_0^y S_{-1}^y), \qquad [[H, S_1^z], S_0^z] = -(S_0^x S_1^x + S_0^y S_1^y),$$
     and $[[H, S_j^z], S_0^z] = 0$ for $|j| \ge 2$ (mod $L$). Using $SU(2)$ invariance $\langle S_0^x S_1^x + S_0^y S_1^y \rangle_\beta = 2 C(1, 0)$ gives
     $$\left.\frac{d}{dt}\operatorname{Im} C(j, t)\right|_{t=0} = C(1, 0)\,(2\delta_{j,0} - \delta_{j,1} - \delta_{j,-1}), \qquad \sum_j j_{\min}^2 \left.\frac{d}{dt}\operatorname{Im} C(j, t)\right|_{t=0} = -2 C(1, 0) = -\frac{2}{3} e(\beta) > 0.$$
   - This fixes the exact short-time sign and magnitude of the imaginary part ($\operatorname{Im} C(0, 1) < 0$, $\operatorname{Im} C(1, 1) > 0$ at $J > 0$); e.g. at $L = 18, \beta = 8$, $2 C(1, 0) = -0.2934$ matches the observed $\operatorname{Im} C(0, 1) = -0.1824$ and $\operatorname{Im} C(1, 1) = +0.0911$ at $\Delta t = 1$.

---

## 4. Audit of All 8 Shards (`L = 16, 18`; `beta = 2, 4, 6, 8`)

All 8 shards are complete, finite (`0` NaN/Inf), and have 128 unique trace seeds each. Effective sample sizes $N_{\mathrm{eff}} = (\sum_s w_s)^2 / \sum_s w_s^2$ stay high across all temperatures (`87.2` to `127.3` out of `128`). Uncertainties below are deterministic ratio-bootstrap standard errors (`500` draws).

| Shard | $L$ | $\beta$ | $N_{\mathrm{eff}}$ | $\max$ norm err | $W_{zz}$ | Unw. bias | $e = 3C(1,0)$ | $\xi_{\cosh}$ ($\beta/2$) | $S(\pi,-\omega)/S(\pi,\omega)$ vs $e^{\beta\omega}$ | $v_{\mathrm{eff,par}}(k_1)$ ($\gamma_{k_1,\mathrm{par}}$) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 16 | 2 | 126.9 | $6.53\times 10^{-14}$ | $0.07149 \pm 0.00177$ | $+0.78\%$ | $-0.34026 \pm 0.00157$ | $1.307 \pm 0.010$ ($1.0$) | $1.497 / 1.679$ | $1.057 \pm 0.014$ ($0.0989 \pm 0.0044$) |
| 1 | 16 | 4 | 115.4 | $9.57\times 10^{-14}$ | $0.03545 \pm 0.00242$ | $+5.64\%$ | $-0.41616 \pm 0.00144$ | $2.252 \pm 0.035$ ($2.0$) | $2.852 / 2.819$ | $1.433 \pm 0.027$ ($0.0430 \pm 0.0030$) |
| 2 | 16 | 6 | 91.1 | $9.93\times 10^{-14}$ | $0.01728 \pm 0.00184$ | $+28.40\%$ | $-0.43408 \pm 0.00111$ | $2.972 \pm 0.080$ ($3.0$) | $5.093 / 4.733$ | $1.488 \pm 0.017$ ($0.0210 \pm 0.0019$) |
| 3 | 16 | 8 | 90.0 | $1.00\times 10^{-13}$ | $0.01172 \pm 0.00123$ | $+28.28\%$ | $-0.44044 \pm 0.00079$ | $3.561 \pm 0.117$ ($4.0$) | $7.802 / 7.947$ | $1.551 \pm 0.009$ ($0.0150 \pm 0.0013$) |
| 4 | 18 | 2 | 127.3 | $3.96\times 10^{-14}$ | $0.07060 \pm 0.00139$ | $+0.30\%$ | $-0.34334 \pm 0.00119$ | $1.293 \pm 0.010$ ($1.0$) | $1.609 / 1.679$ | $1.040 \pm 0.010$ ($0.0762 \pm 0.0039$) |
| 5 | 18 | 4 | 118.0 | $7.02\times 10^{-14}$ | $0.03649 \pm 0.00244$ | $+3.39\%$ | $-0.41959 \pm 0.00123$ | $2.207 \pm 0.037$ ($2.0$) | $2.356 / 2.819$ | $1.410 \pm 0.030$ ($0.0341 \pm 0.0043$) |
| 6 | 18 | 6 | 101.4 | $6.06\times 10^{-14}$ | $0.02074 \pm 0.00191$ | $+10.31\%$ | $-0.43339 \pm 0.00106$ | $3.103 \pm 0.072$ ($3.0$) | $3.971 / 4.733$ | $1.479 \pm 0.026$ ($0.0174 \pm 0.0026$) |
| 7 | 18 | 8 | 87.2 | $1.15\times 10^{-13}$ | $0.01278 \pm 0.00136$ | $+35.56\%$ | $-0.43988 \pm 0.00067$ | $3.750 \pm 0.116$ ($4.0$) | $6.996 / 7.947$ | $1.552 \pm 0.014$ ($0.0127 \pm 0.0012$) |

Key verified physical findings:

1. **Canonical reweighting is essential:** Because singlet-rich low-energy random-phase states carry higher $\log w$ and lower $(S_{\mathrm{tot}}^z)^2$ (`corr(log_weight, W_zz)` $= -0.14$ to $-0.40$), omitting `exp(log_weight)` biases $W_{zz}$ upward by $+28.3\%$ ($L = 16, \beta = 8$) and $+35.6\%$ ($L = 18, \beta = 8$).
2. **Exact finite-size thermodynamic trend:** Exact ED on smaller even chains gives singlet-triplet gaps $\Delta_{ST} = 0.5227$ ($L=8$), $0.4232$ ($L=10$), $0.3559$ ($L=12$) — tracking $\pi v / L = \pi^2 / (2 L)$ — and monotonic growth of $W_{zz}(\beta = 8)$: $0.00369$ ($L=8$), $0.00629$ ($L=10$), $0.00859$ ($L=12$), reaching $0.01172 \pm 0.00123$ ($L=16$) and $0.01278 \pm 0.00136$ ($L=18$). At $\beta = 2$, $\chi_{zz} = \beta W_{zz} = 0.1430 \pm 0.0035$ ($L=16$) and $0.1412 \pm 0.0028$ ($L=18$) agree with the thermodynamic Bethe-ansatz value $\chi(T=0.5J) \approx 0.142$ (Eggert–Affleck–Takahashi 1994; Johnston et al. 2000).
3. **KMS detailed balance:** Hann-windowed Fourier transformation of the symmetrized staggered correlator $S(\pi, t)$ over $t \in [-48, 48]$ reproduces the KMS ratio $S(\pi, -\omega)/S(\pi, \omega) = e^{\beta\omega}$ at the finite-size triplet peak $\omega_0 = 0.2591 \approx \pi v / L$ within $1.2\%$–$16.4\%$ across all 8 shards (`1.50/1.61` vs `1.68` at $\beta=2$, `2.85/2.36` vs `2.82` at $\beta=4$, `5.09/3.97` vs `4.73` at $\beta=6$, `7.80/7.00` vs `7.95` at $\beta=8$).
4. **Parity-averaged ballistic TLL mode extraction (replayed in `verify.py`):** Because a finite ensemble of random-phase traces retains a small parity-odd imaginary residual, $\operatorname{Re}\!\left[\sum_j C(j, t) e^{\pm i k_1 j}\right] = \sum_j \operatorname{Re} C(j, t)\cos(k_1 j) \mp \sum_j \operatorname{Im} C(j, t)\sin(k_1 j)$ depends on the sign chosen in the Fourier transform (for example, at $L = 18, \beta = 4$ on $t \in [0, 6]$, $e^{+i k_1 j}$ gives $v_{\mathrm{eff}} = 1.307$ while $e^{-i k_1 j}$ gives $1.515$). We therefore fit the **parity-averaged** correlator $C_{\mathrm{par}}(j, t) = \frac{1}{2}[C(j, t) + C(-j, t)]$, for which $S_{\mathrm{par}}(k_1, t) = \sum_j \operatorname{Re} C_{\mathrm{par}}(j, t)\cos(k_1 j)$ is identically invariant under $e^{-i k_1 j} \leftrightarrow e^{+i k_1 j}$ (explicitly asserted in `verify.py`). Pure-stdlib Levenberg–Marquardt fits of $S_{\mathrm{par}}(k_1, t) / S_{\mathrm{par}}(k_1, 0) \approx e^{-\gamma t} \cos(\omega t)$ on $t \in [0, 6]$ at $k_1 = 2\pi / L$ with 500-draw deterministic ratio-bootstrap SEs yield monotonically increasing $v_{\mathrm{eff,par}} = \omega / k_1$ approaching the exact spinon velocity $v = \pi J / 2 \approx 1.5708$ for both $L = 16$ ($1.057 \pm 0.014 \to 1.433 \pm 0.027 \to 1.488 \pm 0.017 \to 1.551 \pm 0.009$) and $L = 18$ ($1.040 \pm 0.010 \to 1.410 \pm 0.030 \to 1.479 \pm 0.026 \to 1.552 \pm 0.014$), while effective damping decreases monotonically ($\gamma = 0.0989 \pm 0.0044 \to 0.0150 \pm 0.0013$ for $L = 16$, and $0.0762 \pm 0.0039 \to 0.0127 \pm 0.0012$ for $L = 18$). As a window check, fitting $t \in [0, 24]$ (also replayed in `verify.py` and recorded in `summary.json`) yields $v_{\mathrm{eff,par}} = 1.163 \pm 0.010 \to 1.557 \pm 0.003$ for $L = 18$, while `t in [0, 5]` agrees with `t in [0, 6]` to within `0.015` across all 8 shards.

---

## 5. Known Wraparound Boundary Quantified at $L = 16, 18$ (No-Go for KPZ)

That finite-size deviations in time-dependent correlations of periodic spin-$1/2$ XXZ rings arise from ballistic propagation **"the wrong way round"** the ring is well established: Fabricius, Löw, and Stolze (*Phys. Rev. B* **55**, 5833 (1997), `arXiv:cond-mat/9611077`, Section IV) already demonstrated this mechanism for rings up to $N = 16$ (with Hamiltonian convention $H = 2J\sum_i \cdots$), showing that the onset occurs earlier for larger separation $n$ because the wrapped correlation travels distance $N - n$ rather than $n$, and also earlier at lower $T$ due to the small, size-dependent density of states at low frequencies.

Distinguishing the two geometric scales with exact spinon velocity $v = \pi J / 2 \approx 1.5708$:
- **Full-ring (antipode) collision time**, where counter-propagating fronts meet at $j = L/2$:
  $$t_{\mathrm{antipode}}(L) = \frac{L}{2v} = \frac{L}{\pi} \approx \begin{cases} 5.093 & (L = 16), \\ 5.730 & (L = 18). \end{cases}$$
- **Fixed-separation wrong-way-round arrival time** for $C(r, t)$ (distance $L - r$):
  $$t_{\mathrm{wrap}}(L, r) \approx \frac{L - r}{v} = \frac{2(L - r)}{\pi}, \qquad\text{so for } L = 16:\ \begin{cases} 7.003 & (r = 5), \\ 10.186 & (r = 0). \end{cases}$$

Comparing parity-averaged $\operatorname{Re} C(r, t)$ between $L = 16$ and $L = 18$ over $r \in \{0, \dots, 5\}$ (`summary.json`, deterministic ratio bootstrap, `400` draws) directly quantifies this separation-dependent onset in the new $L = 16, 18$ data:

| $\beta$ | $t = 0$ (max $r\le 5$) | $t = 5$ (max $r\le 5$) | $t = 6$ (max $r\le 5$) | $t = 8$ (max $r\le 5$) | $t = 10$ (max $r\le 5$) | $r = 0,\ t = 8$ | $r = 0,\ t = 9$ | Late revival ($t \ge 12$, $L=16/18$) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | $1.67\sigma$ | $1.38\sigma$ | $0.87\sigma$ | $8.03\sigma$ | $11.49\sigma$ | $0.72\sigma$ | $4.48\sigma$ | $0.054 / 0.041\, W_{zz}$ |
| 4 | $1.83\sigma$ | $1.52\sigma$ | $2.63\sigma$ | $10.15\sigma$ | $18.00\sigma$ | $0.57\sigma$ | $15.63\sigma$ | $0.320 / 0.236\, W_{zz}$ |
| 6 | $0.47\sigma$ | $2.82\sigma$ | $4.23\sigma$ | $16.66\sigma$ | $32.82\sigma$ | $0.01\sigma$ | $25.05\sigma$ | $0.983 / 0.602\, W_{zz}$ |
| 8 | $1.13\sigma$ | $5.08\sigma$ | $10.16\sigma$ | $26.69\sigma$ | $38.52\sigma$ | $0.64\sigma$ | $38.82\sigma$ | $1.694 / 1.323\, W_{zz}$ |

Crucially, the $r \le 5$ maximum does **not** mark $t = L/\pi$ uniformly: at $r = 0$, $L = 16$ and $L = 18$ still agree within $< 1\sigma$ at $t = 8$ across all four temperatures (`0.72, 0.57, 0.01, 0.64`, consistent with $t_{\mathrm{wrap}}(16, 0) \approx 10.19$) before jumping sharply at $t = 9$ (`4.48–38.82\sigma`). Meanwhile, larger separations within $r \le 5$ diverge earlier (at $t = 8$, $r = 5$ gives $8.03\sigma, 10.15\sigma, 16.66\sigma, 25.62\sigma$, and at $\beta = 8$ finite-$T$ precursor broadening / small low-frequency DOS shifts significant divergence to $t = 5, r = 4$ at $5.08\sigma$ and $t = 6, r = 5$ at $10.16\sigma$).

Three independent diagnostics confirm that this archive **cannot** access the KPZ hydrodynamic regime:
1. **Wraparound arrives before $t \sim 24$ ($3\beta$ at $\beta = 8$):** The antipode collision $t_{\mathrm{antipode}} = 5.09\text{–}5.73$ falls right at $\beta = 6$ and strictly below $\beta = 8$, and even the single-site ($r = 0$) wrong-way-round return time $L/v \approx 10.19\text{–}11.46$ (and earlier at $r > 0$, e.g. $7.00$ at $r = 5$ for $L = 16$) is well below $3\beta = 24$; empirically, $r = 0$ already jumps to $38.82\sigma$ at $t = 9$ for $\beta = 8$.
2. **Non-hydrodynamic quantum imaginary part persists throughout $t \le 5$:** Even after two-site staggered averaging $\bar{C}(j, t) = [C(j-1, t) + 2C(j, t) + C(j+1, t)]/4$, the ratio $\max_j |\operatorname{Im} \bar{C}(j, t)| / \max_j |\operatorname{Re} \bar{C}(j, t)|$ stays $\ge 0.294$ (and raw $\ge 0.642$) across all $t \in [1, 5]$ and all $\beta \in \{2, 4, 6, 8\}$.
3. **Coherent late-time finite-size revivals:** For $t \ge 12$, $\max |\bar{C}(j, t) - W_{zz}/L| / W_{zz}$ reaches $0.98$–$1.69$ at $\beta = 6, 8$, dominated by the discrete finite-size triplet peak near $\omega_0 \approx 0.26 \approx \pi v / L$.

**Minimal chain-size bounds:**
- **Fixed-separation ($C(r, t)$) wraparound condition:** Avoiding wrong-way-round arrival over distance $L - r$ up to time $t$ requires roughly $L > v t + r$ with $v = \pi / 2$. At $r = 0$ ($L > \frac{\pi}{2} t$):
  - $t = 24$ ($3\beta$ at $\beta = 8$) requires $L \ge 38$ (since $24\pi/2 \approx 37.70$).
  - $t = 100$ requires $L \ge 158$ (since $100\pi/2 \approx 157.08$).
- **Full-ring (antipode) condition:** Ensuring the two counter-propagating fronts have not met at the antipode $L/2$ up to time $t$ requires the stricter bound $L > 2 v t = \pi t$:
  - $t = 24$ requires $L \ge 76$ (since $24\pi \approx 75.40$).
  - $t = 100$ requires $L \ge 315$ (since $100\pi \approx 314.16$).

Even the $r = 0$ lower bound ($L \ge 38$ gives $D = 2^{38} \approx 2.75 \times 10^{11}$) lies far beyond full-Hilbert-space typicality, confirming why matrix-product-state purification or related tensor-network methods are necessary to probe the asymptotic low-$T$ KPZ crossover in `PC-013934`.

---

## 6. Literature Context

- **Static thermodynamics and logarithmic corrections:** Eggert, Affleck, and Takahashi, *PRL* **73**, 332 (1994) (`doi:10.1103/PhysRevLett.73.332`); Starykh, Singh, and Sandvik, *PRL* **78**, 539 (1997) (`arXiv:cond-mat/9610015`); Johnston et al., *PRB* **61**, 9558 (2000) (`doi:10.1103/PhysRevB.61.9558`). These establish the thermodynamic-limit $\chi(T)$ and temperature-dependent logarithmic corrections to $\xi(T)$ that our $L = 16, 18$ static values reproduce up to finite-size singlet-triplet gap suppression at $\beta = 6, 8$.
- **Finite-size wraparound in exact finite-$T$ real-time correlations:** Fabricius, Löw, and Stolze, *Phys. Rev. B* **55**, 5833 (1997) (`arXiv:cond-mat/9611077`, `doi:10.1103/PhysRevB.55.5833`). Using complete diagonalization on spin-$1/2$ XXZ rings up to $N = 16$ ($H = 2J\sum_i \cdots$), Section IV already explained finite-size deviations in time-dependent pair correlations $\langle S_l^z(t) S_{l+n}^z\rangle$ as ballistic propagation "the wrong way round" over distance $N - n$, with onset shifting earlier at larger $n$ and lower $T$ (and estimated the antipode cutoff $t_c \approx N/(4J)$ from the spatial variance $\sigma_z^2(t)$).
- **Finite-$T$ real-time methods:** Karrasch, Bardarson, and Moore, *PRL* **108**, 227206 (2012) (`doi:10.1103/PhysRevLett.108.227206`) introduced purification-based finite-$T$ DMRG for large-chain real-time spin correlations.
- **KPZ superdiffusion and low-$T$ crossover:** Ljubotina, Žnidarič, and Prosen, *PRL* **122**, 210602 (2019) (`arXiv:1903.01329`) demonstrated $z = 3/2$ KPZ two-point scaling at infinite temperature; Dupont, Sherman, and Moore, *PRL* **127**, 107201 (2021) (`arXiv:2104.13393`) mapped the TLL-to-KPZ spatiotemporal crossover at low temperatures using large-scale MPS; Scheie et al., *Nature Physics* **17**, 578 (2021) (`doi:10.1038/s41567-021-01191-6`) reported $z = 3/2$ neutron-scattering evidence in $\mathrm{KCuF}_3$; De Nardis, Gopalakrishnan, and Vasseur, *PRL* **131**, 197102 (2023) (`doi:10.1103/PhysRevLett.131.197102`) formulated two-field nonlinear fluctuating hydrodynamics at $T = \infty$; Takeuchi et al., *PRL* (2025) (`arXiv:2406.07150`) established partial yet definite KPZ two-point emergence at $T = \infty$ while distinguishing non-KPZ higher cumulants.

**What this submission adds (and does not add):** This submission does not compete with or extend the asymptotic large-$L$ MPS results of `arXiv:2104.13393`, and it does **not** claim the ballistic wraparound mechanism (already explained by Fabricius, Löw, and Stolze, `arXiv:cond-mat/9611077`, Sec. IV) as new. Its contribution is strictly the new audited, zero-bug, lossless 1,024-trace complex dynamical dataset at $L = 16$ and $L = 18$ ($\beta = 2, 4, 6, 8$, $t = 0\text{–}48$, machine-precision Chebyshev propagation verified against independent ED), its bootstrap error bars (for $W_{zz}$, $e$, $S(\pi,0)$, parity-averaged $v_{\mathrm{eff}}(k_1)$ and $\gamma_{k_1}$, and $L = 16$ vs $L = 18$ divergence $z$-scores including the $r = 0, t = 8, 9$ check), and the pure-stdlib-verified archive (`verify.py` now replays the exact sum rules, canonical-weight bias, KMS detailed balance, parity-averaged $k_1$ velocity/damping fits with bootstrap SEs, and divergence $z$-scores directly from the raw shards).
