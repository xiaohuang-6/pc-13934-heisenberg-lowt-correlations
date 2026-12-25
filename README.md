# PC-13934: Finite-Size Dynamical Spin Correlations & Crossover Benchmark

**Problem:** `PC-013934` — *Low-temperature spatial scaling of spin correlations in the isotropic Heisenberg chain* (`condensed_matter`, open research frontier).

**Scope (honest partial result):** This repository packages a **verified, lossless finite-size canonical-typicality benchmark and crossover-boundary audit** for the periodic spin-$1/2$ isotropic antiferromagnetic Heisenberg chain $H = \sum_{i=0}^{L-1} \mathbf{S}_i \cdot \mathbf{S}_{i+1}$ ($J = 1$, zero field). It bundles all 8 complete raw shards ($L \in \{16, 18\}$, $\beta \in \{2, 4, 6, 8\}$, $\Delta t = 1$, $t = 0, \dots, 48$, 128 independent random-phase traces per shard = 1,024 traces / 50,176 trace-time rows) and the audited solver `data/solve.cpp.gz` (**zero bugs found**). It does **not** resolve the asymptotic hydrodynamic scaling profile $f_{\mathrm{KPZ}}(u)$ as $L, t \to \infty$ (`resolves_asymptotic_kpz = false`).

## Key Findings

1. **Solver audit (zero bugs):** Line-by-line audit of `data/solve.cpp.gz` confirms the exact periodic $J=1$ Heisenberg Hamiltonian (binary32 weights exact for all $L \le 18$), spectral radius bound $R = 0.75L$, and Chebyshev Jacobi–Anger propagation with tail bounds $\le 1.0 \times 10^{-23}$ (imaginary time) and $\le 1.3 \times 10^{-19}$ (real time). Build-time checks against independent `scipy.linalg.eigh` sector ED agree to $\max|\Delta C| = 3.58 \times 10^{-15}$ ($L = 8$, full trace, $\beta = 2, 4, 6, 8$) and $\le 3.51 \times 10^{-15}$ ($L = 10, 12$, 8 basis states, $\beta = 4, t = 0\text{–}3$).
2. **All 8 shards verified lossless:** Zero NaN/Inf, `128` unique seeds per shard, Chebyshev norm drift $\le 1.15 \times 10^{-13}$, per-trace conserved-sum drift $\le 1.91 \times 10^{-11}$, ensemble $W_{zz}$ drift $\le 1.05 \times 10^{-12}$, $N_{\mathrm{eff}} \in [87.2, 127.3]$, $C(0,0) = 1/4$, and $\max|\operatorname{Im} C(j,0)| \le 1.2 \times 10^{-18}$.
3. **Exact identities, reweighting bias, KMS, and TLL velocity:**
   - Exact rational (`fractions.Fraction`) operator verification of Hermiticity, $SU(2)$ invariance, and the short-time lattice $f$-sum rule $\left.\frac{d}{dt}\operatorname{Im} C(j,t)\right|_{t=0} = C(1,0)(2\delta_{j,0}-\delta_{j,1}-\delta_{j,-1})$ on $L = 4, 6$.
   - Omitting `exp(log_weight)` canonical reweighting biases $W_{zz}$ high by $+28.3\%$ ($L=16, \beta=8$) and $+35.6\%$ ($L=18, \beta=8$) due to negative correlation (`r = -0.14` to `-0.40`) between $\log w$ and $(S_{\mathrm{tot}}^z)^2$.
   - Hann-windowed $S(\pi, -\omega)/S(\pi, \omega)$ reproduces the KMS ratio $e^{\beta\omega}$ within $1.2\%$–$16.4\%$ across all 8 shards.
   - Ballistic TLL fits at $k_1 = 2\pi / L$ ($t \in [0, 6]$) yield $v_{\mathrm{eff}} = 1.044 \to 1.515 \to 1.503 \to 1.550$ ($L = 18$, $\beta = 2 \to 8$), approaching exact spinon velocity $v = \pi / 2 \approx 1.5708$, with damping falling from $\gamma = 0.077$ to $0.013$.
4. **Sharp wraparound boundary (no-go for $L \le 18$ KPZ):** Spinon wraparound arrives at $t_{\mathrm{wrap}} = L/\pi \approx 5.09$ ($L=16$) and $5.73$ ($L=18$). Comparing parity-averaged $\operatorname{Re} C(r,t)$ over $r \in \{0, \dots, 5\}$ shows $L = 16$ vs $L = 18$ diverging to $8.03\sigma\text{–}26.69\sigma$ at $t = 8$ and $11.49\sigma\text{–}38.52\sigma$ at $t = 10$ (already $5.08\sigma$ at $t = 5$ and $10.16\sigma$ at $t = 6$ for $\beta = 8$). Throughout $t \le 5$, $|\operatorname{Im}\bar{C}|/|\operatorname{Re}\bar{C}| \ge 0.294$ (raw $\ge 0.642$), and late-time revivals ($t \ge 12$) reach $1.69\, W_{zz}$. Wrap-free evolution requires $L > \pi t$ ($L \ge 76$ for $t = 24$, $L \ge 315$ for $t = 100$).

| Shard | $L$ | $\beta$ | $N_{\mathrm{eff}}$ | $W_{zz}$ | Unw. bias | $e = 3C(1,0)$ | $\xi_{\cosh}$ | $v_{\mathrm{eff}}(k_1)$ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 16 | 2 | 126.9 | $0.07149 \pm 0.00177$ | $+0.78\%$ | $-0.34026 \pm 0.00157$ | $1.307 \pm 0.010$ | $1.051$ |
| 1 | 16 | 4 | 115.4 | $0.03545 \pm 0.00242$ | $+5.64\%$ | $-0.41616 \pm 0.00144$ | $2.252 \pm 0.035$ | $1.421$ |
| 2 | 16 | 6 | 91.1 | $0.01728 \pm 0.00184$ | $+28.40\%$ | $-0.43408 \pm 0.00111$ | $2.972 \pm 0.080$ | $1.394$ |
| 3 | 16 | 8 | 90.0 | $0.01172 \pm 0.00123$ | $+28.28\%$ | $-0.44044 \pm 0.00079$ | $3.561 \pm 0.117$ | $1.602$ |
| 4 | 18 | 2 | 127.3 | $0.07060 \pm 0.00139$ | $+0.30\%$ | $-0.34334 \pm 0.00119$ | $1.293 \pm 0.010$ | $1.044$ |
| 5 | 18 | 4 | 118.0 | $0.03649 \pm 0.00244$ | $+3.39\%$ | $-0.41959 \pm 0.00123$ | $2.207 \pm 0.037$ | $1.515$ |
| 6 | 18 | 6 | 101.4 | $0.02074 \pm 0.00191$ | $+10.31\%$ | $-0.43339 \pm 0.00106$ | $3.103 \pm 0.072$ | $1.503$ |
| 7 | 18 | 8 | 87.2 | $0.01278 \pm 0.00136$ | $+35.56\%$ | $-0.43988 \pm 0.00067$ | $3.750 \pm 0.116$ | $1.550$ |

## Verification

Run the deterministic pure-stdlib checker (Python 3.7+, zero external packages):

```sh
sh verify.sh
sh verify.sh | diff -u check_output.txt -
```

It validates SHA-256 digests of all 9 files in `data/`, audits `solve.cpp.gz` markers and Bessel tail bounds, verifies exact `Fraction` operator identities on $L = 4, 6$, runs independent pure-stdlib Jacobi ED ($L = 4, 6$) and Chebyshev propagation ($L = 6$), recomputes observables, KMS ratios, deterministic bootstrap SEs, and $L = 16$ vs $L = 18$ divergence $z$-scores directly from all 1,024 raw traces, and passes 8 fail-closed tamper tests perturbing real observables and couplings.

## Files

| File | Description |
|---|---|
| `README.md` | Overview, key numbers, replay command, and manifest |
| `proof.md` | Full solver audit, exact identities, physics analysis, no-go bounds, and literature context |
| `summary.json` | Structured machine-readable results across all 8 shards and divergence table |
| `log.md` | Chronological audit and verification log |
| `manifest.json` | Top-level SHA-256 manifest of repository files |
| `verify.py` | Pure-stdlib verification script (ED, Chebyshev, raw archive audit, 8 tamper tests) |
| `verify.sh` | Single-threaded deterministic wrapper |
| `check_output.txt` | Recorded byte-exact output of `sh verify.sh` |
| `data/results_0.json.gz` .. `results_7.json.gz` | All 8 verbatim raw shards (`gzip -9`, `mtime=0`, 11.20 MB total) |
| `data/solve.cpp.gz` | Verbatim archived C++ solver (`gzip -9`, `mtime=0`, zero bugs found) |
| `data/manifest.json` | SHA-256 digests and shard metadata for `data/` |

## License

Original text and data are offered under CC BY 4.0 and original code under Apache-2.0. External works cited in `proof.md` remain subject to their own terms.
