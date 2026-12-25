# PC-13934: Finite-Size Dynamical Spin Correlations & Crossover Benchmark

**Problem:** `PC-013934` — *Low-temperature spatial scaling of spin correlations in the isotropic Heisenberg chain* (`condensed_matter`, open research frontier).

**Scope (honest partial result):** This repository packages a **verified, lossless finite-size canonical-typicality benchmark and error-bar archive** for the periodic spin-$1/2$ isotropic antiferromagnetic Heisenberg chain $H = \sum_{i=0}^{L-1} \mathbf{S}_i \cdot \mathbf{S}_{i+1}$ ($J = 1$, zero field). It bundles all 8 complete raw shards ($L \in \{16, 18\}$, $\beta \in \{2, 4, 6, 8\}$, $\Delta t = 1$, $t = 0, \dots, 48$, 128 independent random-phase traces per shard = 1,024 traces / 50,176 trace-time rows) and the audited solver `data/solve.cpp.gz` (**zero bugs found**). The finite-size wraparound mechanism itself is already known from Fabricius, Löw, and Stolze (*Phys. Rev. B* **55**, 5833 (1997), `arXiv:cond-mat/9611077`, Section IV); the contribution here is limited to the new $L = 16$ and $L = 18$ complex correlation data, their bootstrap error bars, and the verified archive. It does **not** resolve the asymptotic hydrodynamic scaling profile $f_{\mathrm{KPZ}}(u)$ as $L, t \to \infty$ (`resolves_asymptotic_kpz = false`).

## Key Findings

1. **Solver audit (zero bugs):** Line-by-line audit of `data/solve.cpp.gz` confirms the exact periodic $J=1$ Heisenberg Hamiltonian (binary32 weights exact for all $L \le 18$), spectral radius bound $R = 0.75L$, and Chebyshev Jacobi–Anger propagation with tail bounds $\le 1.0 \times 10^{-23}$ (imaginary time) and $\le 1.3 \times 10^{-19}$ (real time). Build-time checks against independent `scipy.linalg.eigh` sector ED agree to $\max|\Delta C| = 3.58 \times 10^{-15}$ ($L = 8$, full trace, $\beta = 2, 4, 6, 8$) and $\le 3.51 \times 10^{-15}$ ($L = 10, 12$, 8 basis states, $\beta = 4, t = 0\text{–}3$).
2. **All 8 shards verified lossless:** Zero NaN/Inf, `128` unique seeds per shard, Chebyshev norm drift $\le 1.15 \times 10^{-13}$, per-trace conserved-sum drift $\le 1.91 \times 10^{-11}$, ensemble $W_{zz}$ drift $\le 1.05 \times 10^{-12}$, $N_{\mathrm{eff}} \in [87.2, 127.3]$, $C(0,0) = 1/4$, and $\max|\operatorname{Im} C(j,0)| \le 1.2 \times 10^{-18}$.
3. **Exact identities, reweighting bias, KMS, and TLL velocity:**
   - Exact rational (`fractions.Fraction`) operator verification of Hermiticity, $SU(2)$ invariance, and the short-time lattice $f$-sum rule $\left.\frac{d}{dt}\operatorname{Im} C(j,t)\right|_{t=0} = C(1,0)(2\delta_{j,0}-\delta_{j,1}-\delta_{j,-1})$ on $L = 4, 6$.
   - Omitting `exp(log_weight)` canonical reweighting biases $W_{zz}$ high by $+28.3\%$ ($L=16, \beta=8$) and $+35.6\%$ ($L=18, \beta=8$) due to negative correlation (`r = -0.14` to `-0.40`) between $\log w$ and $(S_{\mathrm{tot}}^z)^2$.
   - Hann-windowed $S(\pi, -\omega)/S(\pi, \omega)$ reproduces the KMS ratio $e^{\beta\omega}$ within $1.2\%$–$16.4\%$ across all 8 shards.
   - Parity-averaged ballistic TLL fits to $S_{\mathrm{par}}(k_1, t) = \sum_j \operatorname{Re} C(j, t) \cos(k_1 j)$ at $k_1 = 2\pi / L$ ($t \in [0, 6]$, replayed in `verify.py` with 500-draw ratio bootstrap SEs; strictly invariant under flipping the Fourier sign) yield $v_{\mathrm{eff}} = 1.040 \pm 0.010 \to 1.410 \pm 0.030 \to 1.479 \pm 0.026 \to 1.552 \pm 0.014$ ($L = 18$, $\beta = 2 \to 8$), approaching exact spinon velocity $v = \pi / 2 \approx 1.5708$, with damping falling from $\gamma = 0.0762 \pm 0.0039$ to $0.0127 \pm 0.0012$. (Raw non-parity-averaged transforms depend on the Fourier sign; e.g., at $L = 18, \beta = 4$, $e^{+ik_1 j}$ gives `1.307` and $e^{-ik_1 j}$ gives `1.515`.)
4. **Known wraparound boundary quantified at $L = 16, 18$ (no-go for KPZ):** As already explained by Fabricius, Löw, and Stolze (`arXiv:cond-mat/9611077`, Sec. IV) for XXZ rings up to $N = 16$, finite-size deviations in $C(r, t)$ arise from ballistic propagation "the wrong way round" over distance $L - r$, giving onset $t_{\mathrm{wrap}}(L, r) \approx (L - r)/v$ with $v = \pi / 2$ (for $L = 16$: $\approx 7.00$ at $r = 5$ up to $\approx 10.19$ at $r = 0$), while $t_{\mathrm{antipode}} = L / \pi \approx 5.09$ ($L = 16$) and $5.73$ ($L = 18$) marks where counter-propagating fronts meet at the antipode $L / 2$. Consistently, our $r \le 5$ comparison reflects wrong-way-round arrival across separations rather than $t = L/\pi$ uniformly: at $r = 0$, $L = 16$ and $L = 18$ still agree within errors at $t = 8$ for all four temperatures ($|z| \le 0.72$) before jumping to $4.48\sigma\text{–}38.82\sigma$ at $t = 9$; over $r \in \{0, \dots, 5\}$, max $|z|$ reaches $8.03\sigma\text{–}26.69\sigma$ at $t = 8$ and $11.49\sigma\text{–}38.52\sigma$ at $t = 10$ (with $\beta = 8$ already $5.08\sigma$ at $t = 5, r = 4$ and $10.16\sigma$ at $t = 6, r = 5$). Throughout $t \le 5$, $|\operatorname{Im}\bar{C}|/|\operatorname{Re}\bar{C}| \ge 0.294$ (raw $\ge 0.642$), and late-time revivals ($t \ge 12$) reach $1.69\, W_{zz}$. Avoiding wraparound at fixed separation $r$ requires roughly $L > v t + r$ with $v = \pi / 2$ (at $r = 0$: $L \ge 38$ for $t = 24$, $L \ge 158$ for $t = 100$); the stricter full-ring (antipode-free) condition is $L > \pi t$ ($L \ge 76$ for $t = 24$, $L \ge 315$ for $t = 100$).

| Shard | $L$ | $\beta$ | $N_{\mathrm{eff}}$ | $W_{zz}$ | Unw. bias | $e = 3C(1,0)$ | $\xi_{\cosh}$ | $v_{\mathrm{eff,par}}(k_1)$ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 16 | 2 | 126.9 | $0.07149 \pm 0.00177$ | $+0.78\%$ | $-0.34026 \pm 0.00157$ | $1.307 \pm 0.010$ | $1.057 \pm 0.014$ |
| 1 | 16 | 4 | 115.4 | $0.03545 \pm 0.00242$ | $+5.64\%$ | $-0.41616 \pm 0.00144$ | $2.252 \pm 0.035$ | $1.433 \pm 0.027$ |
| 2 | 16 | 6 | 91.1 | $0.01728 \pm 0.00184$ | $+28.40\%$ | $-0.43408 \pm 0.00111$ | $2.972 \pm 0.080$ | $1.488 \pm 0.017$ |
| 3 | 16 | 8 | 90.0 | $0.01172 \pm 0.00123$ | $+28.28\%$ | $-0.44044 \pm 0.00079$ | $3.561 \pm 0.117$ | $1.551 \pm 0.009$ |
| 4 | 18 | 2 | 127.3 | $0.07060 \pm 0.00139$ | $+0.30\%$ | $-0.34334 \pm 0.00119$ | $1.293 \pm 0.010$ | $1.040 \pm 0.010$ |
| 5 | 18 | 4 | 118.0 | $0.03649 \pm 0.00244$ | $+3.39\%$ | $-0.41959 \pm 0.00123$ | $2.207 \pm 0.037$ | $1.410 \pm 0.030$ |
| 6 | 18 | 6 | 101.4 | $0.02074 \pm 0.00191$ | $+10.31\%$ | $-0.43339 \pm 0.00106$ | $3.103 \pm 0.072$ | $1.479 \pm 0.026$ |
| 7 | 18 | 8 | 87.2 | $0.01278 \pm 0.00136$ | $+35.56\%$ | $-0.43988 \pm 0.00067$ | $3.750 \pm 0.116$ | $1.552 \pm 0.014$ |

## Verification

Run the deterministic pure-stdlib checker (Python 3.7+, zero external packages):

```sh
sh verify.sh
sh verify.sh | diff -u check_output.txt -
```

It validates SHA-256 digests of all 9 files in `data/`, audits `solve.cpp.gz` markers and Bessel tail bounds, verifies exact `Fraction` operator identities on $L = 4, 6$, runs independent pure-stdlib Jacobi ED ($L = 4, 6$) and Chebyshev propagation ($L = 6$), recomputes observables, KMS ratios, sign-invariant parity-averaged $k_1$ velocity/damping fits with bootstrap SEs, deterministic bootstrap SEs, and $L = 16$ vs $L = 18$ divergence $z$-scores (including the $r = 0, t = 8, 9$ check) directly from all 1,024 raw traces, and passes 8 fail-closed tamper tests perturbing real observables and couplings.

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
