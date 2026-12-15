---
title: Adversarially Cohered Research Spike Spec — MTT / Effective-Resistance & Sparse Far-Field Electrostatics
description: Falsifiable Stage 0A/1/2 specification testing effective-resistance graph sparsification, neutral-group/control-variate Neyman sampling, and FDT-consistent thermostat/DPD compensation for sparse far-field electrostatics in Prolix, hardened against spectral collapse, diagonal-cancellation blowup, FDT violation, and O(N^2) sampling walls.
status: active
date: '261210'
confidence: high
sources: 'references/notes/mtt_theory.md; src/prolix/physics/mtt_logdet.py; src/prolix/physics/efa_coulomb.py; .praxia/docs/research/261210_acemd-engine-audit.md; oracle adversarial review (261210)'
---

# Adversarially Cohered Spike Spec: MTT / Effective-Resistance & Sparse Far-Field Electrostatics

## 1. Scientific Question & Target Regimes

Can sparse stochastic sampling of far-field electrostatic interactions ($O(N \cdot k)$ edges/step, $k \in \{8, 16, 32, 64\}$) coupled with online variance tracking and thermostat noise compensation match exact far-field electrostatics in **dynamics, equipartition, and free energies** across Prolix workloads where periodic 3D FFTs are weak or awkward?

- **Primary target regimes:** Non-periodic droplets/vacuum-to-solvated (`S3`), heterogeneous/ragged batches, implicit/dielectric/polarizable screening, and sparse/allosteric electrostatic networks.
- **Explicit non-goal:** Beating Prolix's CUDA FFI SPME (`~40–60 µs/step` on DHFR) on dense fixed orthorhombic periodic boxes unless Stage 2 proves an actual sub-quadratic wall-clock crossover. Periodic water/ion boxes (`S1`, `S2`) serve first as controlled statistical-mechanics **falsification tests** where exact Ewald/PME oracles exist.

---

## 2. Adversarial Review Resolution Log (v0 → v1)

An adversarial review (`oracle`, 261210) identified **six fatal flaws** in the v0 draft. Each is fixed explicitly below before any experiment runs:

| # | Flaw Exposed in v0 | Exact Quantitative Evidence | Resolution in v1 Spec |
|---|---|---|---|
| **F1** | **Spectral Collapse + $q_i \to 0$ Budget Theft** | On dense 3D $1/r$ graphs, $d_i = \Theta(N^{2/3})$ and $\lambda_2(I - D^{-1/2}WD^{-1/2}) = \Theta(1) \implies R_{\text{eff}}(i,j) = (1/d_i + 1/d_j)(1 + O(N^{-2/3}))$. Weight $W_{ij}=K_{\text{far}}$ collapses to $p_{ij} \propto K_{\text{far}}$; charge-weight $W_{ij}=|q_i q_j|K_{\text{far}}$ gives $p_{ij} \propto (\|q_i\|+\|q_j\|)K_{\text{far}}$ so near-neutral atoms ($q_i=\epsilon$) steal $\sim k$ edges from $\text{Na}^+/\text{Ca}^{2+}$. | Added collapse gate **G0.1** and dumbbell positive control **P1**. Variants (5a/5b) remain only as falsification probes alongside surviving neutral-group/control-variate Neyman & RBE/RBMD candidates. |
| **F2** | **Wrong Operator, Cauchy–Schwarz Ceiling, & Spanning-Tree Anti-Cancellation** | (a) Laplacian diagonal cancellation amplifies energy error by $q^\top L q / \|U_{\text{far}}\| = \Theta(N^{2/3})$. (b) $K_{\text{far}}(r)$ peaks at $r=0$ while force $f_{\text{far}}(r)$ vanishes at $r=0$ and peaks at $r^* \approx 1.51/\alpha \approx 4.45\text{ Å}$ (making v0 Baseline 3 a strawman). (c) By Cauchy–Schwarz, independent edge variance is uniquely minimized by **Neyman force/heating-optimal** sampling $p_{ij} \propto \sqrt{m_i^{-1}+m_j^{-1}}\|q_i q_j\|\|f_{\text{far}}(r_{ij})\|$ with zero Laplacian solves. (d) Kirchhoff spanning-tree DPP negative correlation multiplies opposite-charge intra-water forces ($\mathbf{F}_{i,\text{O}}\cdot\mathbf{F}_{i,\text{H}}<0$), strictly *increasing* variance. | Replace v0 Baseline 3 with **Neyman force-magnitude & heating-optimal sampling** (**G0.2**). Require positive intra-molecule correlation (neutral-group sampling) instead of negatively correlated spanning trees. |
| **F3** | **700–1,900× Atom-Level Heating Blowup & $N^{2/3}$ Divergence** | At Prolix AKMA defaults ($\alpha=0.34\text{ Å}^{-1}$, $\Delta t=2\text{ fs}$, $\gamma=1\text{ ps}^{-1}$, $T=300\text{ K}$), TIP3P H thermostat noise ceiling is $\operatorname{Tr}(\Sigma_{\text{H,max}})=4.31\ (\text{kcal/(mol}\cdot\text{Å)})^2$. Even globally optimal Neyman atom sampling at $k=64$ gives lower bound $\ge 2,970$ ($N=192$) and $\ge 8,250$ ($N=512$), diverging as $\Omega(N^{2/3}/k)$. | Gate **G0.3** on $\Delta T_i = \frac{\Delta t\,\lambda_{\max}(\Sigma_{ii})}{2\gamma m_i k_B}$ ($\le 150\text{ K}$ hard kill; $<30\text{ K}$ FDT-safe without DPD) and **G0.4** on empirical scaling $\beta \le 0.25$. Focus candidates on **neutral-group / dipole-level** ($f_{\text{dip}}\sim 1/r^4$) and **control-variate residual** sampling + RBE/RBMD. |
| **F4** | **Diagonal Compensation Breaks FDT While Masking Behind Per-Species $T$** | (a) Newton's 3rd law ($\eta_j = -\eta_i$) produces $\Sigma_{ij} \neq 0$: in a 2-particle dimer with exact diagonal compensation, $T_{\text{COM}} = T - \frac{\Delta t s^2}{2\gamma m k_B}$ (cold) while $T_{\text{rel}} = T + \frac{\Delta t s^2}{2\gamma m k_B}$ (hot) and their mean reads $300\text{ K}$, corrupting ion-pair PMFs invisibly! (b) SETTLE annihilates O–H bond noise $\implies$ rotational cooling. (c) Anisotropic $\Sigma_{ii}$ splits $T_\parallel \neq T_\perp$. (d) EMA lag along reaction coordinates biases contact vs separated states; non-causal $\hat{\Sigma}_t$ leaks into step-$t$ kicks; $\max(\sigma_i^2,0)$ causes Jensen heating. | Enforce strictly causal $\hat{\Sigma}_{t-1}$, $0.0\%$ floor clipping (**G1.5**), Stage-1 5-step mechanistic ablation ladder including **pairwise DPD friction** $\gamma_{ij}$, and hidden-mode FDT checks (**G1.2–G1.4**: $T_{\text{COM}}$ vs $T_{\text{rel}}$, $T_{\text{trans}}$ vs $T_{\text{rot}}$, $T_\parallel$ vs $T_\perp$, $T_{\text{conf}}$, velocity kurtosis, umbrella PMF). |
| **F5** | **6× Variance-Estimator Algebra Bug + Missing Discrete BAOAB Factors** | Cov$(F^{(1)} - F^{(2)}) = 2\Sigma^{\text{half}} = 4\Sigma^{\text{full}}$ (not $2\Sigma^{\text{full}}$!), and $\|F^{(1)} - F^{(2)}\|^2$ sums 3 Cartesian axes. v0's $\frac{1}{2}\|F^{(1)} - F^{(2)}\|^2$ over-estimated per-axis force variance by **$6\times$**! | Use exact unbiased estimators: $\hat{\Sigma}_{ii}^{\text{full}} = \frac{1}{4}(F_i^{(1)}-F_i^{(2)})(F_i^{(1)}-F_i^{(2)})^\top$, scalar $\hat{\sigma}_{F,i}^2 = \frac{1}{12}\|F_i^{(1)}-F_i^{(2)}\|^2$, $\Delta T_i = \frac{\Delta t \operatorname{Tr}(\Sigma_{ii}^{\text{full}})}{6\gamma m_i k_B}$, and discrete BAOAB $\sigma_{\text{OU},i,\text{step}}^2 = m_i k_B T(1 - e^{-2\gamma\Delta t}) - \frac{1+3e^{-2\gamma\Delta t}}{4}\Delta t^2 \sigma_{F,i}^2$. |
| **F6** | **EFA Self-Defeat Paradox, Indefinite EFA, Signed $G_{\text{recip}}$, & $O(N^2)$ Sampling Wall** | `efa_coulomb.py` (`l=5`, `r_eval_max=8.0 Å`) is non-periodic, goes negative/indefinite past $8\text{ Å}$, and already gives zero-variance deterministic forces in 1 $O(ND)$ pass (whereas $J\times C$ JL/CG probes on `mtt_logdet.py` cost $500\text{–}3,000\times$ more). Meanwhile periodic $G_{\text{recip}}(\mathbf{r})$ is negative on ~half of pairs (non-PSD), and sampling $p_{ij}$ over $\binom{N}{2}$ pairs still costs $O(N^2)$. | Separate periodic $G_{\text{recip}}$ (for S1/S2) from non-periodic $\operatorname{erf}(\alpha r)/r$ (for S3). Stage 2 requires an explicit **$O(N\log N)$ / $O(N)$ edge sampler** AND wall-clock speedup over both SPME and single-pass deterministic EFA / Barnes–Hut treecode. |

---

## 3. Pinned Experimental Protocol & Anti-Loophole Locks

All experiments track under `bathos` (`.bth.toml` sidecars recording `baseline_parity` protocol fields and fractional margin burn; never raw `uv run python`).

- **Pinned Hamiltonian split:** $\alpha = 0.34\text{ Å}^{-1}$, $r_c = 9.0\text{ Å}$ (short-range $\operatorname{erfc}(\alpha r)/r$ exact and identical across every method; never adjust $\alpha$ to hide far-field errors; report exact short-range pair count alongside sparse edge budget $k$). Also check $\alpha = 0.28\text{ Å}^{-1}$ at $r_c = 10.0\text{ Å}$ if needed.
- **Pinned integrator / thermostat:** BAOAB with $\Delta t = 2.0\text{ fs}$ (HBonds + double/`fltflt` SETTLE, per `AGENTS.md`), plus unconstrained check at $\Delta t = 1.0\text{ fs}$. Pin $\gamma = 1.0\text{ ps}^{-1}$ (sensitivity checks at $0.5$ and $5.0\text{ ps}^{-1}$; never inflate $\gamma$ to suppress $\Delta T_i$).
- **Hold probabilities stop-gradient:** In dynamics, $\tilde{F}_i = -\nabla_i \tilde{E}$ uses $\text{stop\_gradient}(p_{ij})$ and fresh unbiased resampling each step (never differentiate through $p_{ij}$ or $R_{\text{eff}}$).
- **Strictly causal variance update:** Compensation at step $t$ uses $\hat{\Sigma}_{t-1}$ (EMA smoothed from prior steps' half-batch differences), never step $t$'s own half-batches.

---

## 4. Test Systems, Baselines & Synthetic Controls

### Test Systems
- **S1 (Periodic TIP3P water):**
  - Stage 0A: $N = 192$ ($64$ waters) plus $N$-scaling ladder $N \in \{128, 256, 512, 1024\}$ for **G0.4**. Target: exact periodic reciprocal Green's function $G_{\text{recip}}(\mathbf{r})$ (not minimum-image $\operatorname{erf}(\alpha r)/r$, which has a force discontinuity at $L/2$).
  - Stage 1: Minimum box $L \ge 20\text{–}24\text{ Å}$ ($N \ge 768\text{–}1,350$ atoms, so $L/2 > r_c$ and Yeh–Hummer finite-size errors match oracle), $\ge 1\text{–}2\text{ ns}$ for converged Kirkwood factor $g_K / \varepsilon$ and diffusion $D$.
- **S2 (Periodic TIP3P + $\text{Na}^+/\text{Cl}^-$ ion pair):**
  - Stage 0A: $N = 218$ ($72$ waters + 1 ion pair) + ion-solvation frames.
  - Stage 1: $L \ge 20\text{ Å}$ with **umbrella sampling** ($16$ windows $\times$ $100\text{ ps}$, $r_{\text{Na-Cl}} \in [2.4, 8.0]\text{ Å}$) to converge contact vs solvent-separated ion-pair PMF ($\Delta F_{\text{CIP}\to\text{SSIP}}$).
- **S3 (Confined non-periodic solvated polypeptide droplet):**
  - Poly-Ala $\alpha$-helix or `1VII` ($N \approx 300\text{–}512$ atoms) in an explicit TIP3P water droplet confined by a flat-bottom spherical wall ($R_{\text{wall}} = R_{\text{droplet}} + 2\text{ Å}$, $k_{\text{wall}} = 10\text{ kcal/(mol}\cdot\text{Å}^2)$) preventing evaporation. Target: exact free-space $\operatorname{erf}(\alpha r)/r$. Disaggregate metrics into **interior vs surface**, **charged vs neutral solute**, and **helix macro-dipole force/torque**.

### Mandatory Baselines (Stage 0A & Stage 1)
1. **Oracle:** Exact dense $G_{\text{recip}}(\mathbf{r})$ (S1/S2) or exact dense $\operatorname{erf}(\alpha r)/r$ (S3).
2. **Uniform random null.**
3. **Neyman force-magnitude & heating-optimal independent sampling** ($p_{ij}^{\text{Neyman}} \propto |q_i q_j||f_{\text{far}}(r_{ij})|$ and $\propto \sqrt{m_i^{-1}+m_j^{-1}}|q_i q_j||f_{\text{far}}(r_{ij})|$, both atom-level and neutral-group-level).
4. **Deterministic $O(Nk)$ baselines at matched FLOPs/edges:** Fennell–Gezelter Damped Shifted-Force (DSF) / Reaction Field (S1/S2); single-pass deterministic EFA-Lebedev (with $l$ matched to droplet diameter) and Barnes–Hut treecode (S3).
5. **Control-variate / stratified split:** Exact deterministic for $r < r_{\text{det}}$ (or multipole/coarse EFA mean field) + stochastic residual for $r \ge r_{\text{det}}$.
6. **Random Batch Ewald (RBE)** on periodic S1/S2; **Random Batch MD (RBMD)** on non-periodic S3.
7. **MTT / $R_{\text{eff}}$ variants:** (5a) $W_{ij} = K_{\text{far}}$, (5b) $W_{ij} = |q_i q_j| K_{\text{far}}$, (5c) dipole/neutral-group $R_{\text{eff}}$.
8. **Stage 1 Mechanistic Ablation Ladder:** (a) Exact NVT oracle $\to$ (b) Uncompensated stochastic NVT $\to$ (c) Oracle exact diagonal $\Sigma_{ii}(x)$ $\to$ (d) Oracle exact $3\times 3$ Cholesky $\Sigma_{ii}$ $\to$ (e) Online causal $\frac{1}{12}$ / $\frac{1}{4}$ compensation $\to$ (f) **Pairwise DPD friction** $\gamma_{ij}$ along sampled edges (exact FDT compensator).

### Required Synthetic Controls (Run Before Method Runs)
- **P1 ($R_{\text{eff}}$ Non-Collapse Positive Control):** Dumbbell system of two $N/2$ charge clusters separated by a $30\text{ Å}$ low-weight bridge; assert bridge edge leverage $> 5\times$ $(1/d_i + 1/d_j)$.
- **N1 (FDT Detector Instrument-Sensitivity Control):** 2-particle harmonic dimer / ion well with synthetic anti-correlated noise $\eta_1 = -\eta_2$ and exact diagonal compensation; assert Stage-1 diagnostics detect $T_{\text{rel}} - T_{\text{COM}} = \frac{\Delta t s^2}{\gamma m k_B}$ within $10\%$ and measure the PMF shift.
- **N2 (Scalar-$T_{\text{eff}}$ Negative Control):** Scalar global $T_{\text{eff}}$ fails $T_{\text{H}}$ vs $T_{\text{O}}/T_{\text{ion}}$ equipartition by $> 10\text{ K}$.
- **N3 (Variance-Estimator Calibration Control):** Inject known uncorrelated $\mathcal{N}(0, \sigma_0^2 I_3)$ force noise; verify corrected $\frac{1}{12}\|F^{(1)} - F^{(2)}\|^2$ recovers $\sigma_0^2$ to $< 2\%$ and discrete BAOAB gives $T_{\text{kin}} = T_{\text{conf}} = 300.0 \pm 1.0\text{ K}$.
- **N4 (Identity Control):** $p_{ij} = 1$ matches exact BAOAB oracle within sampling error.

---

## 5. Quantitative Go / Kill Gates

### Stage 0A — Static Falsification Screen (Pure JAX, $N=64\text{–}1024$)
ALL gates must pass for a candidate variant to advance to Stage 1:

| Gate | Metric | **KILL Threshold (Stop Variant)** |
|---|---|---|
| **G0.1 ($R_{\text{eff}}$ Non-Collapse)** | $\delta_{\text{collapse}} = \text{p90}_{i,j}\left|\frac{R_{\text{eff}}(i,j)}{1/d_i + 1/d_j} - 1\right|$ | **KILL $R_{\text{eff}}$** if $\delta_{\text{collapse}} < 0.15$ on S1–S3 (means $R_{\text{eff}}$ is just degree reciprocals; drop Laplacian solves). |
| **G0.2 (Beat Neyman)** | Worst-species $\max_i \Delta T_i$ AND solute/ion RMS force error ratio ($\text{MTT} / \text{Neyman}$) at matched $k \in \{8, 16, 32, 64\}$ | **KILL $R_{\text{eff}}$** if it fails to beat Neyman force/heating-optimal sampling by $\ge 20\%$. |
| **G0.3 (Thermostat Ceiling)** | $\max_i \Delta T_i = \frac{\Delta t\,\lambda_{\max}(\Sigma_{ii})}{2\gamma m_i k_B}$ at $k \le 64$, $\Delta t=2\text{ fs}, \gamma=1\text{ ps}^{-1}$ | **KILL** if $\max_i \Delta T_i > \mathbf{150\text{ K}}$ ($>50\%$ of thermostat budget). Require $< \mathbf{30\text{ K}}$ ($<10\%$) to proceed without pairwise DPD friction. |
| **G0.4 ($N$-Scaling)** | Exponent $\beta$ of $\max_i \Delta T_i \propto N^\beta$ over $N \in \{128, 256, 512, 1024\}$ at fixed $k$ | **KILL** if $\beta > 0.25$ (kills atom-level $\beta \approx 2/3$ divergence immediately). |
| **G0.5 (Beat Deterministic $O(Nk)$)** | Solute/ion RMS & max force error vs deterministic $k$-neighbor DSF/RF (S1/S2) or EFA-Lebedev/Barnes–Hut (S3) at equal edge/FLOP budget | **KILL** if stochastic scheme loses to zero-noise deterministic $O(Nk)$. |

### Stage 1 — FDT & Thermodynamic Fidelity Gates (Only for Stage-0A Survivors)

| Gate | Observable | **GO / KILL Threshold** |
|---|---|---|
| **G1.1 (Controls First)** | P1, N1, N2, N3, N4 | N1 catches analytical FDT split within $10\%$; N3 recovers $\sigma_0^2 < 2\%$ & $T = 300 \pm 1\text{ K}$. Fail-closed if controls fail. |
| **G1.2 (Hidden-Mode Equipartition)** | $T_{\text{ion}}, T_{\text{solute}}, T_{\text{O}}, T_{\text{H}}$, $T_{\text{trans,w}}, T_{\text{rot,w}}, T_{\text{COM}}, T_{\text{rel}}, T_\parallel, T_\perp, T_{\text{conf}}$ | All within **$300 \pm 2.5\text{ K}$**; $|T_{\text{rel}} - T_{\text{COM}}| < 3\text{ K}$; $|T_{\text{trans}} - T_{\text{rot}}| < 3\text{ K}$; $|T_\parallel - T_\perp| < 3\text{ K}$. |
| **G1.3 (Boltzmann Velocity Tails)** | Per-species excess kurtosis $\kappa_4$ & KS test | $\|\kappa_4\| < 0.10$ on all species. |
| **G1.4 (Structure & Free Energy)** | $g_{\text{OO}}, g_{\text{OH}}$ peaks; umbrella $\text{Na}^+/\text{Cl}^-$ PMF; diffusion $D$; $g_K$ | RDF peak error $< 2\%$; PMF error $< 0.25\text{ kcal/mol}$ over $r \in [2.6, 7.5]\text{ Å}$; $D$ within $\pm 5\%$ (matched $L$); $g_K$ within $\pm 10\%$. |
| **G1.5 (Zero Floor Clipping)** | Fraction of atom-steps with $\sigma_i^2 \le 0$ | **$0.0\%$** (strictly zero floor clipping). |

### Stage 2 — Sub-Quadratic Algorithmic Viability Gate (Prerequisite Before Kernel Work)
1. **Sub-quadratic sampler required:** Must specify an $O(N \log N)$ or $O(N)$ spatial/tree data structure to draw $O(Nk)$ edges (no $O(N^2)$ probability matrix construction, no $O(JN^2)$ $B^\top W^{1/2}$).
2. **Crossover gate:** Total amortized wall-clock cost per step (sampler update $/ M$ + sparse forces + half-batch variance check) MUST beat both Prolix SPME (periodic) and single-pass deterministic EFA-Lebedev / Barnes–Hut (non-periodic S3) at matched accuracy for $N \in [10^3, 5\times 10^4]$, else **KILL Stage 2**.

---

## 6. Explicit Pivot Paths Upon Falsification

If G0.1/G0.2 kills dense-kernel $R_{\text{eff}}$ as predicted:
1. **Sparse Far-Field MD Pivot:** Retain the Stage 0A/1 harness for **neutral-group / control-variate Neyman sampling + pairwise DPD friction**, or **RBE / RBMD**.
2. **True Low-Conductance MTT / $R_{\text{eff}}$ Pivot:** Redirect MTT / $R_{\text{eff}}$ (`mtt_logdet.py`) to genuinely sparse/heterogeneous-conductance graphs where $\lambda_2 \ll 1$ and $R_{\text{eff}}$ does *not* collapse: inhomogeneous dielectric boundaries, fluctuating-charge / QEq solves, and biomolecular electrostatic / allosteric residue networks (`idea-103`, TEV protease effective resistance).
