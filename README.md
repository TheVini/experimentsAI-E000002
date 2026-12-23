# E000002 — Walsh-Hadamard transform layers vs dense layers on CIFAR-10

<!-- BEGIN:index-row (copied from the index of the experimentsAI project) -->
This repository is one experiment of the [experimentsAI](https://github.com/TheVini/experimentsAI-core-public) project; its entry in the project index:

| Field | Value |
|---|---|
| Experiment | E000002 |
| Techniques | Walsh-Hadamard transform layer, structured matrices, parameter-matched low-rank baseline |
| References | [1], [2], [3], [4], [5], [6], [7], [8] |
| Pros / cons | + WHT head: 39x fewer head parameters, 88.71% vs 89.65% test accuracy; Far better than a parameter-matched rank-2 head (+9.7 pp) / − About -0.9 pp vs dense, inconclusive against the 1 pp margin; No measured speed-up (WHT applied as a fixed matmul) |
| Potential benefits | 32-39x fewer head parameters (about 27% of all network parameters) for under 1 pp accuracy; multiplier-light layers for edge inference |
| Processing time | 01:09:25 |
| Conclusion | WHT head loses 0.9 pp vs dense with 39x fewer head parameters (inconclusive vs 1 pp margin) and beats rank-2 low-rank by 9.7 pp |
| Concluded on | 2026-12-19 |
| Fields that may benefit | efficient inference, edge devices |
| Relevance at conclusion | 2.23 |
| Relevance at last commit | 2.30 |
| DOI (Zenodo) | [10.5281/zenodo.25572911](https://doi.org/10.5281/zenodo.25572911) (all versions); v1.0.0: [10.5281/zenodo.25572912](https://doi.org/10.5281/zenodo.25572912) |
| Hugging Face dataset | [Vigomba/experimentsAI-E000002](https://huggingface.co/datasets/Vigomba/experimentsAI-E000002) |
<!-- END:index-row -->

Author: Vinicius Gomes de Barros ([ORCID 0009-0008-5124-9603](https://orcid.org/0009-0008-5124-9603), [LinkedIn](https://www.linkedin.com/in/vinicius-g-9364885a/)).

Browse all published experiments on the Hugging Face Space: [Vigomba/experimentsAI](https://huggingface.co/spaces/Vigomba/experimentsAI).

Status: **concluded** · Concluded on: 2026-12-19 · ERS at conclusion: 2.23 · ERS at last commit: 2.30 · Total processing time: 1.2 h (all runs in `logs/runs.jsonl`, smoke tests included)

## 1. Intention and hypothesis

A Walsh-Hadamard transform (WHT) is a fixed orthogonal ±1 matrix that can be applied with n·log2(n) additions and no
multiplications. Layers of the form `D2·H·D1` (or `D3·H·D2·H·D1`, ACDC-style), with fixed H and learnable diagonals D,
have O(n) parameters instead of O(n²). Prior work uses WHT layers to replace 1×1 convolutions or attention output projections
(see References), and structured-matrix work (butterfly, Monarch) compares structured and dense layers at matched compute.
This experiment asks a narrow question under a strict protocol: **in an otherwise identical small CNN, how much CIFAR-10
accuracy is lost when the two 256-wide head layers are replaced by WHT layers with ~100× fewer head parameters, and is a
WHT layer better than a plain low-rank layer with the same parameter count?**

- **H1:** the mean test accuracy of the WHT-head network differs from that of the dense-head network by at least
  **1.0 percentage point** (minimum effect of interest, two-sided).
- **H0 (equivalence version):** |Δ| ≥ 1.0 pp is rejected only if TOST at α = 0.05 shows the true difference lies inside ±1.0 pp;
  otherwise the result is "inconclusive".
- **H2 (secondary, confirmatory in the same Holm family):** the same statement for `wht2` and for `lowrank` against `dense`.
- **Exploratory:** `wht2` vs `lowrank` (same parameter count) — reported with Welch p and d, not corrected.
- **Pre-registered on 2026-12-19**, by the git commit whose message starts with `E000002 pre-registration` on branch
  `exp/E000002-wht-layers`, before any tuning or final run. A 1-epoch speed smoke test may precede it; it is logged and counted
  in processing time, and its accuracy is not used.

## 2. Methodology

### 2.1 Data
CIFAR-10 (50 000 train / 10 000 test, torchvision download, checksum verified by torchvision). Per-channel normalization,
reflect-pad-4 random crop + horizontal flip. Tuning uses a fixed 45 000/5 000 split (permutation seed 12345); the test set is
used only by the final runs.

### 2.2 Models
Shared convolutional trunk (conv3×3 64-64-128-128 with BN/ReLU, pooling, global average pool → 128 features), then two head
layers of width 256 (each followed by BatchNorm and ReLU) and a linear classifier 256 → 10. Arms:

| Arm | Head layer (applied twice: 128 → 256, 256 → 256) | Weights per head layer |
|---|---|---|
| `dense` (baseline) | Linear | 32 768 and 65 536 |
| `wht` | `D2 · H · D1 · pad(x)`, H fixed orthonormal WHT | 2n = 512 (D1 acts on 128 padded inputs) |
| `wht2` | `D3 · H · D2 · H · D1 · pad(x)` (ACDC-style) | 3n = 768 |
| `lowrank` | Linear(d_in, 2) → Linear(2, d_out), rank 2 | 768 (layer 1), 1 024 (layer 2) ≈ wht2 |

**Matching.** This experiment matches **parameters** (`lowrank` to `wht2`), not operations: a dense head layer costs 2·d_in·d_out
operations, a WHT layer n·log2(n) additions + k·n multiplications (analytic count for a fast WHT; here H is applied as a fixed
256×256 matmul on GPU, so measured wall-clock does not reflect the fast algorithm and is reported only as secondary).
Trunk, classifier, schedule and epochs are identical across arms.

### 2.3 Parameters
AdamW, OneCycle schedule (15% warm-up), batch 256, bf16 autocast, channels-last. Tuned with the same space for all arms:
peak learning rate log-U[3e-4, 1e-2], weight decay log-U[1e-5, 1e-1], head-init multiplier log-U[0.1, 3]
(dense/low-rank weight std = multiplier/√fan_in; WHT diagonal std = multiplier). **Equal tuning budget:** 12 random-search
trials per arm, trial *i* uses the same sampled values in every arm (sampler seed 20261219), 15 epochs on the 45k/5k split,
one seed (1000), selection by validation accuracy. Final runs: 30 epochs. See `configs/search_space.yaml`.

### 2.4 Metrics
**Primary (one):** CIFAR-10 test accuracy (%) after the last epoch of the final run. **Secondary:** head parameter counts,
seconds per run, divergence count, tuning spread.

### 2.5 Procedure
Tune 4 arms (48 trials) → run each arm's best configuration with 10 seeds (0-9) on the full training set, test once at the end →
`scripts/analyze.py`. Diverged runs are scored at chance (10%) and counted; no run is discarded; all runs, including failures,
are in `logs/runs.jsonl`.

### 2.6 Statistics
Per arm: mean ± std over seeds and 95% t-interval. Each treatment arm vs `dense`: Welch two-sample t-test (two-sided), difference
with 95% CI, Cohen's d (pooled SD). **Confirmatory family = 3 comparisons** (`wht`, `wht2`, `lowrank` vs `dense`), Holm-corrected
at α = 0.05; TOST with margin ±1.0 pp for each. Fixed interpretation: Holm-significant and |Δ| ≥ 1 pp → difference; TOST significant →
equivalent; neither → inconclusive. Everything else is exploratory.

### 2.7 Reproduce
```bash
cd experiments/E000002-wht-layers
uv sync --frozen && bash scripts/reproduce.sh
```
Expected outputs: `results/summary.md`, `results/summary.json`, `results/accuracy.png`.

### 2.8 Environment
Windows 11 26H2 (build 26300.10253); WSL2 2.4.11.0, kernel 5.15.167.4-microsoft-standard-WSL2; Ubuntu 24.04.1 LTS; NVIDIA driver
621.01 (CUDA 13.5 supported); RTX 3060 12 GB; uv 0.14.0; Python 3.12; versions in `uv.lock` (torch 2.16.0). Not bit-deterministic.

## 3. Results

All numbers come from `scripts/analyze.py` (`results/summary.md`) following the pre-registered plan; nothing was changed after seeing results.
Test accuracy after the last epoch, 10 seeds per arm, best configuration per arm from 12 tuning trials.

### 3.1 Main result

| Arm | Head parameters (incl. BN) | n | Test acc. mean ± std (%) | 95% CI | Train s / run | Diverged | Tuning: best val / median val |
|---|---|---|---|---|---|---|---|
| dense | 99 840 | 10 | 89.65 ± 0.23 | [89.49, 89.81] | 67 | 0 | 88.20 / 84.73 |
| wht | 2 560 (39× fewer) | 10 | 88.71 ± 0.13 | [88.62, 88.80] | 67 | 0 | 85.96 / 83.27 |
| wht2 | 3 072 (32× fewer) | 10 | 88.79 ± 0.22 | [88.63, 88.95] | 68 | 0 | 86.44 / 83.42 |
| lowrank (rank 2) | 3 328 | 10 | 79.05 ± 0.98 | [78.35, 79.75] | 67 | 0 | 75.18 / 67.02 |

Difference vs `dense` (accuracy points; Welch two-sided; Holm over 3 comparisons; TOST margin ±1.0 pp):

| Arm | Δ (pp) | 95% CI | Cohen's d | p (raw) | p (Holm) | p (TOST) | Equivalent? |
|---|---|---|---|---|---|---|---|
| wht | −0.94 | [−1.11, −0.76] | −5.07 | 1.5e−8 | 3.1e−8 | 0.226 | no |
| wht2 | −0.86 | [−1.07, −0.65] | −3.83 | 9.3e−8 | 9.3e−8 | 0.087 | no |
| lowrank | −10.60 | [−11.30, −9.89] | −14.95 | 1.4e−11 | 4.3e−11 | 1.000 | no |

**Verdict under the pre-registered rules.**
- `lowrank`: a clear difference (−10.6 pp).
- `wht` and `wht2`: the loss is statistically certain (Holm p < 1e−7) but its point estimate (−0.94 and −0.86 pp) is just inside the 1.0 pp minimum effect, and TOST does not show equivalence (p = 0.23 and 0.09). Neither rule fires, so both are **inconclusive** against the ±1.0 pp margin. The 95% CI of `wht` ([−1.11, −0.76]) straddles the margin, and that of `wht2` ([−1.07, −0.65]) barely does.
- Practical reading (not a pre-registered verdict): about 0.9 pp of accuracy is traded for 32-39× fewer head parameters (the head is ≈28% of all network parameters).

### 3.2 Exploratory comparisons (no multiplicity correction)
- `wht2` vs `lowrank` (similar parameter count): +9.74 pp (95% CI [9.03, 10.44], d = 13.8, Welch p = 3.6e−11). `wht` vs `lowrank`: +9.66 pp. A fixed WHT with learnable diagonals is far better than a rank-2 learnable factorization at the same parameter budget.
- `wht2` vs `wht`: +0.08 pp (95% CI [−0.10, 0.25], p = 0.35): the second transform adds nothing detectable.
- Seconds per run are the same in all arms (67-68 s) because H is applied as a fixed 256×256 matmul; this experiment says nothing about the speed of a true fast WHT.

### 3.3 Negative and unexpected findings
- The rank-2 low-rank baseline collapsed (79%, tuning median 67%): parameter-matched low rank is a weak baseline here, so beating it is not strong evidence for WHT layers by itself; the comparison with `dense` is the informative one.
- Tuned configurations of `dense`, `wht` and `wht2` coincide because the same shared trial draw won for all three (shared sampler); `lowrank` selected a different trial.
- No run diverged in any arm.

### 3.4 Threats to validity
1. One dataset, one architecture, 30 epochs; the head is small relative to the trunk, so the dense head's capacity is probably not the bottleneck, which favours WHT here. Results may not transfer to wider layers or to models where the dense layers dominate.
2. The equivalence margin (±1.0 pp) was fixed in advance; the outcome sits right at the margin, so the verdict "inconclusive" is sensitive to it.
3. 12 tuning trials per arm with one seed; WHT diagonals use the same learning-rate and weight-decay space as dense weights, which may not be optimal for them (a separate search could change the gap).
4. The WHT is implemented as a fixed matmul; operation savings are analytic, not measured; no hardware speed claims.
5. Rank-2 is one point on a low-rank curve, chosen only to match parameters.
6. Not bit-deterministic; single machine.

### 3.5 Findings registered
- **F-004 (inconclusive vs margin):** WHT head (D2·H·D1) vs dense head, CIFAR-10, 39× fewer head parameters: Δ = −0.94 pp (95% CI [−1.11, −0.76], n = 10 seeds per arm, d = −5.07, Holm p = 3e−8, TOST at ±1.0 pp p = 0.23).
- **F-005 (inconclusive vs margin):** ACDC-style WHT head (D3·H·D2·H·D1) vs dense: Δ = −0.86 pp (95% CI [−1.07, −0.65], d = −3.83, Holm p = 9e−8, TOST p = 0.087).
- **F-006 (exploratory):** WHT head vs parameter-matched rank-2 low-rank head: +9.74 pp (95% CI [9.03, 10.44], d = 13.8, n = 10 per arm).

## 4. Paper draft

**Abstract.** Fixed Walsh-Hadamard transforms with learnable diagonal scalings give dense-layer-like mixing with O(n) parameters and O(n log n) additions. We replace the two 256-wide hidden layers of a small CIFAR-10 CNN by such layers and compare them with the dense head and with a parameter-matched rank-2 head, under equal tuning budget (12 random-search trials per arm) and 10 seeds, with pre-registered Welch tests, Holm correction and TOST. WHT heads with 32-39× fewer head parameters lose 0.86-0.94 pp of test accuracy (89.65% → 88.71-88.79%) — statistically reliable but just inside the pre-registered 1 pp margin, and not shown to be equivalent. A parameter-matched rank-2 head loses 10.6 pp, so structure rather than parameter count explains the result.

**Introduction.** Structured linear maps (butterfly, Monarch, ACDC-style cascades, Hadamard stacks) are proposed to reduce parameters and compute of dense layers; WHT layers have been used in place of 1×1 convolutions and attention projections [1–3]. Reports usually compare against a single tuned dense baseline on a few benchmarks; we provide a fully specified, equal-tuning, multi-seed comparison in a small setting.

**Related work.** FWHT with smooth thresholding for 1×1 convolutions and block WHT layers [1, 2]; fixed WHT replacing the attention output projection [3]; Monarch and butterfly factorizations [4, 6]; structured matrices at matched compute [5]; Hadamard/cosine fixed transform stacks [7].

**Methods / Results.** See sections 2 and 3.

**Discussion.** The cost is small but not negligible: about 0.9 pp, close to what hyperparameter noise between tuned dense variants can produce in this setting. Because the trunk does most of the work, the head probably contains much redundancy, which makes this a favourable case. The pre-registered margin leaves the verdict inconclusive; a wider margin (e.g. 1.5 pp) would have declared equivalence, a narrower one a difference, and we do not claim either.

**Conclusion.** In this setting a fixed-WHT head keeps ≈99% of the dense head's accuracy with ~3% of its parameters, and is far better than a parameter-matched low-rank head. Next steps: wider layers, transformer MLP blocks, and a true fast-WHT kernel for wall-clock measurements.

## 5. Relevance score

Both dates: 2026-12-19. ERS = **2.23** (N 1.0, E 3.5, R 2.5, TRL 3 → T 1.25, A 2, C 3).

| Criterion | Score | Justification |
|---|---|---|
| N novelty | 1.0 | WHT layers, ACDC/butterfly/Monarch structured layers and WHT replacements in CNNs and attention are published [1–7]; this is a known method on a known dataset with a stricter comparison protocol. Search: 3 web queries, abstract-level reading only. |
| E evidence | 3.5 | 10 seeds, \|d\| ≥ 3.8, Holm p < 1e−7, but a single dataset/architecture and the main claim is inconclusive against the pre-registered margin. |
| R reproducibility | 2.5 | Code, pinned `uv.lock`, logs and one-command script; not yet run from a fresh clone, not bit-deterministic. |
| T readiness | TRL 3 (T = 1.25) | Experimental proof of concept in the laboratory. |
| A applicability | 2 | 32-39× fewer head parameters (≈27% of all network parameters) for −0.9 pp: a trade-off rather than a pure gain; no measured speed-up. |
| C timeliness | 3 | Active: structured/Hadamard layers continue to appear (e.g. a 2026 WHT-attention preprint) but are not central at major venues. |

Search queries: "Walsh-Hadamard transform layer replace dense fully connected layer neural network parameter efficiency"; "Fast Walsh-Hadamard transform smooth-thresholding binary layers deep neural networks"; "structured matrices butterfly Monarch Hadamard replace dense layers accuracy parameter-matched comparison".

## 6. References

Ordered from most to least relevant. Seen as search results (titles and abstracts), not read in full.

1. H. Pan, D. Badawi, A. E. Cetin, *Fast Walsh-Hadamard Transform and Smooth-Thresholding Based Binary Layers in Deep Neural Networks*, CVPRW 2021, arXiv:2104.07085 — closest prior work: WHT layers replacing 1×1 convolutions (MobileNet-V2, CIFAR-10).
2. *Block Walsh-Hadamard Transform Based Binary Layers in Deep Neural Networks*, arXiv:2201.02711 — block and 2D WHT layers.
3. Fixed WHT replacing the attention output projection (2026 preprint), arXiv:2603.08343 — same idea in transformers.
4. T. Dao et al., *Monarch: Expressive Structured Matrices for Efficient and Accurate Training*, arXiv:2204.00595.
5. *Compute Better Spent: Replacing Dense Layers with Structured Matrices*, ICML 2024, arXiv:2406.06248 — structured layers at matched compute; notes learning rates must be re-tuned for structured layers.
6. T. Dao et al., *Learning Fast Algorithms for Linear Transforms Using Butterfly Factorizations*, arXiv:1903.05895.
7. Alizadeh et al., 2016: stacks of fixed Hadamard/cosine transforms with trainable diagonals replacing dense layers (found via search snippet; bibliographic details not verified).
8. A. Krizhevsky, *Learning Multiple Layers of Features from Tiny Images*, 2009 — CIFAR-10.
