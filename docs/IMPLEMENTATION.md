# Geometric utility implementation

The current method learns bounded continuous geometric utility with a masked Set Transformer, sets the retained count in each sweep using a frozen geometric policy, and allocates observations through utility-weighted spatial coverage. It preserves their acquired positions. CT supplies training targets and evaluation geometry.

| Component | Implementation | Settings |
|---|---|---|
| Continuous target and Set Transformer | `scripts/run_pfad_geometric_risk.py`, `src/pfad_tcsvt/models.py` | `configs/pfad/capped_geometric_risk.json` |
| Lower-limb nested training | `scripts/run_pfad_lower_limb_risk.py` | `configs/pfad/lower_limb_geometric_utility.json` |
| Spatial allocation | `scripts/run_pfad_posterior_coverage.py`, `scripts/pfad_posterior_coverage.cpp` | `configs/pfad/{capped,lower_limb}_posterior_coverage.json` |
| Single-case inference and mesh | `scripts/infer_geometric_utility.py` | supplied checkpoint and two policy files |

The final method key is `risk_set_transformer_capped_8_posterior_coverage`. The experiment configurations also retain their predefined compact and hard-target controls.

## Ultrasound candidates and feature inputs

All paired frames are processed. Released response masks are thresholded at intensity 127 and skeletonized in two dimensions. Sampling is over image columns: stride 8 with zero-based offset 0 for source support, and stride 32 with offset 4 for query candidates. Every skeleton pixel in a sampled column is included, so a column can contribute more than one depth. Calibrated pixel centres and tracking give the observed coordinates; confidence is the released intensity divided by 255.

Each other sweep contributes one eight-component descriptor: signed ray--plane displacement, nearest distance, median neighborhood distance, surface variation, linearity fraction, plane--ray cosine, source confidence and source--query ray cosine. A confidence/distance-weighted plane uses up to 32 neighbors, distance offset 0.5 mm, ray--plane cosine floor 0.15 and eigenvalue stabilizer $10^{-8}$ mm$^2$. Displacement is divided by 2 mm and clipped to $[-4,4]$; nearest and median distances are divided by 5 mm and clipped to $[0,8]$. The remaining five entries are clipped to $[0,1]$. Padding entries are masked in self-attention and pooling.

The 19 query-context entries are ordered as confidence; depth, column, and frame fractions; three case-centered coordinates; three beam-direction components; median plane displacement; displacement disagreement; agreement; two median support distances; source count; and a three-component anatomy code. The lower-limb anatomy order is foot, tibia and fibula; the Hip order is left femur, right femur and pelvis. Each checkpoint retains its trained order. Query coordinates are centered by their case-wise median and divided by the 10th--90th percentile span on each axis, floored at 1 mm, before clipping to $[-3,3]$. For image height $H$, width $W$, pixel spacing $s$, and record length $F$, the depth denominator is $\max(Hs,10^{-6} \mathrm{mm})$, the column-center denominator is $\max(W,1)$, and the zero-based frame-index denominator is $\max(F-1,1)$.

The median displacement and disagreement use a 2-mm divisor and are clipped to $[-4,4]$ and $[0,4]$, respectively. Agreement is $\operatorname{clip}_{[0,1]}(1-\eta_i/s_\eta)$ with $s_\eta=1$ mm. Both median support distances use a 5-mm divisor and clipping to $[0,8]$; source count is divided by five. Beam directions, confidence, and anatomy indicators require no additional scaling. These transforms apply only to student inputs. The current method preserves the observed positions and depths.

## Continuous target and encoder

For a training candidate $x$, the target is $L_B(x)=min(d_M(x),B)/B$, with $M$ the requested training CT surface and primary cap $B=8$ mm. The scalar model output is $u$ and its complementary selection utility is $q=1-u$. The masked Set Transformer uses two self-attention blocks with width 128 and four heads, then a learned pooling seed. The pooled vector is concatenated with the 19 query features and passed through widths $147\rightarrow128\rightarrow64\rightarrow1$, with dropout 0.08. The query features enter after pooling.

Optimization uses AdamW, learning rate $10^{-3}$, weight decay $10^{-4}$, batch size 8,192 and seed 17. Continuous and hard-target Set Transformers use 24 epochs. Compact controls use 12 epochs; their cap and loss comparisons share the encoder and budget. A case with $n_c$ candidates receives per-candidate weight $T/(C n_c)$ for $T$ training candidates and $C$ cases. Soft BCE is evaluated directly from logits. The 8-mm MSE, 2-mm cap, same-backbone 2-mm hard target and earlier multihead controls remain separate conditions.

## Nested policies and exact sweep allocation

Each complete specimen is an outer held-out unit. Lower-limb inner groups are sorted outer-training specimen positions modulo three. Hip inner prediction holds out each of the four outer-training specimens in turn. All three anatomies contribute equally to each inner specimen mean. Teacher distances and visible interfaces used by the criterion belong to those training specimens.

The geometric policy minimizes inner point Chamfer over utility thresholds 0.25/0.5/0.75, sweep retention floors 0.25/0.5/0.75/0.9, and fixed 90% retention. It admits observations above the chosen threshold, adding the highest remaining scores to reach the sweep floor. Ties remain included. The exact resulting count $k_r$ in each sweep is frozen for spatial allocation.

A 1-mm voxel partition gives centers $z_v$ and mean utilities $\bar q_v$. For radius $\rho$, define $h_{vi}=\max(0,1-\|z_v-x_i\|/\rho)$. With $V$ occupied voxels and total quota $K=\sum_r k_r$, selection maximizes

$$
F_q(S)=\frac{1}{V}\sum_v\bar q_v\max_{i\in S}h_{vi}
       +\frac{\lambda}{K}\sum_{i\in S}q_i,
\qquad |S\cap\mathcal Q_r|\leq k_r.
$$

Inner validation selects $\rho\in\{1,2,4\}$ mm and $\lambda\in\{0.25,1,4\}$, together with identity selection, using the geometric criterion. Uniform demand sets $\bar q_v=1$ while retaining the selected radius, coefficient and counts. SOR, plane ranking and random selection match the continuous model's per-sweep counts. The matched-allocation hard-target field also shares its radius and coefficient.

The coverage objective is nonnegative, monotone and submodular, and the sweep quotas form a partition matroid. Lazy feasible greedy uses the classical $1/2$ approximation guarantee described by [Mualem and Feldman, NeurIPS 2022, Section 5](https://proceedings.neurips.cc/paper_files/paper/2022/file/1227a7a80529ecfe033065b9fcc5a042-Paper-Conference.pdf). Teacher displacement and soft-loss regret enter the selection bound below.

## Utility interpretation and stability proof

For the soft BCE $-L_B\log u-(1-L_B)\log(1-u)$, conditional expectation makes its population minimizer $u(E)=E[L_B\mid E]$. Thus $q(E)=1-u(E)$ estimates expected bounded geometric utility $U_B=1-L_B$. MSE on $L_B$ has the same population minimizer; their finite-fit behavior is an empirical loss ablation. The 8-mm clipping range preserves near-cortex distance variation in the training target.

The conditional expectations here use the case-balanced sampling population: draw a specimen--anatomy case uniformly, then draw a candidate uniformly within that case. The implemented inverse-case-size weights produce this distribution. The student trains on $L_B$ and outputs $u$; soft BCE on $(L_B,u)$ is identically soft BCE on $(U_B,1-u)$.

Replacing $Y_i$ with bounded $U_{B,i}$ in the spatial objective preserves the conditional-expectation identity, the submodularity argument and the quota approximation. In particular, $B(1-q_i)=E[\min(d_M(x_i),B)\mid E]$ is the exact conditional clipped vertex risk. For a fixed triangle, the preceding geometry bound becomes
$E[\operatorname{mean}_{x\in T}\min(d_M(x),B)\mid E]\leq(B/3)\sum_{i=1}^3(1-q_i)+(1/6)\sum_{i<j}\|x_i-x_j\|$.
The extracted mesh averages triangles by area, whereas the selection confidence term averages retained observations; the two weightings are kept distinct.

For two compact CT surfaces $M,\widetilde M$ with Hausdorff distance at most $\delta$, the distance functions satisfy $|d_M(x)-d_{\widetilde M}(x)|\leq\delta$. Clipping is nonexpansive, so $|U_B(x;M)-U_B(x;\widetilde M)|\leq\min(1,\delta/B)$. This bounds label changes even when an observation crosses the old hard threshold. At fixed observable evidence and sampling population, conditional expectation preserves that bound for the two utility fields. It also covers a displaced training observation with $\|x-\widetilde x\|\leq\delta_x$ by replacing $\delta$ with $\delta+\delta_x$ in the pointwise label bound.

At fixed observed geometry, voxel partition and sweep quotas, if the learned field is within $\epsilon$ of the perturbed-teacher conditional utility, define $\eta=\min(1,\delta/B)$. The normalized objectives differ by at most $(1+\lambda)(\epsilon+\eta)$ for every set feasible under those common quotas. Inserting this bound on either side of the classical greedy inequality yields
$F_{q_M}(S_g)\geq\tfrac12\max_S F_{q_M}(S)-\tfrac32(1+\lambda)(\epsilon+\eta)$.
This bound propagates teacher displacement and estimation error into selection utility at fixed observed geometry, voxel partition and sweep quotas.

An average-error version connects the same result directly to the soft-loss surrogate. Condition on all CT-free acquisition evidence, including observed geometry, response confidence and requested anatomy, with the model fixed. Fix the occupied voxel partition and feasible sweep quotas. Let $p_i=q_i^{\widetilde M}$ be this full-evidence conditional utility of the displaced teacher, $\widehat q_i$ the estimated field and $N$ the candidate count. The conditional excess soft BCE is
$R_G=N^{-1}\sum_i \operatorname{KL}(\operatorname{Ber}(p_i)\Vert\operatorname{Ber}(\widehat q_i))$.
This follows by subtracting the conditional entropy at the optimum from the conditional cross-entropy. The case-balanced training objective averages these per-case conditional losses under its stated population.

For a fixed predicted value $b$, Bernoulli divergence as a function of $a$ has second derivative $1/[a(1-a)]\geq4$, value zero and derivative zero at $a=b$. Hence $\operatorname{KL}(\operatorname{Ber}(a)\Vert\operatorname{Ber}(b))\geq2(a-b)^2$, including endpoint limits. With $e_i=|\widehat q_i-p_i|$, this gives $N^{-1}\sum_i e_i^2\leq R_G/2$.

The coverage error is at most $\sum_i a_i e_i$, with $a_i=1/(Vn_{v(i)})$. Cauchy--Schwarz gives
$\sum_i a_i e_i\leq\sqrt{\chi R_G/2}$,
where $\chi=N\sum_i a_i^2=NV^{-2}\sum_v n_v^{-1}$. The retained-utility error for any feasible $S$ is at most
$(\lambda/K)\sum_{i\in S}e_i\leq\lambda\sqrt{(N/K)R_G/2}$.
Teacher displacement adds at most $(1+\lambda)\eta$, with $\eta=\min(1,\delta/B)$. Thus every feasible set has objective error at most
$\Delta_G=(\sqrt{\chi}+\lambda\sqrt{N/K})\sqrt{R_G/2}+(1+\lambda)\eta$.
Applying the classical greedy bound before and after this uniform objective bound yields
$F_{q_M}(S_g)\geq\tfrac12\max_S F_{q_M}(S)-\tfrac32\Delta_G$.
The common count floor gives $K\geq fN$ and $N/K\leq1/f$. All oracle sets in this statement share the fixed learned quotas. The regret is defined relative to the full-evidence conditional utility field, including the information represented by the encoder.

### Spatial utility and clipped geometric risk

Fix the complete observed geometry, its cubic voxel partition of width $w>0$, positive coverage radius $\rho$, quotas and a full feasible set $S$ with $|S|=K$. The true conditional field $q_i^M=E[1-\min(d_M(x_i),B)/B\mid G]$ is $1/B$-Lipschitz on the observed points: the pointwise clipped utility has this property for every possible target surface, so conditioning on $G$ preserves it.

Let $i_v(S)$ be a closest selected point to voxel mean $z_v$, $d_v=\|x_{i_v}-z_v\|$, and $h_v=\max(0,1-d_v/\rho)$. Let $r_v=n_v^{-1}\sum_{j\in v}\|x_j-z_v\|$. Define the normalized conditional point-proximity risk

$D_G(S)=V^{-1}\sum_v(1-q_{i_v(S)}^M)+(\lambda/K)\sum_{i\in S}(1-q_i^M)$.

Its first term averages the expected clipped distance of points assigned to the occupied voxels; the second averages the retained vertices' expected clipped distance, weighted by $\lambda$. Both are divided by $B$. The assignments use observed geometry only.

For $h_v>0$, Lipschitz utility and the triangle inequality give

$q_{i_v}^M\geq\bar q_v^M-(d_v+r_v)/B$.

The same field is nonnegative. A convex combination of these two lower bounds, with weights $h_v$ and $1-h_v$, gives

$q_{i_v}^M\geq h_v\bar q_v^M-[\rho h_v(1-h_v)+h_vr_v]/B$.

At $h_v=0$ this reduces to $q_{i_v}^M\geq0$. Average the inequality over voxels, then add the exact retained-point identity. Thus

$D_G(S)\leq1+\lambda-F_{q^M}(S)+(BV)^{-1}\sum_v[\rho h_v(1-h_v)+h_vr_v]$.

Here $h_v(1-h_v)\leq1/4$. Each coordinate in a width-$w$ voxel has variance with denominator $n_v$ at most $w^2/4$. This follows from $(x-a)(b-x)\geq0$ for $b-a\leq w$, which yields $\operatorname{Var}(x)\leq(\mu-a)(b-\mu)\leq w^2/4$. Cauchy--Schwarz therefore gives $r_v\leq\sqrt{\sum_{j=1}^3\operatorname{Var}(x_j)}\leq\sqrt3w/2$. Consequently,

$D_G(S)\leq1+\lambda-F_{q^M}(S)+\rho/(4B)+\sqrt3w/(2B)$.

For the positive-radius greedy operator, inserting the earlier surrogate/teacher bound gives

$D_G(S_g)\leq1+\lambda-\tfrac12\max_{S\text{ feasible}}F_{q^M}(S)+\tfrac32\Delta_G+\rho/(4B)+\sqrt3w/(2B)$.

The feasible sets share the same frozen quotas. This is a conditional clipped point-risk statement for retained observations and voxel assignments. Surface Chamfer, reference completeness and area-weighted mesh accuracy retain their stated empirical definitions.

## Frozen inference

The continuous-utility model has a prediction-only command. It loads the completed outer-fold checkpoint and the already selected geometric policy, then reads the ultrasound feature archive. The spatial command uses the saved radius/coefficient policy and the ultrasound voxel graph. Existing predictions are reused.

```bash
python scripts/run_pfad_geometric_risk.py predict --config configs/pfad/capped_geometric_risk.json --specimen specimen00 --method risk_set_transformer_capped_8 --device cpu
python scripts/run_pfad_posterior_coverage.py prepare --config configs/pfad/capped_posterior_coverage.json --specimen specimen00
python scripts/run_pfad_posterior_coverage.py predict --config configs/pfad/capped_posterior_coverage.json --specimen specimen00 --method risk_set_transformer_capped_8
```

Omit `--specimen` to predict every configured outer fold and omit `--method` to predict every configured model. The same commands accept the corresponding lower-limb configurations. The subset arguments apply only to preparation/prediction; full-cohort training and evaluation remain fixed by their original configurations. CPU inference is supported for the learned selector. The spatial C++ helper runs directly on Linux or through the configured WSL distribution on Windows, and its executable may be an absolute path or a path relative to the project root. Raw Hip feature preparation remains available through `run_pfad_hip.py prepare`; its segmentation dependency is imported only when missing candidate caches require it.

The local code bundle contains `scripts/infer_geometric_utility.py`, five lightweight Hip checkpoints under `checkpoints/hip_utility`, and 14 lower-limb checkpoints under `checkpoints/lower_limb_utility`. A single feature archive, checkpoint and its two frozen policy files suffice for inference and optional acquisition-topology mesh export. The inference checkpoints contain the original trained state, method settings, specimen split and anatomy order; optimizer and RNG buffers remain in the scientific training checkpoints. The standalone inputs are the ultrasound feature archive, checkpoint and two policy files.

## Surface construction and geometric endpoints

Within each sweep, acquisition coordinates determine triangulation. Accepted triangles span at most one frame and 64 image columns, have longest edge at most 5 mm and area-vector norm above $10^{-8}$ mm$^2$. Sheets are merged as an open surface. Cleanup removes degenerate or duplicate triangles/vertices and non-manifold edges.

Surface evaluation samples 50,000 points with seed 260831. Source normal estimation uses 24 nearest neighbors and Hip uses 32. Accuracy is mean distance from sampled output to the target CT surface; completeness is mean distance from ray-visible first intersections to sampled output. Their equal mean is the surface Chamfer-L1 endpoint. HD95 takes the maximum directed 95th percentile. Precision and coverage use a 1-mm tolerance and yield F1 by harmonic mean. Normal consistency is absolute cosine with the closest CT face normal. Hip reference intersections are image-bounded and unoccluded by another bone. Saved lower-limb first-intersection references are reused at `paper_results/lower_limb/reference` in the code bundle.

## Official reconstruction and tracking conditions

UltraBoneUDF and FUNSR receive raw, earlier-ST and final continuous-utility inputs in both cohorts, with their original 30,000/15,000 iteration budgets. A final-utility input contains exactly the observations used by acquisition-topology reconstruction. RoCoSDF additionally uses the released axial/coronal Hip grouping, input-only normalization, two field fits and CSG refinement, each with 10,000 iterations. Raw and utility inputs retain acquired positions; the earlier lower-limb ST condition retains its prescribed shared bounded update. Each implicit surface is evaluated in full and with the recorded support conditions using a common 2-mm face-centroid gate. Changing support reuses the same fitted field. Adapters and their method-specific numerical fixes are in `run_ultraboneudf_downstream.py` and `run_rocosdf_adapter.py`; official networks, losses and optimization budgets remain as configured.

Frozen tracking sensitivity uses independent per-sweep errors at 0.5 degree/mm, 1 degree/mm and 2 degrees/mm, with three paired realizations. Source and query rays share a rigid transform about the original query centroid. Depth and image confidence, model states, policies and clean quotas remain fixed; ultrasound neighborhoods are recomputed. Hard-target inference uses its own policy and, separately, the continuous method's exact quota/radius/coefficient. SOR also matches those quotas. Evaluation retains the original unperturbed reference interfaces. Implementation: `scripts/run_pfad_utility_tracking.py`.

## Cohort aggregation and saved results

The study uses 42 lower-limb cases from 14 released specimen groups and all 15 Hip cases from five specimens. Results average realizations within anatomy where applicable, then the three anatomies equally within each specimen. Cohorts retain separate tables and statistics. Paired effects use the 14 or five specimen means, exact two-sided sign flips and specimen-bootstrap intervals; source uses 100,000 fixed-seed draws and Hip exhaustive five-specimen resampling. Holm adjustment uses separate cohort/endpoint families for selectors, official reconstruction, fixed-fit support and tracking. The tracking family contains nine changed-pose contrasts and the clean matched-allocation hard comparison.

Measurements for the main comparisons and ablations are under `paper_results/{hip,lower_limb}`. The figures and paired-table commands in [REPRODUCIBILITY.md](REPRODUCIBILITY.md#figures-and-tables-from-saved-results) format those saved values directly. Checkpoints, frozen policies, case results and masks accompany the inference method.

Frozen RoCoSDF component controls read the axial, coronal and unrefined CSG-maximum fields from the same completed final-utility fits. They evaluate each field on all 15 Hip cases, both directly and with the common 2-mm utility support gate. Each directional field uses its corresponding released acquisition group. The final refined output remains the official pipeline result. Complete component measurements join the Hip official comparison family; saved distance and coverage resamples are reused.

## Earlier factorized and risk controls

The earlier PFAD and multihead Set Transformer use anatomy, surface and joint soft targets with temperatures 1 mm and 0.25 mm and hard tolerance 2 mm. Their inner F1 criterion, fixed retention and selected-score controls remain identified separately from the current point-Chamfer policy. The compact attentive encoder concatenates source/query embeddings before sweep attention; the current Set Transformer pools its self-attention representation before query concatenation.

### Legacy factorized student and optimization

The shared source encoder has linear widths $8\rightarrow32\rightarrow32$, and the query encoder has widths $19\rightarrow32$. The fusion network has widths $83\rightarrow96\rightarrow48\rightarrow3$. Layer normalization follows the first linear layer of each encoder and the first fusion layer; GELU follows the hidden layers. Dropout of 0.08 is applied after the first fusion activation. Attention uses a bias-free linear map of the combined embeddings. The resulting student has 15,203 trainable parameters, with one model serving all three anatomies in each held-out fold.

Optimization used AdamW for 12 epochs, batches of 8,192 queries, learning rate $10^{-3}$, and weight decay $10^{-4}$. The PyTorch implementation used initialization seed 17 for the primary model. For a training set with $T$ queries and $C$ specimen--anatomy cases, the base weight of a query from a case containing $n_c$ queries was $T/(Cn_c)$. For each head, pooled hard-positive prevalence $\pi_h$ was clipped to $[10^{-3},1-10^{-3}]$. Positive and negative class factors were $0.5/\pi_h$ and $0.5/(1-\pi_h)$, respectively. Their products with the base weights were normalized to unit mean over the training set for each head. The loss was evaluated directly from logits for numerical stability.

### Legacy coordinate update

The original factorized implementation used a minimum count $n_{\min}=3$, with ties retained. Its geometric update used a 2-mm bound and coefficient $\beta=0.25$, giving a maximum displacement of 0.5 mm. The original lower-limb PFAD/ST controls retain that measured update; the current continuous-utility method and new controls keep acquired coordinates.

### Development conditions retained

The `cross_sweep_consensus*` conditions use independent source-sweep averaging or pooled-neighbor averaging, with a separate fixed-count condition. They did not improve the previous cohort surface Chamfer; their predictions, policies, meshes and first results remain available. Binary-risk, class-balanced binary-risk, distance-survival and broad conditional-mean candidates remain in `geometric_risk_distillation` and `geometric_risk_nested_policy`. The weighted binary control inverts its class-weight probability transform before applying an absolute threshold. The capped-target and spatial studies retain the measured controls, including cases where hard targets, uniform demand or the compact encoder give lower CD.

Recent acoustic/shape-prior approaches remain in the related work: UltrON learns an attenuation-aware B-mode field; UltraNBA addresses acoustic pose refinement; UBone3D targets full anatomical completion with a CT-trained prior and physics proxy. Their task and output geometry differ from the selected-open-surface endpoint.
