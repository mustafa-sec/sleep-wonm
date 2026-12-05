# WONM v2 theory

## Notation and scope

All norms are Euclidean or their induced matrix norms unless marked \(F\). For a fixed fitted update and basis, the response expectation is over a fresh evaluation input. Expected drift for random writes also averages over the write innovations. Routing and recall probabilities use the populations specified in each theorem. For linear responses use the second moment \(\Sigma=\mathbb E[xx^\top]\). A centered covariance can replace it for zero-mean inputs. For a nonzero mean \(\mu\), add the squared response to \(\mu\) to the centered-covariance contribution. The results apply to finite-dimensional blocks and explicit evaluation distributions. The companion tests combine finite numerical examples, exact counts and archive replays. Tolerances apply to individual floating-point comparisons. Symbols are local to each result. In particular \(K\) counts eligible slots in Lemma 1 and Theorem 4, possible bridges in Theorem 7, and subsequent windows in Theorem 9. The symbol \(H_m\) in Theorem 1 denotes a metric, \(H_s\) in Theorem 6 a scalar entropy, and \(H_{k,j,i}\) in Theorem 9 a matrix of block inputs. The minimum content-token margin in the routing theorems belongs to a generated probe. The Cycle 2 margin in Theorem 9 belongs to the consolidated model on the scored answer. All logarithms use base \(e\).

## Theorem 1. Cumulative drift under ridge protection

Let \(C_m=B_m A_m\), \(U_m=V_{\rm prot}^{(m)}\) have orthonormal columns, and \(H_m=U_m\mathrm{diag}(s_{mi})U_m^\top\) with \(s_{mi}>0\). Put \(P_m=I-U_m\mathrm{diag}(s_{mi}/(s_{mi}+\eta_m))U_m^\top\), where \(\eta_m\ge0\) has the same units as the metric eigenvalues \(s_{mi}\) (squared sketch singular values). Use only positive-eigenvalue columns in \(U_m\). A stored zero singular value has protection weight zero even at zero ridge. Thus \(P_m=I-U_m U_m^\top\) at zero ridge, including \(P_m=I\) for empty support. Ridge protection is a symmetric contraction. At positive ridge it is generally not idempotent. The \(s_{mi}\) must belong to the stated protected metric in the basis \(U_m\). The implementation keeps the background rows and fits the memory sketch after removing its background component. The resulting basis and weights define the protected metric. Multiplying two separately constructed hard projectors can give a different operator. For spans of \(e_1\) and \((e_1+e_2)/\sqrt{2}\) the joint complement is zero, while the two ordered products differ and both are nonzero. For a rounded runtime operator \(\widehat P_m\), (1) still holds for that fixed operator. To apply the ideal spectral bounds, add \(C_m(\widehat P_m-P_m)\) to the write error, together with any product rounding. Its operator norm before product rounding is at most \(\|C_m\|\|\widehat P_m-P_m\|\).

For a finite set of fitted writes, use the second moment of the evaluation input conditional on those writes (the marginal second moment suffices for independent evaluation inputs). For any such second moment \(\Sigma\) and set of cycles \(J\), write \(F_m=C_mP_m\Sigma^{1/2}\). Then
\[
 D_J(\Sigma)=\mathbb E\Big\|\sum_{m\in J} C_mP_m x\Big\|^2
 =\Big\|\sum_{m\in J}F_m\Big\|_F^2
 =\sum_{m\in J}\|F_m\|_F^2+2\sum_{\substack{m<n\\m,n\in J}}\langle F_m,F_n\rangle_F
 \le \Big(\sum_{m\in J}\|F_m\|_F\Big)^2
 \le |J|\sum_{m\in J}\|F_m\|_F^2.
\tag{1}
\]
For one cycle this is the exact squared first-order response, with no remainder for fixed block input. For a moving input \(x_m\), the difference from the frozen-input sum is \(\sum_{m\in J} C_mP_m(x_m-x)\). Its root mean square norm is at most \(\sum_{m\in J}\|C_mP_m\|(\mathbb E\|x_m-x\|^2)^{1/2}\) by the \(L^2\) triangle inequality. Full-network change also includes propagation through the rest of the network.

For the spectral split \(\Sigma=\Sigma_{\le k}+\Sigma_{>k}\), let \(Q\) project onto the top \(k\) eigenvectors, with \(1\le k\le\mathrm{rank}\Sigma\). At a repeated eigenvalue fix any such spectral subspace and measure its coverage. A zero second moment gives zero response in (1) directly. Define \(\alpha_m=\|P_mQ\|\), \(E_k=\mathrm{tr}\Sigma_{\le k}\) and \(T_k=\mathrm{tr}\Sigma_{>k}\). Then
\[
 \|F_m\|_F^2\le \|C_m\|^2(\alpha_m^2 E_k+T_k).
\tag{2}
\]
A sharper cumulative split is
\[
 D_J(\Sigma)\le E_k\Big(\sum_{m\in J}\|C_m\|\alpha_m\Big)^2+
 T_k\Big(\sum_{m\in J}\|C_m\|\Big)^2.
\tag{3}
\]
Let \(\Pi_m=U_m U_m^\top\). If \(\mathrm{range}(Q)\subseteq\mathrm{range}(\Pi_m)\) and every protected eigenvector overlapping \(Q\) has \(s_{mi}\ge\lambda_k(\Sigma)\), then \(\alpha_m\le \eta_m/(\lambda_k+\eta_m)\). For a common ridge, (3) gives \((\sum_m\|C_m\|)^2[E_k\eta^2/(\lambda_k+\eta)^2+T_k]\). In particular this applies when the top background eigenspace reduces \(H_m\) and the restricted eigenvalues have that floor. For an arbitrary protected span with projector \(\Pi_m\) and minimum retained eigenvalue \(s_{m,\min}\), the safe alternative is
\[
 \alpha_m^2\le r_m^2+(1-r_m^2)\|(I-\Pi_m)Q\|^2,\qquad
 r_m=\eta_m/(s_{m,\min}+\eta_m).
\tag{4}
\]
If every protected span contains the initial background span \(\mathrm{range}(\Pi_{\rm bg})\), distance to the larger span can only decrease. Hence \(\|(I-\Pi_m)Q\|\le\|(I-\Pi_{\rm bg})Q\|\) in (4). The eigenvalue factor still uses the current metric. Use \(\alpha_m=1\) as an upper bound for an empty protected span. Background drift uses \(J=\{1,\ldots,M\}\) and \(\Sigma_{\rm bg}\). Memory \(j\) uses \(J=\{j+1,\ldots,M\}\) and the evaluation second moment \(\Sigma_j\), measured against the post-cycle-\(j\) state. Apply (2) through (4) with the memory spectrum and memory coverage at each later cycle. An all-cycle sum on memory \(j\) also includes pre-protection writes, whose response is given by (1) without a memory ridge guarantee.

**Proof.** Expanding the quadratic gives the trace identity in (1), then Hilbert-space triangle and scalar Cauchy-Schwarz. The two spectral components have orthogonal right supports, so their squared responses add even for the cumulative map. On each support use \(\|DX\|_F\le\|D\|\|X\|_F\). The tail uses \(\|P_m\|\le1\). The eigenvalues on protected directions are \(\eta_m/(s_{mi}+\eta_m)\), and the complement has eigenvalue one. For (4), orthogonally split \(P_mQv\) into protected and complementary parts for unit \(v\), and bound the protected squared norm by \(r_m^2\|\Pi_m Qv\|^2\). This proves the stated bounds. Aligned identical updates attain the quadratic cycle growth in (1). A rank-one covariance on a least protected retained direction attains the ridge factor. For \(\Sigma=\mathrm{diag}(4,1)\), protect only the first eigenvector and take \(C_m=(0,1)\). This rank-one response on the unprotected tail costs exactly \(T_1=1\), saturating its unit coefficient in (2). Orthogonality between responses removes cross terms, but projection within each cycle does not imply that orthogonality.

**Lemma 1 (Invariant per-cycle Wake occupancy).** Fix a pool of \(K>0\) eligible slots during a window of at most \(W\) items, starting with no occupied slots. If each item claims at most \(b\) distinct slots, the union of the first \(t\) claim sets has size at most \(\min(K,bt)\). Dividing by \(K\) gives the occupied fraction \(f_{\rm occ}(t)\le\min(1,bt/K)\). Resetting the active counters starts the same induction at zero each cycle. Thus \(Wb<K\) suffices to maintain strict headroom. Equality can fill every slot. Apply the argument to each pool separately for fixed layer quotas. Allocation success on every item requires a separate guarantee. Total auxiliary storage is bounded in stream length only if other mutable state, including bases and prompt histories, is capped. Uniform cumulative retention requires extra conditions, e.g. summability of the two terms in (3) before squaring. A fixed-rank sketch cannot cover arbitrarily many independent directions, and fixed finite-precision weights cannot retain arbitrarily many independent arbitrary bits with perfect retrieval. In the current orthogonal implementation, use the effective ridge and measure coverage on the evaluation second moment independently of the dream sketch.

**Units of the archived background diagnostic.** In one Sleep event let \(D_j\) be the projected FP32 update used for the merge at projection \(j\), \(d_j\) its input width, and \(R_j\) its row-oriented background sketch in the same input coordinates. The field `bg_proj_energy_ratio` reports the dimensionless RMS response amplitude
\[
 r_{\rm bg}=\sqrt{\frac{\sum_j\|D_j R_j^\top\|_F^2}
 {\sum_j\|D_j\|_F^2\,\|R_j\|_F^2/d_j}} .
\]
The denominator is the expected squared response for uniformly rotated input directions of each update at fixed Frobenius norm. Indeed the rotation average of \(D_j^\top D_j\) is \(\|D_j\|_F^2 I/d_j\). Thus the square of the unrounded \(r_{\rm bg}\) is the exact relative squared response for a denominator above the implementation floor. For example, amplitude \(0.001\) means \(10^{-6}\) times the isotropic reference energy. The implementation sums over nonempty sketches with \(\|D_j\|_F^2>10^{-18}\), returns zero by convention for a denominator at most \(10^{-18}\), and rounds the ratio to six decimals. The diagnostic measures responses on the stored sketch before merge rounding. Equation (1) measures the squared response on a specified evaluation distribution.

## Proposition 1. Drift-limited horizon for an adjacent-KL budget

Fix an integer \(M\ge1\), a law \(\mu\) of evaluation prefixes and checkpoints \(0,\ldots,M\) at the same phase of successive cycles. Write \(p_m(\cdot\mid x)\) for the checkpoint distribution and \(K_{ij}=\mathbb E_{x\sim\mu}\mathrm{KL}(p_i(\cdot\mid x)\Vert p_j(\cdot\mid x))\). Suppose each **whole checkpoint transition** satisfies \(K_{m-1,m}\le\epsilon_m\). A Sleep-only measurement covers just that Sleep. Let \(R_c(m)\in[0,1]\) be recall of cohort \(c\) at checkpoint \(m\ge c\). For equally sized cohorts, assume acquisition \(R_c(c)\ge R_{\rm wake}>0\) and retention \(R_c(m)\ge q R_c(m-1)\) for \(m>c\), with \(q=1-\delta_R\in[0,1]\). Then
\[
 K_{\rm path}(M):=\sum_{m=1}^M K_{m-1,m}\le\sum_{m=1}^M\epsilon_m,\qquad
 \bar R(M):=\frac1M\sum_{c=1}^M R_c(M)\ge
 \frac{R_{\rm wake}}M\sum_{h=0}^{M-1}q^h .
\]
For \(q<1\) the sum is \((1-q^M)/(1-q)\). For \(q=1\) it is \(M\). Summing the step bounds gives the path budget. A uniform allowance \(\epsilon_m=\epsilon\) gives \(K_{\rm path}(M)\le M\epsilon\). Iterating the retention inequality from acquisition gives the bound on mean recall. Equality is possible when the individual inequalities are tight. Retention alone places no positive lower bound on acquisition.

For a path budget \(B\) and required mean recall \(R_{\min}\), every integer \(M\ge1\) satisfying \(\sum_{m=1}^M\epsilon_m\le B\) and \(R_{\rm wake}\sum_{h=0}^{M-1}q^h/M\ge R_{\min}\) certifies \(MW\) presented items for cycle width \(W\). If clean Wake allocations are also required, impose the allocation assumptions of Theorem 4 and \(Wk\le K\) for a single pool, or \(Wk_j\le K_j\) in each fixed-quota pool. Equality allows a final full allocation. Strict headroom requires \(Wk<K\) in the single-pool worst case. These integer tests apply at zero allowances. If every \(\epsilon_m=0\), any \(M\) meets even \(B=0\). If \(\delta_R=0\), any \(M\) meets a recall target at or below \(R_{\rm wake}\). Both constraints must hold for the same \(M\). For example, if \(R_{\min}=(1-\epsilon_R)R_{\rm wake}\), Bernoulli's inequality \(q^h\ge1-h\delta_R\) gives the simpler sufficient conditions \(M\epsilon\le B\) and \((M-1)\delta_R/2\le\epsilon_R\). For uniform positive costs \(\epsilon,\delta_R\), \(B\ge0\) and \(0\le\epsilon_R\le1\), the largest window count certified by these two simpler tests is
\[
 M_{\rm cert}=\min\!\left(\left\lfloor B/\epsilon\right\rfloor,\
 1+\left\lfloor 2\epsilon_R/\delta_R\right\rfloor\right).
\]
Zero means that these tests certify no positive window. A zero cost removes its corresponding upper limit under the same nonnegative tolerances. The geometric recall test above can certify more windows. An upper limit on achievable stream length would require a converse.

For a top-token plus other-mass diagnostic at one prefix, let \(O\) be the pooled tail and \(\bar p,\bar q\) the two distributions coarsened by the same partition. Grouping the terms in full KL gives
\[
 {\rm KL}(p\Vert q)={\rm KL}(\bar p\Vert\bar q)+p(O){\rm KL}(p(\cdot\mid O)\Vert q(\cdot\mid O)).
\]
For finite logits omit the correction when the tail is empty. Swapping two unequal tail masses leaves coarsened KL zero with positive full KL. A path budget for coarsened observations therefore certifies that diagnostic alone unless the omitted terms are bounded. The endpoint identity below uses full softmax logits on one fixed vocabulary.

**Bernoulli counterexample.** Take one prefix and \(p_m=\mathrm{Bernoulli}(1/2+m\delta)\) with \(0<M\delta\le1/4\). For means \(s,t\in[1/2,3/4]\), binary KL is \(f(s)-f(t)-f'(t)(s-t)\), where \(f(s)=s\log s+(1-s)\log(1-s)\). Since \(4\le f''(s)=1/[s(1-s)]\le16/3\) on \([1/2,3/4]\), Taylor's integral formula gives
\[
 2M\delta^2\le K_{\rm path}(M)\le (8/3)M\delta^2,\qquad
 K_{0M}=-\tfrac12\log(1-4M^2\delta^2)\ge 2M^2\delta^2 .
\]
The same curvature upper bound applied to the endpoint gives \(K_{0M}\le(8/3)M^2\delta^2\). In particular, choosing \(\delta=1/(4M)\) holds the endpoint at \(\tfrac12\log(4/3)\) while the adjacent sum is at most \(1/(6M)\). Their ratio \(K_{0M}/K_{\rm path}(M)\) is at least \(3M/4\).

**Exact endpoint criterion for softmax logits.** Let \(A(z)=\log\sum_i e^{z_i}\), \(p_m=\nabla A(z_m)\), and \(u_m=z_m-z_{m-1}\) at each prefix. Assume the displayed expectations are finite. The Bregman formula for forward KL is \(A(z_j)-A(z_i)-p_i^\top(z_j-z_i)\). Subtract its adjacent sum from its endpoint value. The partition terms cancel exactly, giving
\[
 K_{0M}-K_{\rm path}(M)
 =\sum_m\mathbb E_\mu[(p_{m-1}-p_0)^\top u_m]
 =\sum_{j<m}\mathbb E_\mu[u_m^\top H_j u_j],\qquad
 H_j=\int_0^1\nabla^2 A(z_{j-1}+t u_j)\,dt .
\]
The last equality follows by integrating the gradient along each earlier step. A zero total cross term is necessary and sufficient for endpoint KL to equal the path sum. Pairwise orthogonality in these **step-integrated Hessians**, \(\mathbb E_\mu[u_m^\top H_j u_j]=0\) for every \(j<m\), suffices for a fixed fitted trajectory. For random runs, an alternative is \(\mathbb E[u_m(X)\mid X,\mathcal F_{m-1}]=0\) for a fresh fixed-law prefix \(X\) and the training history through checkpoint \(m-1\). The previous probabilities are measurable given this history and \(X\), so the cross terms vanish **in expectation over runs**. Consequently \(\mathbb E K_{0M}=\sum_m\mathbb E K_{m-1,m}\le M\epsilon\) under a uniform expected step bound. A uniform positive lower bound on the expected steps also gives linear lower growth. These are conditions on actual checkpoint logits. Slot resets, a small sketch RMS, or a linear fit of base-to-checkpoint KL do not establish vanishing of the cross term.

## Theorem 2. Fixed feature access and joint feature adaptation

Write \(g=W_gx,\ u=W_ux,\ \phi(x)=s(g)\odot u,\ s(t)=t\sigma(t)\), and \(h=W_d\phi(x)\). Let \(Q_S\) be the coordinate projector onto Wake support \(S\), and \(D=DQ_S\) be a down-map edit. For a frozen input and frozen feature map,
\[
 \|\delta h(x)\|=\|DQ_S\phi(x)\|\le \|D\|\|Q_S\phi(x)\|.
\tag{5}
\]
For nonzero \(\phi\), the overlap is \(\sup_{\|v\|=1,v\in{\rm range}(Q_S)}|\langle v,\phi/\|\phi\|\rangle|=\|Q_S\phi\|/\|\phi\|\), with zero for empty support. Low cosine alone needs a feature norm and edit norm bound. Exact zero restricted activation gives exact invariance. The bound is tight by choosing a rank-one edit along the restricted query direction. More generally, two inputs with identical restricted features receive identical Wake corrections. Any two desired corrections separated by \(d\) therefore have maximum approximation error at least \(d/2\).

Suppose logits at a fixed prefix are given by an \(L\)-Lipschitz downstream map of this block output, all side inputs held fixed. The softmax log-partition \(a\) has Hessian \(\mathrm{diag}(p)-pp^\top\). Its quadratic form on a unit vector is the variance of its coordinates under \(p\), at most one fourth of the squared coordinate range, hence at most \(1/2\). The variance bound follows by comparing to the squared error around the midpoint of that range. Taylor's integral formula gives
\[
 {\rm KL}(p_0\|p_1)\le \tfrac14\|\delta z\|^2,\qquad
 \mathbb E_{\rm bg}{\rm KL}(p_0\|p_1)\le
 \tfrac14 L^2\|D\|^2\mathrm{tr}(Q_S\mathbb E_{\rm bg}[\phi\phi^\top]).
\tag{6}
\]
Indeed the KL equals \(a(z+\delta z)-a(z)-\nabla a(z)^\top\delta z\). The local constant is sharp for two equally likely classes perturbed in opposite directions. A common additive logit shift gives exactly zero KL. The sequence KL chain rule sums these prefix KLs under base-generated histories with the same stopping convention, including termination for variable length. A finite cap suffices. For an unbounded stopping time use the nonnegative expected sum over live prefixes. Sparsity alone does not control feature energy or downstream sensitivity.

For a desired answer token \(c\), suppose a competitor leads it by \(g_c=z_b-z_c>0\). A switch to \(c\) requires \(g_c\le\sqrt{2}L\|D\|\|Q_S\phi\|\), by Cauchy-Schwarz on the logit difference. For a fixed target string under greedy decoding, one blocked required prefix suffices to rule out exact generation. These statements apply to direct composition and coding only when the evaluation target has such a blocked prefix. A correct base answer or a sufficiently small margin gap need not exhibit a Wake bottleneck.

For joint edits \(G,U,D\), set \(a_x=Gx,\ b_x=Ux,\ f=s(g)\). The exact feature difference and its linear term are
\[
 \delta\phi=(s(g+a_x)-f)\odot u+s(g+a_x)\odot b_x,\qquad
 t_\phi=(s'(g)\odot a_x)\odot u+ f\odot b_x.
\]
Let \(L_1,L_2\) bound \(|s'|,|s''|\) on the coordinate segments between \(g\) and \(g+a_x\). Scalar Taylor and the product norm inequality give
\[
 \|\delta\phi-t_\phi\|\le
 \tfrac12 L_2\|a_x\|_\infty^2\|u\|+
 L_1\|a_x\|_\infty\|b_x\|.
\tag{7}
\]
The exact joint output change is \(D\phi+(W_d+D)\delta\phi\). In particular, using \(\|s(g+a_x)-f\|_\infty\le L_1\|a_x\|_\infty\),
\[
 \|\delta h\|\le\|D\phi\|+(\|W_d\|+\|D\|)
 [L_1\|a_x\|_\infty\|u\|+
   (\|f\|_\infty+L_1\|a_x\|_\infty)\|b_x\|].
\tag{8}
\]
The linearized output is \(D\phi+W_dt_\phi\), with residual bounded by \(\|W_d\|\) times (7) plus \(\|D\|\|\delta\phi\|\). For right-projected edits, (1) to (4) bound the mean square of the three direct responses on their respective fixed inputs. If \(\|u\|,\|f\|_\infty,\|a_x\|_\infty,L_1\) have uniform bounds on background inputs, (8) and the \(L^2\) triangle inequality bound the joint root mean square drift by the sum of the three response root mean squares times the corresponding coefficients in (8). The first inequality of (6) gives \(\mathbb E{\rm KL}\le L^2\mathbb E\|\delta h\|^2/4\) for the joint change. Its Wake-only trace bound assumes fixed features. A gate edit alone can change logits even with \(D=0\). For a whole-prefix readout, stack all affected positions and hold all remaining side inputs fixed. A hard projector that annihilates \(x\) for the gate and up edits and \(\phi(x)\) for the down edit gives exact background invariance. For a downstream discrete route with top-score gap \(g_r>0\), the route is unchanged whenever \(\sqrt{2}\|\delta z_r\|<g_r\), where \(z_r\) are its routing scores and the route is top-one. For the unordered top-\(k\) set, \(1\le k<D_r\) with \(D_r\) experts, use the boundary gap \(z_{(k)}-z_{(k+1)}\) in descending order. Every selected versus excluded pair then keeps its strict order. The set is fixed trivially for \(k=D_r\). Even with fixed membership, mixture weights may change. An anchor loss on a sample provides no population or routing guarantee without coverage and margin assumptions.

**Strict separation by construction.** Use a one-slot block with \(x_{\rm seen}=e_1,\ x_{\rm unseen}=e_2,\ x_{\rm bg}=e_3\), \(W_g=W_u=e_1^\top,\ W_d=1\). The unseen feature is zero, so no down-only edit changes it. Hard-project \(G=U=e_2^\top\) against \(e_3\). Then both seen and unseen features equal \(s(1)>0\), with the background exactly unchanged even if the down weight is also changed. This is a feasible feature alignment, not a convergence claim. An input lying entirely in the same hard-protected space as background can prevent such alignment. For an empirical alignment claim, measure restricted energy and logit margin on held-out families, and compare joint updates to a budget-matched down-only control.

## Theorem 3. Contrastive recall and gated association

### Part A. Identification through a likelihood ratio

Fix a prefix and a common vocabulary, finite base and Wake logits, a nonempty mask \(M_\tau\), and \(\gamma\ge0\). The masked softmax of \(z_w+\gamma(z_w-z_0)\) is
\[
 q_\gamma(y)=\frac{\mathbf1\{y\in M_\tau\}\,p_w(y)[p_w(y)/p_0(y)]^\gamma}
 {\sum_{v\in M_\tau}p_w(v)[p_w(v)/p_0(v)]^\gamma}.
\tag{9}
\]
This follows by substituting \(z_i=\log p_i+\log Z_i\), since the additive constant cancels. The ratio is a Bayes factor for the hypotheses that the token is produced by the Wake or base model under the same prefix. It does not, by itself, identify causal novelty. Using inverse temperature \(\beta>0\) on the combined logits raises the entire unmasked weight to \(\beta\).

At unit temperature let nonempty \(F,G\subset M_\tau\) partition the two types of interest, with \(\inf_F\log(p_w/p_0)-\sup_G\log(p_w/p_0)\ge d>0\). The remaining mask can contain other tokens. Then
\[
 \frac{q_\gamma(G)}{q_\gamma(F)}\le
 \frac{p_w(G)}{p_w(F)}e^{-\gamma d}.
\tag{10}
\]
Bound each numerator weight using the supremum and each denominator weight using the infimum. Equality holds for groupwise constant ratios at the gap. At inverse temperature \(\beta>0\) the right side is \((\sum_G p_w^\beta/\sum_F p_w^\beta)e^{-\beta\gamma d}\). This compares groups on a common retained support. The sampler uses the full vocabulary at \(\gamma=0\), the plausibility mask at positive \(\gamma\), and may then truncate by nucleus mass. For that final distribution restrict each sum to the surviving tokens and require positive denominator. A dropped group can lose all recall. Temperature zero uses a deterministic maximizer. If \(F,G\) exhaust the mask, (10) gives \(q_\gamma(G)\le R/(1+R)\) for the right-hand side \(R\). Without ordering of ratios and mask coverage, novelty can receive zero mass or lose relative odds to generic answers. In autoregressive decoding (9) is conditional at each prefix. Path weights multiply, with prefix-specific normalizers, and are generally different from one global sequence likelihood tilt. A zero retained prompt buffer requires generating seeds without archived prompts or per-item lookup state and audit persistent bytes across cycles. The sampler still needs both logits at a shared live prefix, temporary decoding state, and access to an appropriate base reference. The identity cannot ensure recovery of facts for which the seed generator never reaches an identifying prefix.

### Part B. Precision at an operating point

Let \(T\) indicate a genuinely linked source, with prevalence \(\pi\). Let \(A\) be acceptance and \(C\) correctness of both edges, under a frozen generator and threshold rule. Let \(V\) collect admissibility, Hop-1 margin and any entropy checks. With Hop-2 mean log probability \(L_2\) and minimum top-two margin \(M_2\), the gate is \(A=V\cap\{L_2\ge \ell\}\cap\{M_2\ge m\}\). Scores must use a declared token and stopping convention. For unlinked sources let
\[
 f=\Pr(A\mid \neg T)
 =\Pr(V\mid\neg T)\Pr(L_2\ge\ell\mid V,\neg T)
   \Pr(M_2\ge m\mid V,L_2\ge\ell,\neg T)
 \le \min\{\Pr(L_2\ge\ell\mid\neg T),\Pr(M_2\ge m\mid\neg T)\}.
\tag{11}
\]
Within a positive-mass unlinked class, a zero-probability intermediate event contributes zero to the product. Entropy and Hop-1 gates can only reduce the acceptance set. A score cutoff alone does not imply a small tail probability. An unlinked model can emit an admissible unrelated token with log probability arbitrarily close to zero from below and arbitrarily large margin.

Suppose \(r=\Pr(A\mid T)\ge r_0>0,\ f\le f_0\) and \(e=\Pr(A\cap\neg C\mid T)\le e_0\), where \(0\le e_0<r_0\) and \(0<\pi<1\). Then
\[
 \Pr(\neg T\mid A)\le\frac{(1-\pi)f_0}{\pi r_0+(1-\pi)f_0},\qquad
 \Pr(T\cap C\mid A)\ge\frac{\pi(r_0-e_0)}{\pi r_0+(1-\pi)f_0}.
\tag{12}
\]
In particular the unconditional mass of accepted unlinked chains is at most \((1-\pi)f_0\). One can bound \(e_0\) by the sum of the two accepted edge-error rates conditional on \(T\), using the union bound. Bayes' rule gives numerator \(\pi(r-e)\) and denominator \(\pi r+(1-\pi)f\). The correct-chain ratio increases in \(r\) and decreases in \(e,f\). The false-link ratio decreases in \(r\) and increases in \(f\). These bounds attain equality at the supplied rates when jointly realizable. They separate false acceptance per unlinked probe, false links per accepted prediction, and wrong edges within genuine links.

If \(\pi=0\), every accepted write is unlinked and precision is zero whenever any are accepted. A class-conditional rate requires positive class mass. If \(\pi=1\), all origins are linked. Precision then equals \(1-e/r\) for \(r>0\) and the unlinked conditional rate is undefined. For a fixed gate evaluated on independently sampled held-out units representative of each class with positive counts \(n_T,n_{\neg T}\) in the two classes, use indicators for the three rates. For any \(0<\delta<1\), a simultaneous one-sided bound uses \(\epsilon_n=\sqrt{\log(3/\delta)/(2n)}\) for each denominator \(n\). Take \(r_0=\max(0,\widehat r-\epsilon_{n_T})\), \(f_0=\min(1,\widehat f+\epsilon_{n_{\neg T}})\), and \(e_0=\min(1,\widehat e+\epsilon_{n_T})\). The one-sided bounded Bernoulli concentration bound follows since the centered log moment-generating function has second derivative at most \(1/4\), giving an upper bound \(t^2/8\). Multiplying independent moment-generating functions and optimizing the exponential Markov bound yields \(\exp(-2n\epsilon_n^2)\). A union bound over the three deviations gives coverage at least \(1-\delta\) even when the three estimates are dependent. Apply the two-class certificate (12) only if \(0<\pi<1\) and the resulting \(e_0<r_0\). Repeated paraphrases of a chain are not independent held-out units. Tuning thresholds on these same observations invalidates this fixed-rule guarantee.

## Theorem 4. Exact capacity-horizon phase transition and stability scaling law

**Allocation.** Count a slot as a pair (layer, feed-forward coordinate). In one pool of width \(d_{\rm ff}\), let \(K=\lfloor\rho d_{\rm ff}\rfloor\) be the number eligible after shielding, and let \(1\le k\le K\) be the requested slots per item *in this pool*. Here \(\rho\) is the eligible fraction. With one claim per slot, a fixed eligible set, and positive scores on all remaining candidates, a work-conserving allocator makes exactly
\[
 a_t=\min\{k,[K-(t-1)k]_+\},\qquad N^*=\lfloor K/k\rfloor
 \tag{13}
\]
claims on item \(t\), with \(N^*\) the last full-budget item. Thus \(N^*=\Theta(d_{\rm ff}\rho/k)\). For measured pools use their actual eligible integer counts. For a global budget let the sum of those counts after any layerwise rounding define \(K\). For positive fixed quotas \(k_j\) in separate layers the full-budget horizon is \(\min_j\lfloor K_j/k_j\rfloor\). Applying a global \(k\) to a single layer's width would miss the layer factor. Equal positive allocation scores can change slot identities without changing the count. The deployed allocator can also relax the memory shield when too few candidates remain and choose layers by their peaks when the global request is smaller than the layer count. Fixed-pool or fixed-quota equalities require the corresponding eligibility and quotas throughout the window. With item-dependent activation masks within a fixed pool, the count is an upper bound on a run of full allocations. Exhaustion means loss of fresh writes. A previously learned answer can still be correct.

**Proof.** After \(t\) items, exactly \(\min(tk,K)\) slots are occupied by induction: each request takes the smaller of \(k\) and the remaining supply. Differencing this identity gives (13), including a possible final partial allocation. With fixed layer quotas the horizon counts items. The sufficient strict occupancy test in each layer is \(Wk_j<K_j\), giving fill at most \(Wk_j/K_j<1\). If Sleep successfully resets the active counters at least every \(W<N^*\) items, occupancy between resets is at most \(kW/K\le W/N^*<1\), at every horizon. For a changing shield use the smallest eligible capacity over cycles and a common upper write budget. The same count bounds unique active slots when some writes reuse coordinates.

**Reuse.** Let \(n_i\le c\) count claims on eligible slot \(i\), \(S=\sum_i n_i\), and \(R=\sum_i(n_i-1)_+\). Then \(R\ge(S-K)_+\). The sharper count of colliding write pairs is
\[
 \sum_i {n_i\choose2}\ \ge\ K{q\choose2}+bq,\qquad S=qK+b,\quad 0\le b<K.
 \tag{14}
\]
Indeed \(R=S-|\{i:n_i>0\}|\), and transferring one count from a slot of load \(u\) to one of load \(v\le u-2\) removes \(u-v-1\) colliding pairs. Balanced counts attain both bounds. The actual soft score discount in `v1_soft_rollover` can redistribute these collisions. Its cap \(c=8\) implies \(S\le8K\), so an unbounded power law in the item index at fixed width is impossible.

**From collisions to drift.** Here is a sufficient, quantitatively sharp regime for a linear overload exponent. On a fixed evaluation distribution let \(Z\) be the *centered* logit displacement attributable to reuses, measured from a reference that omits those reuses. At each prefix subtract the arithmetic mean over vocabulary coordinates, so \({\bf1}^\top Z=0\) pointwise. A random common shift can have zero mean across writes and positive second moment while inducing exactly zero KL. In the Hilbert space of square-integrable centered logit vectors, suppose each reuse adds a martingale difference given the past with conditional second moment between \(v/K\) and \(u/K\), \(0<v\le u\). The claim decision precedes its innovation. Assume logits add on this distribution and each coordinate of the softmax along the reference-to-edited logit segment has probability at least \(p_*>0\). Expectations below also average over write innovations. Then
\[
 \frac{v}{K}\mathbb E R\ \le\ \mathbb E\|Z\|^2\ \le\ \frac{u}{K}\mathbb E R,
 \qquad
 \frac{p_*v}{2K}\mathbb E R\ \le\ \mathbb E {\rm KL}(p_{\rm ref}\Vert p_{\rm edited})
 \ \le\ \frac{u}{4K}\mathbb E R .
 \tag{15}
\]
If all \(N\) items receive \(k\) claims almost surely, put \(h=K/k\). Once \(N/h\ge 2\), (15) gives \(\Omega(N/h)\) for both quantities, and \(R\le Nk\) gives matching upper order. This is \(\alpha=1\) on the full-write overload window, with constants uniform only while the moment and curvature constants hold. The excess-load lower bound at onset is \((N/h-1)_+\). For partial writes use the observed \(S\). To measure KL from the *pretrained* model, (15) requires the no-reuse reference to agree with pretrained probabilities on the evaluation inputs, or separate control of its displacement and cross terms.

**Proof.** At a fixed finite horizon pad the allocation decisions with zero increments when no reuse is made. Conditioning on the history kills each cross term in the squared sum. Summing the conditional variances proves the first sandwich. For centered \(z\), the log-partition Hessian in direction \(z\) is \(\min_a\sum_i p_i(z_i-a)^2\ge p_*\min_a\sum_i(z_i-a)^2=p_*\|z\|^2\). Integrating this curvature along the segment with weight \(1-t\) gives the lower KL bound. Equation (6) gives the upper bound. For an attaining order example, probe one uniformly chosen slot and let each reuse there move two logits by \((s,-s)\) times an independent fair sign. With bounded \(c,s\) and bounded reference logits the floor is positive and \(u=v=2s^2\). An initially correct binary answer of margin \(g\) flips exactly when the signed adverse margin shift exceeds \(g\) (with ties scored separately). This example can lose accuracy on low-margin probes. Reuses invisible to the readout give zero KL, and a purely favorable shift can preserve accuracy even at large KL.

**Sleep.** Let \(Q\) project orthogonally onto the fixed retained dual-domain background subspace in the appropriate input space of one projection. Let \(\Sigma_Q=Q\Sigma_{\rm bg}Q\), \(E_Q=\mathrm{tr}\Sigma_Q\), \(\|C_m\|\le B\) and \(F_m=C_mP_m\Sigma_Q^{1/2}\) as in (1). Assume this same subspace is invariant under every \(H_m\) and the eigenvalues of each restriction to it are at least \(s_0>0\) there. For effective ridge \(\eta\), set \(\lambda=\eta/s_0\). If the summed pairwise Frobenius cross terms are nonpositive in expectation, then
\[
 \mathbb E D_{1:M}(\Sigma_Q)\le MB^2 E_Q\frac{\lambda^2}{(1+\lambda)^2}.
 \tag{16}
\]
A martingale difference sequence of responses suffices. The sum of *individual* cycle energies obeys the same bound deterministically without this condition. In the core runner \(\eta=\lambda_{\rm null}\max(\texttt{med_s2_bg},10^{-12})\) for positive ridge, where the stored scale derives from the background squared singular values. At zero ridge only the positive spectrum is hard-protected. Thus \(\lambda=\lambda_{\rm null}\) on a subspace with floor equal to this scale, and the same big-O law holds with a constant if the floor is a fixed positive fraction of that scale. Smaller eigenvalues require their actual ridge factors.

**Proof.** The restricted eigenvalues of \(P_m\) are at most \(\eta/(s_0+\eta)\). Apply (2) with zero tail to each \(F_m\), then expand the square using (1). A rank-one background at the floor and identical-magnitude, independent signed rank-one writes attain (16). For a nonzero extremal response, choosing identical signs gives quadratic growth instead. A vanishing per-cycle response remains zero under any sign sequence. In the hard limit the retained response vanishes exactly. A positive ridge can attenuate an update parallel to the protected span while leaving its principal angle zero. Equations (3) and (4) give the additional cost for uncovered directions. A dual-domain sketch describes the activations it covers. Neither the sketch nor (16) establishes orthogonality to all pretrained knowledge.

Equation (16) bounds accumulated **squared** response. Each archived `bg_proj_energy_ratio` is the single-cycle normalized RMS amplitude defined in Theorem 1. Squaring the six-decimal field approximates that cycle's unrounded relative energy on the stored sketch. Recovering (16)'s left side would also require a common evaluation moment, update magnitudes and the cross-cycle inner products.

Positive cross-cycle correlations can also give linear growth. Put \(A=B^2 E_Q\lambda^2/(1+\lambda)^2\) and suppose \(\mathbb E\langle F_m,F_{m+h}\rangle_F\le A c_h\) for \(h\ge1\), with \(c_h\ge0\). Collecting equally spaced pairs in (1) gives
\[
 \mathbb E D_{1:M}\le A\left[M+2\sum_{h=1}^{M-1}(M-h)c_h\right].
\]
For \(c_h=\gamma^h\) with \(0\le\gamma<1\), the bracket is bounded by \(M(1+\gamma)/(1-\gamma)\). This interpolates between independent signs and coherent writes. For sharpness, let the sign of a fixed extremal rank-one write persist from one cycle to the next with probability \((1+\gamma)/2\) in a two-state Markov chain. Its lag-\(h\) sign product has expectation \(\gamma^h\) by iterated conditioning, attaining the finite sum. Thus a directly measurable quantity, the lagged inner product of protected responses, determines whether the expected linear law is plausible.

**SmolLM2 horizon check.** In the archived 5,000-item, seed-42 head-to-head run, the initial pool has 167,112 unshielded slots and \(k=256\), giving a global full-budget ceiling of 652 items at one use per slot. The Wake window of 500 gives \(128{,}000/167{,}112=76.60\%\) fill. All ten Ortho-Sleep checkpoints attain this count. Soft rollover reaches 100% unique fill at 1,500 items. At 3,500, 4,000 and 5,000 items its Known F1 is 72.22%, 57.93% and 54.29%, MMLU accuracy is 43.51%, 33.68% and 37.89%, and WikiText KL is 0.03449, 0.03781 and 0.04452. At 5,000 the matched Ortho-Sleep run has Known F1 61.50%, MMLU 43.86% and KL 0.03026. MMLU partly recovers after 4,000 while KL keeps growing. The late loss follows slot saturation with a substantial lag. The counting transition and the benchmark decline are therefore empirically distinguishable. Verifying the KL mechanism in (15) would require reuse innovations and signed logit changes on the evaluation probes. [SmolLM2 head-to-head checkpoint rows](results/ortho_sleep_smollm2-1.7b_n5000_head2head.json)

## Theorem 5. Recursive L-hop multi-cycle associative REM identifiability and error compounding

Fix an integer \(L\ge2\) and start with a correct one-hop seed. At cycle \(\ell=2,\ldots,L\) probe the next edge from the current synthesized endpoint. If the gate accepts, append the proposed edge and make the resulting association available to the next cycle. Otherwise stop. For \(L=3\) the two decisions extend \(A\to B\) to \(A\to B\to C\to D\). Assume the task relation has a uniquely identifiable next endpoint up to declared aliases, with absence of a link allowed. A recalled prefix in a later cycle can be wrong even when its earlier synthesis was correct. Count such a prefix in the bad proposal event whenever the extended path is incorrect, even if the leaf text happens to match the target. The depth-three runner probes the consolidated prefix afresh and gates its first-token margin, alongside the leaf's minimum content-token margin. Score the actual leaf proposal on its generated content tokens using mean Shannon entropy \(H\) in nats and minimum top-two logit margin \(M\). Let \(V\) include the admissibility, log probability, first-hop and stopping checks of Theorem 3B. Accept iff \(V,H\le\tau_H,M\ge\tau_M\) all hold.

**An explicit operating point.** At each depth, condition on any reachable still-correct, live history, including the fitted model state. Partition proposals as good (correct linked extension) or bad (wrong endpoint or absent link). Write \(G\) for a genuine origin and \(h\) for the conditioning history. Impose the following one-sided tails almost surely over reachable histories in the specified cohort whenever the proposal class has positive conditional probability. For good proposals on genuine origins assume upper tails for \(H-h_g\) and \(m_g-M\). For bad proposals in the mixed population assume upper tails for \(h_b-H\) and \(M-m_b\). Specifically, each deviation \(X\) satisfies \(\Pr(X\ge t\mid\mathcal C)\le\exp[-t^2/(2s_x^2)]\) for \(t>0\), where \(\mathcal C\) conditions on \(h,G,\mathrm{good}\) for good proposals and on \(h,\mathrm{bad}\) for bad proposals. Use strictly positive scales \(s_H,s_M\) in (17). For a deterministic bad score, use its pass indicator directly. A score exactly at an inclusive cutoff passes with probability one. A zero-scale substitution into a positive-deviation bound does not control that atom. The constants may vary by depth. For \(0<a,b<1\), put \(d_x(p)=s_x\sqrt{2\log(1/p)}\). Choose
\[
 h_g+d_H(a)\le\tau_H\le h_b-d_H(b),\qquad
 m_b+d_M(b)\le\tau_M\le m_g-d_M(a).
 \tag{17}
\]
The midpoint of each nonempty interval is an explicit threshold. Empty intervals give no certificate by this construction. Conditional empirical quantiles with one-sided error control can replace the tail envelopes. Both scores use the same generated proposal, so their tails can be dependent.

Suppose \(\Pr(\neg V\mid\mathrm{good},h,G)\le d_\ell\) and \(\Pr(\mathrm{bad}\mid h,G)\le\eta_\ell\) on live correct genuine histories, accounting also for failures to retrieve previously consolidated edges. Use depth-specific \(a_\ell,b_\ell,d_\ell\) and set \(r_\ell=(1-\eta_\ell)[1-d_\ell-2a_\ell]_+\). Then
\[
 \Pr(\text{any false edge admitted by depth }L)
 \le 1-\prod_{\ell=2}^{L}(1-\epsilon_\ell),\qquad
 \Pr(\text{correct complete synthesis}\mid\text{genuine chain})
 \ge \prod_{\ell=2}^{L}r_\ell .
 \tag{18}
\]
The first probability in (18) uses the mixed population with \(\epsilon_\ell=b_\ell\). For its genuine-conditional analogue, assume additionally that \(\Pr(A_\ell\mid\mathrm{bad},h,G)\le b_{\ell,G}\), where \(A_\ell\) denotes gate passage. Then \(\epsilon_{\ell,G}=\eta_\ell b_{\ell,G}\) suffices by conditional multiplication. Taking \(b_{\ell,G}=b_\ell\) requires that bound within the genuine cohort, which follows from the mixed tail if \(h\) determines cohort. Without a genuine bad-pass bound one may always use \(b_{\ell,G}=1\). High recall at large depth requires a small *total* miss budget, e.g. \(\sum_\ell(1-r_\ell)\le\delta\) gives recall at least \(1-\delta\). For imperfect seed recall multiply the conditional recall bound by the seed success probability and include seed error separately in the false-edge budget. Terminal direct-answer recall additionally needs a readout or distillation success guarantee conditional on correct synthesis.

**Proof.** The gate requires both score conditions. On a mixed-population bad proposal gate passage is contained in each score pass event. By (17) each such event has probability at most \(b_\ell\). On a genuine good proposal a union bound on the two unfavorable tails and failed \(V\) gives acceptance at least \([1-d_\ell-2a_\ell]_+\). Multiplying by the conditional proposal rate bounds the probability of appending the correct edge. Before the first false admission a live history is correct, and a stopped history has zero future hazard. Averaging these conditional hazards gives \(\Pr(\text{no false through }\ell)\ge(1-\epsilon_\ell)\Pr(\text{no false through }\ell-1)\). For recall, condition instead on having correctly extended at every preceding step. Iteration proves both products without independence across cycles. At the level of conditional step probabilities, each product is separately attainable by a process saturating those bounds, with no stopping on error-free paths in the first-error construction. A bad score pair with perfectly dependent pass indicators can attain its marginal tail bound, so multiplying the two score tails requires another hypothesis.

**Counterexample at one decision.** At one shared history take ten equally likely origins. Two are genuine. One proposes a correct passing edge, the other a wrong passing edge. The other eight all propose a wrong edge and are rejected. The mixed bad-pass probability is \(1/9\), the mixed first-error probability is \(1/10\), and the genuine first-error probability is \(1/2\). Substituting the mixed tail in the genuine bound would give \(1/18\).

**Re-probing after a rejection.** The stopped experiment in (18) follows the same accepted path at every depth. The depth-three runner can probe an origin again after a rejection. Its Sleep 3 joint-exact flag checks the recalled pact and the new target, and the archive records parent acceptance separately. In the tight seed-123 archive one unlinked city probe was accepted at Sleep 3 with a rejected Sleep 2 parent. For a first-error bound on this implementation, impose the conditional hazard bound at every attempted depth given no earlier false admission, including histories with a previous rejection and correct handling of a re-retrieved ancestor. Then the same first-error recursion proves the product bound. To measure complete-path recall, intersect the correct admitted edges at every depth for the same origin. [Depth-three decisions](results/rem_sleep_3hop_smollm2-1.7b_thm5_s123.json)

For the fraction of completed syntheses that are false, let \(F\) be the **mixed-population** first-error upper bound in (18), \(R\) the second lower bound and \(\pi\) genuine-chain prevalence among seeded probes. Correct completions have mass at least \(\pi R\) and false completions mass at most \(F\), hence false fraction at most \(F/(F+\pi R)\) when \(\pi R>0\). A per-probe first-error rate alone gives no selected-set precision guarantee. Gate evaluation and self-authored REM updates need no external compositional labels. Establishing semantic separation or validating recall needs independent evidence, such as reserved atomic edges with a known join. Two worlds can give identical logits, entropy and margins on every probe while assigning different true links. No confidence-only gate distinguishes them. The thresholds in (17) are sufficient distributional conditions, not universal numerical cutoffs.

**A token-level threshold certificate.** There is also a direct way to set the cutoffs given a calibration hypothesis. Suppose a proposal uses greedy decoding, vocabulary size \(D\ge2\), and an integer cap \(T\ge1\) on the number of scored tokens, with at least one decision per admitted endpoint. Score the exact endpoint event, including its terminator if variable length. At every live, correct history suppose the true conditional law of the next endpoint (including a no-link outcome) lies within total variation \(\kappa_\ell\) of the decoder's law on the same outcomes. For \(0<u<1\) a sufficient choice is
\[
 \tau_H=-\log(1-u)/T,\qquad
 \tau_M=\log\!\frac{D-1}{(1-u)^{-1/T}-1}.
 \tag{19}
\]
Indeed each winning probability \(p_t\) satisfies \(-\log p_t\le H_t\), since entropy averages negative log probabilities each at least the minimum. The other \(D-1\) logits each contribute at most \(p_t e^{-M_t}\) probability mass, so \(p_t\ge[1+(D-1)e^{-M_t}]^{-1}\). Multiplication along the greedy path gives model probability at least \(\max\{e^{-T\tau_H},[1+(D-1)e^{-\tau_M}]^{-T}\}\) when both score cutoffs pass. At arbitrary cutoffs, a single passing score certifies only its own term. At (19) the two terms both equal \(1-u\). The margin bound is exact for equally scoring runners-up. The total variation inequality transfers this mass to the true endpoint event with loss at most \(\kappa_\ell\). Hence \(\epsilon_\ell=\min(1,u+\kappa_\ell)\) suffices in (18). If acceptance on genuine live histories has probability at least \(c_\ell\) and calibration also holds on those histories conditional on genuineness, correct completion has probability at least \(\prod_\ell\big(c_\ell[1-u_\ell-\kappa_\ell]_+\big)\). Calibration conditions on the information used by the gate. Marginal token calibration across all probes would be insufficient. For the implementation's content-only scores, (17) applies directly. Using (19) with that convention requires an independent bound for termination error.

**Measured two-hop operating point.** Replaying the deployed gate (mean entropy at most 0.85, minimum margin at least 2.5, plus its log probability and Hop-1 checks) on the archived SmolLM2 probe rows accepts all 30 correct linked chains at each of three seeds. It also accepts 3, 2 and 2 of the 50 unlinked probes, respectively. These are depth-two counts on repeated benchmark items. They establish neither the conditional tail rates at the next cycle nor an independent sample of 240 chains. [Seed 42](results/rem_sleep_2hop_smollm2-1.7b.json), [seed 123](results/rem_sleep_2hop_smollm2-1.7b_s123.json), [seed 777](results/rem_sleep_2hop_smollm2-1.7b_s777.json)

### Corollary 5.1 (Ancestral-Margin Necessity at Recursive Depth \(L\ge3\))

**What the leaf can identify.** Let \(U\) denote an unlinked origin and let \(F_U\) be the probability of accepting a completed chain conditional on \(U\). Fix the upstream checks. Suppose a fraction \(q>0\) of unlinked origins survives them with a wrong ancestor that reaches a learned leaf bridge. On this event let \(Q\) be the law of the information \(Y\) available to the leaf gate, including the proposed bridge, leaf output and its local confidence scores. Let \(P\) be the law of the same observations on genuine paths through the bridge or bridge component of interest. A leaf-only rule uses the same conditional acceptance kernel in both populations, with any private randomization independent of origin given the observation. It accepts with probability \(g(Y)\in[0,1]\). If it retains at least \(r\) of **these genuine paths**, then
\[
 F_U(g)\ \ge\ q\,\mathbb E_Q g
 \ \ge\ q[\,r-\mathrm{TV}(P,Q)\,]_+ . \tag{20}
\]
When both paths present the same bridge to an origin-independent leaf decoder in the same state, their conditional leaf laws at that bridge coincide. Retaining fraction \(r\) there necessarily accepts at least \(qr\) unlinked mass. For a mixture of bridges the mixing weights matter. If a gate may sacrifice all genuine paths in the collision component, or if its observations distinguish the paths, a shared support point alone gives no positive floor at the required overall recall.

**Proof and sharpness.** Restricting to the collision event gives the first inequality. Write \(\mathbb E_P g=\int_0^1 P(g>t)\,dt\). Subtract the corresponding expression under \(Q\) and bound each difference by \(\mathrm{TV}(P,Q)=\sup_S|P(S)-Q(S)|\). Nonnegativity gives (20). For \(0\le d\le r\le1\), take \(P=(r,1-r,0)\), \(Q=(r-d,1-r,d)\), and accept the first atom only. If other unlinked paths are rejected, equality holds with total variation \(d\). To see the role of recall, let genuine paths be evenly split between two distinguishable leaves and all collisions use the second. Accepting the first retains half the genuine paths with zero false accepts.

There is a sharper finite-sample form. Take integers \(n,n_U>0\) and \(k\in\{0,\ldots,n\}\). Suppose \(n\) equally weighted, upstream-eligible genuine origins have distinct observed leaf signatures. Let \(b_i\) count upstream-eligible unlinked probes with exactly the signature of genuine origin \(i\), out of \(n_U\) unlinked probes in all. For any leaf-only rule retaining at least \(k/n\) genuine mass, including a randomized rule with this expected recall,
\[
 F_U(g)\ \ge\ \frac{1}{n_U}\sum_{j=1}^{k}b_{(j)},\qquad
 b_{(1)}\le\cdots\le b_{(n)}. \tag{21}
\]
Indeed, the acceptance probabilities \(g_i\) at the genuine signatures satisfy \(\sum_i g_i\ge k\). The colliding false mass is \(\sum_i b_i g_i/n_U\). Moving acceptance from a larger count to a smaller one can only reduce this sum. Accepting just the \(k\) least costly signatures attains equality on the empirical distribution. For the seed-42 depth-three replay at ancestral cutoff 1, use only the recorded proposed bridge, target and leaf confidence tuple. The 20 consolidated signatures have copy counts consisting of 13 zeros, five ones, one two and one three among 75 unlinked origins. At \(k=16\), every minimizing subset of genuine signatures takes all 13 zeros and any three singletons. There are exactly \(\binom{5}{3}=10\) such subsets, each with empirical FCR \(3/75\) when other signatures are rejected. Mixtures of these gates also attain equality. This finite example characterizes the available recorded signatures at that recall. Implementing it would require knowing the collision counts. If several genuine origins share a signature, group them first. For signature \(s\) with \(n_s>0\) genuine copies and \(b_s\) unlinked copies, a randomized gate minimizes \(\sum_s b_s g_s/n_U\) subject to \(\sum_s n_s g_s\ge k\) and \(0\le g_s\le1\). Exchanging equal amounts of genuine mass shows that increasing \(b_s/n_s\) is the optimal order, with a fractional last group if needed. A deterministic gate must take or leave each whole group.

**When ancestral margins remove the floor.** Start with a valid seed as in Theorem 5. On an unlinked origin the requested chain has at least one absent or incorrect extension. Check every proposed or re-retrieved extension at depths \(2,\ldots,L\), including a recalled prefix that is about to supply the leaf prompt. At each live, still-correct history \(h\), let \(B_\ell\) mean that the proposed extension is wrong for its origin (including an absent relation). Use the actual gated margin \(M_\ell\). Suppose, uniformly over these histories conditional on \(U\), that for some \(\beta_\ell>0\) and finite \(K_\ell>0\),
\[
 \mathbb E[{\bf1}_{B_\ell}\exp(\beta_\ell M_\ell)\mid h,U]\le K_\ell .
\]
This controls confidence on the **first** semantically wrong proposal. For example, the bad-margin sub-Gaussian tail in (17), if valid for this cohort and statistic, directly gives the stronger local tail bound \(\exp(-[(\tau_{M,\ell}-m_{b,\ell})_+]^2/(2s_{M,\ell}^2))\). Ancestral first-token margins and minimum content-token margins require separate validation. With the moment hypothesis and \(\epsilon_\ell=\min\{1,K_\ell e^{-\beta_\ell\tau_{M,\ell}}\}\),
\[
 F_U\ \le\ 1-\prod_{\ell=2}^{L}(1-\epsilon_\ell)
       \ \le\ \sum_{\ell=2}^{L}K_\ell e^{-\beta_\ell\tau_{M,\ell}} . \tag{22}
\]
**Proof.** At each such history a false admission requires \(B_\ell\) and \(M_\ell\ge\tau_{M,\ell}\). Exponential Markov bounds its probability by \(\epsilon_\ell\), including any additional entropy or admissibility checks. Until the first false admission every path is correct or has stopped. Averaging the hazard over both kinds of history and iterating as in (18) proves the product bound. Every completed chain on \(U\) has a first error. The sum follows by the union bound. A perfectly confident descendant of a wrong bridge can pass with probability one, which is why the proof charges the first error only. If a wrong seed enters unchecked with probability \(s\) on \(U\), add its mass separately, giving \(s+(1-s)[1-\prod_\ell(1-\epsilon_\ell)]\) under the hypothesis on the remaining paths.

For \(0<\delta<1\), thresholds \(\tau_{M,\ell}\ge\beta_\ell^{-1}\log((L-1)K_\ell/\delta)\) suffice for \(F_U\le\delta\). Correct synthesis also requires the genuine-path survival probabilities in (18). A finite threshold can retain every genuine path and reject every collision if their ancestral margins separate and the other gates pass the genuine paths. Without semantic separation an arbitrarily confident wrong ancestry can be observationally identical even at earlier depths. Thus the necessity in (20) is for evidence about ancestry at the stated recall. Margins are one sufficient source. The single-seed depth-three measurements exhibit exact leaf collisions and a finite threshold gap on selected probes. They do not estimate the population tail constants in (22). [Depth-three measurements and denominators](NEURIPS_BESTPAPER_AUDIT.md#theorem-5-depth-3-ancestral-margin-addendum)

## Theorem 6. Multi-Schema Competitive Entropy-Margin Routing Identifiability and Joint Precision Bound

A probe has a linked origin with probability \(\pi\). On linked origins exactly one of \(S\ge2\) supplied relation probes is the correct schema \(J\), with conditional weights \(w_j=\Pr(J=j\mid\mathrm{linked})\). An unlinked origin has no correct schema. From the same recalled bridge each schema \(s\) generates a candidate. Let \(H_s\) be mean Shannon entropy in nats over generated content tokens, \(M_s\) the minimum top-two logit margin over those tokens and \(l_s\) the mean log probability of the greedy tokens. Assume finite ranking scores, as required by the implementation. Rank lexicographically by empty text last, then increasing \(H_s\), decreasing \(l_s\), decreasing \(M_s\), then fixed schema order. Denote the winner by \(W\). Apply the gate **only to the winner**. For each candidate define its own pass event
\[
 G_s=V_s\cap\{H_s\le h,\ M_s\ge m,\ l_s\ge t\}.
\]
Here \(V_s\) requires finite confidence statistics and nonnegative entropies for both hops, nonempty bridge and target of at most four words each, no thinking tags in either span, a valid target distinct from the bridge under the gate normalizer, and the Hop-1 first-margin cutoff. A correct write must have the correct schema, bridge and whole target up to the declared aliases. A correct top route alone need not give a correct write.

**Routing bound.** In the following probabilities indexed by \(j\), condition on linked origins with \(J=j\) and positive weight \(w_j\), omitting zero-weight classes from the sums. Let \(E_j\) mean that the recalled bridge and the true schema's candidate are nonempty, and put \(e_j=\Pr(E_j^c)\). Conditional on \(E_j\), let \(p_{js}\) upper-bound the chance that candidate \(s\ne j\) is nonempty and ranks ahead of \(j\). A missing bridge or missing true candidate counts as a routing failure. Then
\[
 \Pr(\text{routing failure}\mid J=j)\le r_j
 =e_j+(1-e_j)\min\!\left(1,\sum_{s\ne j}p_{js}\right). \tag{23}
\]
For an explicit entropy separation condition, let \(q_{js}=\Pr(s\text{ nonempty}\mid E_j,J=j)\). Under the joint conditioning \(E_j,J=j,s\text{ nonempty}\), suppose \(D=H_j-H_s\) has mean at most \(-g_{js}<0\) and \(\mathbb E\exp[z(D-\mathbb ED)]\le\exp(z^2v_{js}^2/2)\) for \(z\ge0\), with \(v_{js}>0\). One may take \(p_{js}=q_{js}\exp[-g_{js}^2/(2v_{js}^2)]\). If \(e_j=1\), use \(r_j=1\) directly. When the rival is always absent its contribution is zero. For a deterministic negative gap on joint availability the contribution is also zero without dividing by a variance. With a single supplied schema there is no rival term and \(r_j=e_j\). The many-schema logarithmic threshold below requires \(S\ge2\). Equal entropies remain covered, even if the tie favors the rival. Direct comparison of the complete ranking keys gives the exact pairwise frequencies on a finite audit set.

**Joint precision.** Let \(a_j\) lower-bound the probability that the true candidate passes \(G_j\) and both of its endpoints are correct. Let \(\beta_j\) upper-bound the probability that it passes with either endpoint wrong. On unlinked origins let \(u_s\) upper-bound \(\Pr(G_s\mid\mathrm{unlinked})\). These are probabilities before selecting the winner. Define
\[
 R=\sum_j w_j[a_j-r_j]_+,\quad
 B=\min\!\left(1-R,\sum_j w_j\min(1,r_j+\beta_j)\right),\quad
 U=\min\!\left(1,\sum_s u_s\right).
\]
Correct-write recall on linked origins is at least \(R\), wrong-write probability on linked origins is at most \(B\), and false-chain rate on unlinked origins is at most \(U\). When \(\pi R>0\),
\[
 \Pr(\text{jointly correct}\mid G_W)
 \ \ge\ \frac{\pi R}{\pi R+\pi B+(1-\pi)U}. \tag{24}
\]
For an upper bound on an intersection use the smallest marginal upper bound. For the lower bound \(a_j\), use the joint correct-and-passing rate or \([1-\sum_i\Pr(D_i^c\mid J=j)]_+\), where the events \(D_i\) include every required gate and both correctness conditions. This follows by a union bound on failures. Two disjoint conditions can each pass half the time and never pass together. No independence between schemas, tokens or gate scores is required. Equations (23) and (24) also hold exactly as inequalities for the uniform distribution on any fixed collection of labeled origins. Using empirical frequencies this way certifies that collection only. Strictly separated nonempty true routes, always-correct passing true proposals and zero unlinked admission give exact identification and unit recall on linked origins.

**Proof.** On \(E_j\), misrouting is the union of the rival outranking events. Taking the union bound and adding the unavailable case proves (23). Outranking requires \(D\ge0\) when both candidates are nonempty. Exponential Markov gives \(\Pr(D\ge0)\le\exp(-zg_{js}+z^2v_{js}^2/2)\) under the stated conditioning. Minimize at \(z=g_{js}/v_{js}^2\), then multiply by the competitor's availability. On a linked origin, a correct passing true proposal is written unless the route fails. This costs at most \(r_j\). A wrong write requires a routing failure or a wrong passing true proposal. A wrong and a correct write are disjoint. These observations give \(R,B\) by averaging over \(j\). An unlinked write implies at least one \(G_s\), giving \(U\). Correct acceptance mass is at least \(\pi R\), and wrong acceptance mass is at most \(\pi B+(1-\pi)U\). Their ratio in (24) follows by monotonicity of precision in each mass. With no accepted origins precision is undefined. Disjoint rival outrankings make the rival union bound sharp when its individual rates are tight. For positive correct and wrong masses, equality in (24) also requires simultaneous tightness of the lower correct-write mass and upper wrong-write mass. For example, let the true proposal always be correct and passing, let a rival outrank it on half of linked origins but always fail its gate, and let every candidate on unlinked origins fail its gate. Using the exact component rates, the coarse bounds give \(R=B=1/2,\ U=0\). Every admitted write is correct, so precision is one while (24) gives one half. Selection of the lowest entropy among many competitors precludes treating its score as a prespecified single probe.

**Choosing among many probes.** For a uniform gap \(g\), scale \(v\), and desired rival-error budget \(0<d<1\), a sufficient separation is \(g\ge v\sqrt{2\log((S-1)/d)}\). Substitution into (23) gives \(r_j\le e_j+(1-e_j)d\). If, on an unlinked origin, each schema satisfies \(\Pr(G_s\mid\mathrm{unlinked})\le u/S\), then \(U\le u\). For example, a conditional tail \(\Pr(M_s\ge m\mid\mathrm{unlinked})\le\exp[-(m-m_b)^2/(2v_M^2)]\) for \(m>m_b\) gives this guarantee at \(m=m_b+v_M\sqrt{2\log(S/u)}\), for \(0<u<1\). These are sufficient conditions on the joint experiment with all supplied probes. The \(\log S\) term accounts for competition. The bound on false admissions alone supplies no lower bound on genuine coverage.

A finite set can give a stronger certificate by counting **which passing proposals competition can displace**. Let \(A_j\) denote a jointly correct passing true proposal and \(O_{js}\) a nonempty rival \(s\) ranking ahead of \(j\). In \(R\) one may replace \([a_j-r_j]_+\) by \([a_j-\sum_{s\ne j}\Pr(A_j\cap O_{js}\mid J=j)]_+\). In \(B\) one may replace \(r_j\) by \(\sum_{s\ne j}\Pr(G_s\cap O_{js}\mid J=j)\). Indeed, \(A_j\) guarantees availability, so a missed write on \(A_j\) has an outranking rival. A wrong-schema write requires its own winning rival to pass and outrank \(j\), even when \(j\)'s text is empty. Taking the two union bounds proves the refinement. Thus many inversions among rejected candidates can coexist with a strong accepted-set guarantee.

**What the minimum margin resolves.** Consider four greedy binary content tokens. With margin \(x\), the winning probability is \(p(x)=(1+e^{-x})^{-1}\) and entropy is \(h_2(p)=-p\log p-(1-p)\log(1-p)\). Give a wrong span margins \((14,14,14,0.1)\) and a correct rival \((3,3,3,3)\). Both pass \(H\le0.85\) and \(l\ge-0.35\). The wrong span has lower mean entropy (about 0.173 versus 0.191), yet one unresolved token puts its minimum margin below 2.5. The gate therefore abstains. The correct runner-up remains unwritten. More generally, on fixed proposals let the gate without the margin admit \(c\) correct and \(f\) false writes. If imposing the margin removes \(g\) correct and \(b\) false writes and leaves a nonempty set, precision strictly increases **if and only if** \(bc>gf\), by cross-multiplying the two precisions. For \(n_{\rm linked}>0\), linked recall falls by \(g/n_{\rm linked}\). This is a strict improvement criterion for rejecting weak-token spans. A rank inversion alone implies neither rejection nor an error. A confidently wrong span or an early stop with confident content can survive every content-token check. Identical scores in worlds with different true relations preclude unconditional semantic identification.

**Fixed-proposal replay.** At \(h=0.85,m=2.5,t=-0.35\) and Hop-1 cutoff 1, the entropy winner had a smaller minimum margin than its runner-up on 9/70 and 27/70 origins for seeds 123 and 777. All those winners were rejected, but only 5 and 20 inversions, respectively, passed every other gate. Removing only the minimum-margin check gives 14/57 and 15/54 joint precision. Restoring it gives 14/15 and 13/15. It removed 42 false writes and zero correct writes on seed 123, and 37 false writes and two correct writes on seed 777. The corresponding linked recalls are 14/20 unchanged and 15/20 falling to 13/20. The candidate-level refinement of (24) is tight on each archive. No rival displaced a jointly correct passing true proposal, and no passing rival outranked the true schema on any linked origin. The true schema produced zero wrong passing proposals. Across all unlinked candidates there were just one and two passes, respectively. These counts certify the observed 14/15 and 13/15 directly from candidate intersections. The replay uses all 700 saved candidates on 140 observations of the same 70 origins. It evaluates the gate at fixed model outputs. Estimating the entropy-gap tail parameters on fresh graphs or the effect of retraining under a different gate requires separate data. [Seed 123](results/rem_sleep_natural_5schema_smollm2-1.7b_s123.json) · [Seed 777](results/rem_sleep_natural_5schema_smollm2-1.7b_s777.json) · [Numerical checks](tests/test_theory_bounds.py)


## Theorem 7. Cross-epoch identification through surviving native weights

Consider one uniformly selected linked origin in a fresh world with \(K\ge2\) possible bridges. Let \(J\) be its secret bridge index. Condition on \(X\), which includes the origin, public atomic second-hop facts, public calibration, the evaluation wording and the fixed public design for the later windows. Assume \(P(J=j\mid X)=1/K\) for every \(j\), almost surely. A uniform permutation drawn independently of the public design satisfies this marginal condition. Even indirect information about assignments can invalidate it. Apply the condition in the population being scored, including any selection on successful handoff. The terminal map from bridge to answer is injective given \(X\), with disjoint accepted aliases. Let \(W\) be the merged native weights at the epoch boundary. All later training, routing, decoding and scoring decisions before comparison with the gold key use only \(W,X\) and an exogenous sequence jointly conditionally independent of \(J\) given \(W,X\). In particular, there is no feedback from the sealed scorer. Let \(p\) be the probability of a whole-answer hit over **all** linked origins, counting invalid responses and abstentions as misses.

Writing \(I(J:W\mid X)\) for conditional mutual information in nats,
\[
 p\ \le\ \min\{q_{\rm valid},\ q_{\rm valid}/K+\sqrt{I(J:W\mid X)/2}\}, \tag{25}
\]
where \(q_{\rm valid}\) is the probability that the decoder returns one of the \(K\) valid endpoint classes. Since \(q_{\rm valid}\le1\), replacing it by one also gives an upper bound. If the weight channel is erased so that \(W\perp J\mid X\), then exactly \(p=q_{\rm valid}/K\). Thus the forced-choice or Bayes-optimal erased control has exactly \(1/K\) expected accuracy. Free-form EM can be lower. The population rates imply \(I(J:W\mid X)\ge 2[(p-q_{\rm valid}/K)_+]^2\) in nats.

**Proof.** Introduce the reference law \(Q=P_X P_{J\mid X} P_{W\mid X}\). Under both laws use the same downstream prediction kernel given \((W,X)\). The divergence of the extended laws equals \(D(P\|Q)=I(J:W\mid X)\) by cancellation of the common kernel. Under \(Q\), conditional on \(X\) and the prediction, at most one bridge index matches. Integrating gives \(Q(\mathrm{hit})=q_{\rm valid}/K\), since \((X,W)\) and its prediction kernel have the same marginal law under \(P,Q\). Every hit also belongs to the valid-output event. The hit event changes in probability by at most total variation, which Pinsker bounds by \(\sqrt{D(P\|Q)/2}\). This proves (25). Under erasure the two laws coincide. Rearranging (25) yields the information lower bound.

Disjoint aliases matter even for a uniform prior. If one output matches \(b\) distinct bridges, a constant erased decoder emitting it scores \(b/K\). With disjoint aliases and a nonuniform conditional prior, erasure gives \(\mathbb E_X\sum_j P(J=j\mid X)P(\widehat J=j\mid X)\), with invalid outputs omitted. The same reference-law proof bounds hit probability by \(\mathbb E_X\max_jP(J=j\mid X)+\sqrt{I(J:W\mid X)/2}\). For example, accepting only worlds in which a fixed guess equals the key gives unit hit probability in that selected population even with constant erased weights. A secret-key-dependent native recall screen therefore needs a conditional symmetry argument or explicit accounting of selection. For \(K=1\), \(p=q_{\rm valid}\), information is zero and a deranged donor does not exist.

**Fano refinement.** Replace each abstention or invalid output by an independent uniform in-support guess and let \(e\) be the error probability of this completed decoder. For \(K\ge2\) this gives \(1-e=p+(1-q_{\rm valid})/K\) and
\[
 \log K-h_2(e)-e\log(K-1)\ \le\ I(J:W\mid X), \tag{26}
\]
where \(h_2(e)=-e\log e-(1-e)\log(1-e)\) with the endpoint values defined by continuity. Indeed, the completed decoder is downstream of \((W,X)\). Conditional on its index, \(X\) and the error indicator, the correct index is known on success and has at most \(K-1\) values on failure. The chain rule bounds the remaining conditional entropy by \(h_2(e)+e\log(K-1)\). Subtract from \(H(J\mid X)=\log K\) and apply data processing. Equality is achieved by a symmetric \(K\)-ary channel with uniform errors among the other indices and an identity decoder. For a uniform binary channel with correct probability \(1/2+t\), the information is \(2t^2+O(t^4)\). Thus the square-root constant in (25) is locally sharp.

**Experimental implication.** Before any handoff screen, the runner draws uniform donor permutations until every origin differs from its original assignment. Relabeling the bridge indices preserves this law, hence each key alone has a uniform marginal. Given the original key the donor is supported on the other \(K-1\) bridges at a specified origin. Later workers receive the same public inputs in the intact, donor and erased conditions. Switching the weights alone and scoring each prediction under both keys tests which mapping influences the answer. The bound applies separately to each marginal key before revealing the other. Recovery of either mapping is an empirical question. Origin-level hits within a world can be dependent. A single development permutation can give correlated hits on either side of the forced-choice expectation \(1/K\). Substituting its observed fractions in (25) or (26) gives no population information certificate. Foils and refusal rates are reported separately. [Numerical checks](tests/test_theory_bounds.py) · [Intervention runner](cross_epoch_donor_rem.py)

## Theorem 8. Wake-Delta Contrastive Blind REM Routing Separation Bound

**What is compared.** Fix a fitted Wake intervention, a subject and a bank of \(S\ge1\) public relation probes. At the second hop condition on the actual first-hop history. For relation \(r\), let \(x_r\) be its prompt and \(y_{r,1:T_r}\) its Wake-generated answer content. Teacher-force these **same IDs at the same prefixes** with the edit active (\(w\)) and its native pre-edit values restored (\(0\)). For \(T_r>0\) the paired score in nats per content token is
\[
 d_r=\frac1{T_r}\sum_{t=1}^{T_r}\log
 \frac{p_w(y_{r,t}\mid x_r,y_{r,<t})}{p_0(y_{r,t}\mid x_r,y_{r,<t})}.
 \tag{27}
\]
This is the mean token log likelihood ratio from Theorem 3A. It excludes the terminating token. A separate base generation or a ratio of mean probabilities can give a different ordering.

Use the MQuAKE runner's answer normalizer \(N\). Valid spans terminate on EOS or newline, have nonempty normalized text, and pass the single-line, thinking-tag and abstention checks. For origin \(a\) exclude first-hop candidates with \(N(y)=N(a)\). Given generated bridge \(b\), exclude second-hop candidates with \(N(y)\in\{N(a),N(b)\}\) **before ranking**. The same relation ID may recur if the surface test passes. This rule detects normalized identity and can exclude a genuine self-loop. It uses no gold aliases or path. On remaining candidates with finite statistics, define \(G_r\) by \(H_r\le h,\ M_r\ge m,\ l_r\ge t_0\), where \(H_r,M_r,l_r\) are mean entropy, minimum top-two margin and mean greedy log probability. The defaults are \(0.85,2.5,-0.35\), respectively. For finite measured lift \(\widehat d_r\), the deployed contrastive order minimizes
\[
 \big(\mathbf1_{G_r^c},\ -[\widehat d_r]_+,\ H_r,\ -M_r,\ {\rm ID}_r\big).
 \tag{28}
\]
IDs use string order. Both winners must pass for a dream to be written. Thus a zero lift can still connect an unchanged fact. A positive lift measures a change in model probability. Whether the answer expresses the intended edit is a separate condition.

**Why confidence alone can select stale trivia with probability one.** Consider a correct bridge with two valid, distinct one-token completions under different probes. Give the edited answer Wake probability \(15/16\) and base probability \(1/4\). Give the unchanged rival probability \(255/256\) under both states. Use binary logits at the content position and terminate both spans. Both pass the defaults. The rival has margin \(\log 255>\log 15\), higher log probability and strictly lower entropy because binary entropy decreases above \(1/2\). The confidence selector of Theorem 6 and the MQuAKE entropy-first selector both choose the rival on every such origin. This attains error one. Yet the lifts are \(\log(15/4)\) and zero, so (28) chooses the edit. High rival margin alone does not order entropy in a general vocabulary. In the Qwen3-4B MQuAKE development archive the confidence router selected “Old Trafford” from “Manchester United F.C.” and “University of Toronto” from “Canonical Group”, with minimum margins \(4.5\) and \(2.5\). The archived Wake-on scores establish those choices. The archive contains no paired base scores for estimating (27). [Development observations](results/mquake_qwen3_4b_dev.json)

**Separation.** Consider a hop with a correct incoming history. Suppose a unique intended relation \(r_*\) generated a correct whole span, survived the identity filter and passed \(G_{r_*}\). Suppose \(d_*\ge\delta_{\rm edit}\) and every other passing candidate satisfies \(|d_r|\le\epsilon_{\rm bg}\), with \(\epsilon_{\rm bg}\ge0\). Write \(\widehat d_r=d_r+e_r\). For a noise allowance \(\tau_{\rm noise}\ge0\), suppose \(-e_*\le\tau_{\rm noise}\) and \(e_r-e_*\le\tau_{\rm noise}\) for every passing rival. Then
\[
 \delta_{\rm edit}>\epsilon_{\rm bg}+\tau_{\rm noise}
 \quad\Longrightarrow\quad \text{(28) uniquely selects }r_*
 \text{ on its lift among passing candidates}. \tag{29}
\]
Indeed \(\widehat d_*\ge\delta_{\rm edit}-\tau_{\rm noise}>0\), and \(\widehat d_*-\widehat d_r\ge\delta_{\rm edit}-\epsilon_{\rm bg}-\tau_{\rm noise}>0\). Positive-part clipping preserves this strict lead. The first coordinate of (28) places all failing candidates later. Absolute score errors bounded by \(b\) permit \(\tau_{\rm noise}=2b\). Exact paired logits permit zero measurement noise.

**Checking (29) on a recorded bank.** Hold the generated history, spans and passing set fixed. Once the designated relation has an alias-correct passing span on a correct input, its observed gap is \(\widehat g=\widehat d_*-\max_{r\ne *:\,G_r}|\widehat d_r|\), over eligible passing rivals, with empty maximum zero. A positive value certifies the recorded ranking. If the scores differ from ideal lifts by at most \(b\) each, the corresponding ideal gap is at least \(\widehat g-2b\) by the reverse triangle inequality. For one rival the loss of \(2b\) is attainable. A single recorded bank supplies neither a bound on \(b\) nor logits for an alternative bridge. A negative gap can coexist with a winning edit when a rival has large negative lift. Two-hop admission still requires the other hop to pass, and final paraphrase EM is a separate observation. [Eight-block bank replay](NEURIPS_BESTPAPER_AUDIT.md#smollm2-17b-mquake-eight-block-audit-2026-12-03)

**How slot isolation can supply the drift hypothesis.** At one common prefix let \(z_0\) be the base logits and \(u=z_w-z_0\). The log probability shift for token \(i\) is \(u_i-\log\sum_j p_{0j}e^{u_j}\). Since the log sum lies in \([\min u,\max u]\), the absolute shift is at most \(\max u-\min u\le2\|u\|_\infty\). For an isolated block write \(CP\) as in Theorem 1, assume common input \(h_t\), fixed other inputs and a downstream map that is \(L\)-Lipschitz from Euclidean block output to maximum logit norm. For any orthogonal background projector \(Q\), with \(\|P\|\le1\),
\[
 |d_r|\le\frac{2L}{T_r}\sum_t\|CP h_t\|
 \le\frac{2L\|C\|}{T_r}\sum_t
 \big(\|PQ\|\,\|Qh_t\|+\|(I-Q)h_t\|\big). \tag{30}
\]
The first inequality averages the prefix bounds. The second splits each activation into its two orthogonal components. A hard projection gives zero response when the rival activation lies entirely in the protected span. If downstream attention reads several changed positions, the Lipschitz bound must cover their joint response. At positive ridge, (4) bounds \(\|PQ\|\). For a column-restricted Wake write \(D=DQ_S\), the same first inequality uses \(D h_t=DQ_Sh_t\) as in (5). These are sufficient conditions for \(\epsilon_{\rm bg}\) when they cover **every competing generated span**. For multiple changed blocks, telescope logits over one-block replacements and sum their bounds on the corresponding intermediate inputs. An average sketch response from (1) alone gives no uniform prefix bound, and orthogonality gives no lower bound on the edited answer's lift.

**Finite-sample error and joint false writes.** Let \(g=\delta_{\rm edit}-\epsilon_{\rm bg}>0\). Let \(n\ge1\) and \(\sigma>0\). Conditional on a correct live history and the generated spans and ideal scores of a candidate bank satisfying the availability, admissibility, gate, correctness and true lift hypotheses above, suppose each score error has both one-sided tails bounded by \(\exp[-n x^2/(2\sigma^2)]\) for \(x>0\), uniformly over the candidate bank under this conditioning. For example, this holds when each error averages \(n\) conditionally independent, centered \(\sigma\)-sub-Gaussian errors for a fixed span. The candidates may share errors. If the same randomness selects the span and estimates its lift, fixed-span tails alone do not imply this conditional bound. For example, selecting the larger of two independent fair signed errors raises the probability of a positive error from one half to three quarters. Given a bank satisfying these premises, the conditional misrouting probability is at most
\[
 p_{\rm noise}=\min\{1,\ S\exp[-n g^2/(8\sigma^2)]\}. \tag{31}
\]
If \(e_*>-g/2\) and every rival has \(e_r<g/2\), then the target has positive lift and strictly beats each rival. A union bound on one lower tail and at most \(S-1\) upper tails proves (31), including possible ties in the failure event. For identically zero errors use \(p_{\rm noise}=0\), also in the strict null-threshold diagnostic below. If the intended passing candidate has no passing rival, its conditional ranking error is zero at any finite lift. The runner directly evaluates (27) with finite-precision logits. Its answer tokens are successive conditional observations and do not supply independent score replicates.

At hop \(\ell\), for almost every correct incoming live history, let \(a_\ell\in[0,1]\) upper-bound the conditional probability that any intended-candidate premise fails. These premises include generation, non-echo eligibility, gate passage, semantic correctness and the required true gap. Use the noise envelope conditional on that history and a qualifying bank, and set \(u_\ell=a_\ell+(1-a_\ell)p_{{\rm noise},\ell}\). This bounds the chance of any failure at that hop, including rejection. For a genuinely unchanged connector use a separately verified conditional correct-and-passing bound \(1-u_\ell\) for the actual order (28). For example, if all passing lifts clip to zero, one can count competitors ahead in the confidence tie-break as in (23). For two hops set \(R=(1-u_1)(1-u_2)\). The chain rule gives linked correct-write probability at least \(R\) and linked wrong-write probability at most \(1-R\). Conditional guarantees along correct histories suffice even when the hops share weights and subjects.

On unlinked origins let \(f\) bound the chance that the **whole deployed rule** writes. A distribution-free finite-sample choice for a fixed router and \(m_0>0\) independent identically distributed null origins is \(f=\min\{1,\widehat f+\sqrt{\log(1/\gamma)/(2m_0)}\}\), where \(\widehat f\) is their accepted fraction and \(0<\gamma<1\). The one-sided Hoeffding bound gives coverage at least \(1-\gamma\). Multiple probes on the same origin do not increase \(m_0\). With linked prevalence \(\pi\) and \(\pi R>0\), on that coverage event
\[
 \Pr(\text{false write})\le\pi(1-R)+(1-\pi)f,\qquad
 \Pr(\text{correct chain}\mid\text{write})\ge
 \frac{\pi R}{\pi R+\pi(1-R)+(1-\pi)f}. \tag{32}
\]
This coverage statement treats the linked bounds as given. If they are also estimated, simultaneous coverage of the linked and null bounds is required. The two false-write terms partition by origin class. For precision, substitute the lower bound on correct mass and upper bound on false mass in their ratio. For the distinct diagnostic event that a null candidate exceeds a **strict lift threshold** \(t>\epsilon_{\rm bg}\), the same upper-tail argument gives \(\Pr(\exists r:\widehat d_r>t)\le\min\{1,S\exp[-n(t-\epsilon_{\rm bg})^2/(2\sigma^2)]\}\) if all null lifts and errors obey the stated bounds. The deployed acceptance rule imposes no such threshold. Even with exact zero drift it can write on every null origin if both fallback winners pass.

**Sharp boundaries.** With two passing candidates choose \(d_r=\epsilon_{\rm bg}\), \(d_*=\epsilon_{\rm bg}+2b\), \(e_r=b\), and \(e_*=-b\). Measured lifts tie and the lower-entropy rival can win. At any smaller gap the rival can win, including by a tie after clipping. With only pairwise error control, a common negative offset can clip both scores to zero. If the base already encodes the edited answer and Wake leaves its probability unchanged, its lift is zero even with perfect generation. More generally, \(d_r\le -T_r^{-1}\sum_t\log p_0(y_{r,t}\mid x_r,y_{r,<t})\) because each Wake log probability is at most zero. A base probability near one at every content position limits the possible lift. If interference raises a rival's lift above the target's positive lift, the rival wins despite the target passing. The equality witness saturates the ranking gap in (29). Tightness of the network response bound in (30) is a separate question. Neither blind ranking nor this bound implies downstream consolidation or exact-match retention. [Paired scorer and router](mquake_real_rem.py) · [Numerical checks](tests/test_theory_bounds.py)

### Corollary 8.1 (Routing under changes in pretrained confidence)

Consider a family of candidate banks indexed by \(s\), on the same correct incoming history with the same designated relation. In each bank its alias-correct span must be eligible and passing. Write \(P_s\) for the set of other eligible passing relations. The intended relation wins on lift alone at every \(s\) if
\[
 [\widehat d_{*,s}]_+ >
 \max_{r\in P_s}[\widehat d_{r,s}]_+
 \qquad\text{whenever }P_s\ne\varnothing .
\]
For a nonempty rival set this is also necessary for a *strict first-place lift*. With no passing rival the intended relation wins at any finite lift. Uniform bounds as in (29), with \(\inf_s\delta_{{\rm edit},s}>\sup_s(\epsilon_{{\rm bg},s}+\tau_{{\rm noise},s})\), suffice. In particular the decision can be invariant to arbitrarily large pretrained rival margins \(\mu_{\rm bg}\). Those margins do not enter the strict comparison. The claim concerns a routing decision conditional on these premises. Changing models can change the proposals, gates and paired lifts themselves.

**Proof and boundary.** Restrict (28) to passing candidates. Its first varying coordinate is the negative clipped lift, giving the stated equivalence and the empty-set case. Equation (29) gives the uniform sufficient condition. For one binary content token followed by fixed termination, let the edited Wake probability be \(15/16\) and its base probability \((15/16)e^{-d}\), with \(d>0\). Give an unchanged rival base and Wake probability \(\sigma(\mu_{\rm bg})\), where \(\sigma(x)=1/(1+e^{-x})\). For every finite \(\mu_{\rm bg}>\log 15\) both pass the defaults. Margin-first chooses the rival, while the paired lifts \(d,0\) choose the edit. For a sharp equality witness keep the Wake distributions but set each base probability to its Wake value times \(e^{-d}\). The lifts tie exactly and (28) selects the lower-entropy rival. More generally, a fixed added binary logit \(u>0\) gives lift \(\log\sigma(x+u)-\log\sigma(x)\), with derivative \(\sigma(x)-\sigma(x+u)<0\) and limit zero as \(x\) tends to infinity. Thus a fixed logit intervention does not guarantee a fixed lift across scales.

**What paired telemetry identifies.** The mean base log probability in (27) fixes the content path probability \(p=\exp(T_r\bar l_0)\). Each base token probability along that path is at least \(p\), since all other factors are at most one. When \(p>1/2\), each content token is therefore strictly base-greedy and its base top-two margin is at least \(\log(p/(1-p))\) for \(p<1\). This certifies content only. The runner excludes termination. Even for a single token of probability \(p\), concentrating the residual on one rival or splitting it equally over two gives margins \(\log(p/(1-p))\) and \(\log(2p/(1-p))\) with identical paired scores. Archived Wake-on margins and average base log probabilities alone cannot recover the exact base margin distribution. [Cross-family archive comparison](NEURIPS_BESTPAPER_AUDIT.md#cross-family-routing-and-cross-epoch-calibration-2026-12-03)

## Theorem 9. Unified multi-epoch stability-composition retention law

Fix a prompt and the complete token sequence produced by greedy decoding at the merged Cycle 2 checkpoint, including its terminating decision. A deterministic length cap needs decisions only through its last emitted token. Compare all eligible rivals on each fixed prefix using the scores that actually determine greedy selection. Assume at least one comparison exists and the same admissible tokens and finite comparison scores apply at every checkpoint. A forced singleton choice contributes no comparison. Keep the tokenizer, prompt, decoding rule, cap and tie order fixed. For each prefix of that sequence and each rival token, let \(i\) index the comparison, and let \(g_{t,i}\) be the chosen token's logit minus the rival's logit at checkpoint \(t\), evaluated on that same prefix even if decoding has since diverged. Set \(M_t=\min_i g_{t,i}\). A strict \(M_2>0\) covers every token decision needed to reproduce the answer. A bridge-discovery margin measured before consolidation is a different quantity.

**Exact loss and projected update budget.** Let \(T=2+K\) with \(K\ge0\). Write \(d_{k,i}=g_{k-1,i}-g_{k,i}\). At every checkpoint \(2\le t\le T\) the exact margin loss is
\[
 M_2-M_t=\max_i\left[\sum_{k=3}^{t}d_{k,i}-(g_{2,i}-M_2)\right]. \tag{33}
\]
This identity allows the closest rival and the weakest prefix to change. To bound the unknown \(d_{k,i}\), suppose every changed native matrix \(j\) in window \(k\) obeys
\[
 W_{k,j}-W_{k-1,j}=C_{k,j}P_{k,j}+E_{k,j}.
\]
Here \(C_{k,j}\) is the unprojected adapter update, \(P_{k,j}\) is the right contraction of Theorem 1, and \(E_{k,j}\) is the discrepancy between the stored increment and the ideal projected write. This comparison uses consecutive committed checkpoints after temporary Wake edits have been undone or included in the increment. Include every other lasting change in the comparison or bound its additional absolute logit-gap change by \(a_{k,i}\ge0\). This allowance also includes forward arithmetic if actual inference uses rounded matrix outputs.

Replace the matrices one at a time in a fixed order. For comparison \(i\), let \(H_{k,j,i}\) contain the block inputs as columns at **all** prefix positions read downstream, using the intermediate network at this replacement. The two networks in a single replacement have the same inputs to that matrix. Assume the downstream scalar logit gap changes by at most \(L_{k,j,i}\) times the Frobenius change of its block outputs on that pair. For a reused matrix, telescope its occurrences and charge each occurrence. An infinity-norm bound on the full logit change gives a gap bound with twice its Lipschitz constant. Define \(h_{k,j,i}=\|H_{k,j,i}\|_F\) and \(\rho_{k,j,i}=\|P_{k,j}H_{k,j,i}\|_F/h_{k,j,i}\), taking the ratio as zero for zero input. Put
\[
 b_{k,i}=a_{k,i}+\sum_j L_{k,j,i}h_{k,j,i}
       \big(\rho_{k,j,i}\|C_{k,j}\|+\|E_{k,j}\|\big).
\]
Then
\[
 M_t\ \ge\ \min_i\left(g_{2,i}-\sum_{k=3}^{t}b_{k,i}\right).
 \tag{34}
\]
In particular suppose \(a_{k,i}=0\), \(L_{k,j,i}h_{k,j,i}\le G\), \(\rho_{k,j,i}\le\rho_{\rm mem}\), \(\sum_j\|C_{k,j}\|\le B_k\), and \(\sum_j\|E_{k,j}\|\le\epsilon_q\) in each window. The last two budgets sum operator norms over **all** replaced matrices. In logit-margin units the resulting bound is
\[
 M_2-M_{2+K}\ \le\ D_K
   :=G\left(\rho_{\rm mem}\sum_{k=3}^{2+K}B_k+K\epsilon_q\right).
 \tag{35}
\]
If \(M_2>D_K\), every greedy token, including termination, survives at **every merged checkpoint** through Cycle \(T\). The sharper sufficient test is \(g_{2,i}>\sum_{k=3}^{T}b_{k,i}\) for every \(i\). For constant \(B_k=B\) and positive \(G(\rho_{\rm mem}B+\epsilon_q)\), every integer \(K<M_2/[G(\rho_{\rm mem}B+\epsilon_q)]\) is certified. Zero cost protects any initially strict margin for arbitrarily many such windows.

**Proof.** Telescope each gap on its fixed prefix and take the minimum. Subtracting that minimum from \(M_2\) gives (33). For exact linear evaluation of the stored matrices, the block output difference at one replacement is exactly \((C_{k,j}P_{k,j}+E_{k,j})H_{k,j,i}\). Its Frobenius norm is at most \(\|C_{k,j}\|\|P_{k,j}H_{k,j,i}\|_F+\|E_{k,j}\|h_{k,j,i}\). Apply the downstream gap bound at this replacement and telescope the hybrid networks to obtain \(|d_{k,i}|\le b_{k,i}\). This proves (34) and (35) by summation. All budget terms are nonnegative, so the terminal budget bounds every earlier partial budget. Positive gaps preserve the first greedy decision, then the next decision on the identical prefix, and finally the stop. The induction applies separately at each checkpoint. For fixed tie priority the exact condition at each comparison is \(g_{t,i}>0\) against a rival preferred on equality, and \(g_{t,i}\ge0\) against every other rival. The strict sufficient certificate needs no tie information. Aligned adverse shifts can add coherently across windows. The expected squared-response law (16) alone gives no smaller deterministic margin budget.

**Memory coverage and native rounding.** Let \(\Pi\) project onto the retained protection basis, including any retained \(V_{\rm mem}\), and let \(r\) be the largest residual ridge factor on that span. For nonzero \(H\), write \(u=\|(I-\Pi)H\|_F/\|H\|_F\). Orthogonality of the two components gives \(\rho^2\le r^2(1-u^2)+u^2\), the prefix version of (4). Thus a fully covered circuit has \(\rho\le r\), while an uncovered prefix can have \(\rho=1\) even with a large sketch. Coverage must hold on the actual hybrid inputs throughout the windows.

For a BF16 merge let \(Y=W+CP\) in exact arithmetic and let \(\widehat Y\) be the computed input to the native cast. If each entry rounds to nearest between finite adjacent representable values at spacing \(s_{ab}\), take \(s_{ab}=0\) for an exactly representable input. Then
\[
 \|E\|=\|\mathrm{BF16}(\widehat Y)-Y\|
 \le \|\widehat Y-Y\|+\tfrac12\|(s_{ab})\|_F .
\]
This follows by bounding each casting error and using the Frobenius bound on its operator norm. The first term includes projection and accumulation arithmetic. Half the local spacing assumes finite bracketing values and round-to-nearest, including subnormal values if supported. Overflow or flushing a nonzero subnormal to zero requires the actual cast error or a separate bound. The quantization term in (35) is an allowance that can remain at zero ridge. It can vanish on an exact merge. Its size depends on the stored weights and their spacing. Within a normal BF16 binade \([2^e,2^{e+1})\) the upward spacing is \(2^{e-7}\). The predecessor gap at the lower endpoint can be smaller, so use the adjacent pair actually bracketing the cast input.

A native forward pass introduces a separate error even when both stored matrices are exact. For each hybrid replacement at common input \(H\), define
\[
 R^{\rm eval}=\big({\rm fl}(W_{\rm new}H)-{\rm fl}(W_{\rm old}H)\big)-(W_{\rm new}-W_{\rm old})H .
\]
Interpret the outer differences here in real arithmetic. By the triangle inequality include \(\sum_j L_{k,j,i}\|R^{\rm eval}_{k,j,i}\|_F\) in \(a_{k,i}\). Equation (34) then covers the actual gap. Equation (35) assumes this extra cost vanishes or, with a separate allowance, add \(\sum_k\max_i a_{k,i}\) to its right side. For example BF16 rows \((1,1+2^{-7})\) and \((1,1+2^{-6})\) on input \((1,1)^\top\) give a real output change of \(2^{-7}\). Under round-to-nearest-even the native outputs differ by \(2^{-6}\). Both weight rows are representable exactly.

**Sharpness and boundary failure.** For a unit scalar circuit input, a unit-gain target gap against a fixed rival, \(P=\rho_{\rm mem}\), \(C_k=-B_k\) and \(E_k=-\epsilon_q\), equality holds in (35) for the bounded-error model. In exact arithmetic, if the memory direction is unprotected, take \(P=1\), \(E_k=0\) and \(B_k=B>0\). The margin is exactly \(M_2-KB\). A rival favored on ties first wins at \(K=\lceil M_2/B\rceil\), and a strict reversal occurs at \(\lfloor M_2/B\rfloor+1\). This works for arbitrarily small \(B\).

Rounding alone can also attain the boundary in an actual BF16 merge. Take one row \(W=(1,1+2a)\), \(a=2^{-8}\), input \(h=(1,1)^\top\), and protect its span exactly. The write \((a,-a)\) has zero response on \(h\). Both sums equal the midpoint \(1+a\) and round to \(1\) under ties-to-even, so \(E=(-a,-a)\). The gap against a fixed rival loses exactly \(2a=\|h\|\|E\|\). For exact linear evaluation of these stored weights a fixed output bias can set \(M_2=2a\) for a tie or \(0<M_2<2a\) for a strict reversal. A budget at or above the initial margin permits failure. It does not force a loss for favorable writes.

**Composition with the epoch boundary.** Under the conditional uniformity and sealed-channel hypotheses of Theorem 7, write \(K_{\rm bridge}\ge2\) for the number of possible bridges, \(A_t\) for a correct whole answer and \(p_t=\Pr(A_t)\). The comparison uses the same secret key and wording across checkpoints. Let \(U\) collect the entire remaining downstream input and randomness sequence outside \(X\), including any exogenous simulation seeds. Require \(U\perp J\mid(W,X)\), with all later states computed from \((W,X,U)\). Windows may depend on one another. Independence of each exogenous coordinate separately would allow their joint values to reveal the key. With a valid budget \(D_K\) for each realized answer (possibly dependent on that answer),
\[
 \Pr(A_2,\ M_2>D_K)
 \ \le\ \Pr\!\left(\bigcap_{t=2}^{T} A_t\right)
 \ \le\ p_T
 \ \le\ \min\{q_T,\ q_T/K_{\rm bridge}+\sqrt{I(J:W\mid X)/2}\}. \tag{36}
\]
Here \(q_T\) is the terminal valid-output probability. The left inclusion follows by greedy preservation of the particular correct sequence, even if other aliases would also score. The right inequality is (25) applied to the terminal prediction. No independence between initial success and subsequent drift is needed. Under erasure \(p_T=\Pr(\text{valid terminal class})/K_{\rm bridge}\). Perfect retention can preserve a lucky initial guess.

For a fixed panel of \(n_2>0\) initial hits, a common budget \(D_K\) gives a directly testable survival curve. The fraction correct at every checkpoint is at least \(n_2^{-1}\sum_{o:A_{2,o}}\mathbf{1}\{M_{2,o}>D_K\}\). This follows by counting the left inclusion in (36), with no sampling assumption. Conversely, for an initial hit lost at \(T\), take its first divergent greedy decision and the rival selected there. Both decoders reached the same prefix. At that comparison \(g_{T,i}\le0\), so the adverse drift obeys \(\sum_{k=3}^{T}d_{k,i}\ge g_{2,i}\). A measured loss on an origin with a strictly positive certified lower margin would therefore falsify at least one of the budget or decoding assumptions.

**Wave 6A check.** The SmolLM2 v1.2 pilot in one development world measured the same origins at Cycles 2 and 5, separated by three windows of 250 unrelated writes. Among Cycle 2 hits, intact original-keyed answers survived to Cycle 5 on 2/4 direct prompts and 2/3 paraphrases. Donor-keyed answers in the swap arm survived on 2/7 and 5/7, respectively. Only the two endpoints were scored. The runner reused a public background basis. The archive supplies neither the post-merge answer-prefix gap budgets nor a measurement of dedicated memory coverage. These counts measure endpoint survival. Testing (34) as an explanation for individual losses requires the post-Cycle-2 answer and stop margins, subsequent hybrid-input coverage, merge errors and downstream gains. [Pilot observations](results/cross_epoch_donor_smollm2_1_7b_pilot_v12.json) · [Numerical checks](tests/test_theory_bounds.py)
