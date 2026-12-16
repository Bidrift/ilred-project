# D3. Correcting a spectral approximation after vertex deletion

Can edges that are about to disappear help track the leading spectral subspace of a graph? We extend the restricted basis with directions derived from these edges. The starting point is the growing-graph problem in [Deng et al. (2024)](https://doi.org/10.1109/TSP.2024.3438676). D3 follows the team guide, page 11. The experiment isolates deletion by initializing with exact eigenpairs.

## Algorithm and notation

Permute retained vertices first. Write

$$
A=\begin{pmatrix} B&C\\C^T&H\end{pmatrix},\qquad
Q=\begin{pmatrix} U\\D\end{pmatrix},\qquad Q^TQ=I_r.
$$

There are $m$ retained vertices and $b$ deleted vertices. Before discarding the deleted columns, compute $CD$. Use a thin SVD to form $X=\mathrm{orth}(U)$ and $Z=\mathrm{orth}([X,CD])$. Solve the symmetric eigenproblem for $Z^TBZ$, select $K$ values of largest magnitude and lift their vectors by multiplying by $Z$. The baseline uses $X$ in place of $Z$. The result approximates the principal submatrix B. A recomputed graph Laplacian would require additional degree corrections.

## D3.1. Low-rank residual

**L1.** The top block of $AQ=Q\Lambda$ is $BU+CD=U\Lambda$. Each column of C contains the retained connections of one removed vertex, so $CD$ is a sum of $b$ outer products.

**L2.** Set $s=\mathrm{rank}(U)$, $T=U^\dagger X$ and $P=XX^T$. Then $UT=X$ and $(I-P)U=0$. Hence

$$
R=BX-X(X^TBX)=(I-P)BUT=-(I-P)CDT.
$$

The rank is bounded by the inner dimension $b$, the column count $s\le r$ and the rank $m-s$ of the projector. Thus $\mathrm{rank}(R)\le\min(b,r,m-s)$. Both terms of $-CDT+PCDT$ lie in the expanded space.

**L3.** For $AQ=Q\Lambda+E$ the omitted term is $(I-P)E_{\rm ret}T$. Its spectral norm is at most $\|E_{\rm ret}\|_2\|T\|_2$ by contractivity and submultiplicativity. The norm of the chosen T is the reciprocal of the smallest retained positive singular value of U when $s>0$. Nearly dependent directions can amplify the error. The implementation uses a numerical SVD cutoff.

## D3.2. Krylov interpretation

**L1.** For exact pairs, $BX=U\Lambda T-CDT$, so every column of $BX$ lies in the expanded space. For full column rank T is invertible, giving $CD=U\Lambda-BXT^{-1}$ and the reverse inclusion. Thus the expanded space is the second block Krylov space. Even for rank loss one can write $U=X(X^TU)$, hence $CD=U\Lambda-BX(X^TU)$ for exact pairs. Approximate pairs can break this equality.

**L2.** Choose an equivalent orthogonal basis $[X,W]$ of the expanded space. The four projected blocks are $X^T(BX),X^T(BW),W^T(BX),W^T(BW)$. For exact pairs $BX=(U\Lambda-CD)T$. Our dense implementation forms the projection directly, including for approximate input.

**L3.** For algebraically descending values the ith Ritz value is the maximum over i-dimensional subspaces of the trial space of the minimum unit-vector Rayleigh quotient. Enlarging the trial space enlarges the feasible set. Therefore $\theta_i(X)\le\theta_i(Z)\le\lambda_i(B)$ for $i\le s$. This argument does not order signed Ritz values sorted by magnitude or guarantee an improvement in subspace angles.

## D3.3. Hub deletion and limits

**L1.** Since $U^TU=I-D^TD$, full column rank gives $\sigma_{\min}(U)^2=1-\|D\|_2^2$. For $X=UT$ orthonormal, $T^{-1}$ has the singular values of U. Consequently

$$
\|T\|_2=(1-\|D\|_2^2)^{-1/2},\qquad
\|R\|_2\le\frac{\|C\|_2\|D\|_2}{\sqrt{1-\|D\|_2^2}}.
$$

High degree alone does not determine the size of D.

**L2.** Let $V_\perp$ contain orthonormal unwanted eigenvectors of B with eigenvalues $\mu_i$. For orthonormal Y, diagonal $\Theta$ and $L=BY-Y\Theta$, entry $(i,j)$ of $V_\perp^TL$ equals $(\mu_i-\theta_j)(V_\perp^TY)_{ij}$. If all such gaps have magnitude at least $\delta>0$, squaring and summing gives

$$
\|\sin\Phi\|_F=\|V_\perp^TY\|_F\le\|V_\perp^TL\|_F/\delta\le\|L\|_F/\delta
$$

for the target subspace of the same dimension as Y.

**L3.** Consider two disjoint edges with weights 3 and 2. Start with the eigenvector $(1,1,0,0)^T/\sqrt2$ for eigenvalue 3. Delete vertex 1. The restriction still has rank one but now spans the isolated vertex. Both CD and the residual lie in that space (the residual vanishes). The Ritz value is zero while the other edge has eigenvalues 2 and −2. The unwanted spectrum includes zero, violating the separation hypothesis. Enrichment from outside the current space or a restart is necessary.

## Experiments

Use 20 subsets of 240 Digits samples, seeds 42–61, pixels divided by 16 and Gaussian weights $\exp(-\|x_i-x_j\|^2/10)$ as in D5.1. Initialize with 12 true eigenpairs. Each deletion starts from the same original graph within a seed. Use a random permutation with seed increased by 1000. For hubs take the eight largest row sums (constant diagonal). Reference vectors are the six leading eigenvectors by magnitude from a fresh dense eigendecomposition of B.

1. For 1, 4 and 16 deletions the residual ranks were 1, 4 and 12 on every seed (absolute cutoff $10^{-10}$). Maximum relative leakage $\|(I-ZZ^T)R\|_F/\|R\|_F$ was $1.68\cdot10^{-12}$ or less.
2. For eight random deletions the mean sine of the largest principal angle fell from 0.018549 to 0.001859.
3. For eight hubs it fell from 0.013560 to 0.001430. Both comparisons improved on 20/20 seeds. Hubs were not harder on average in this kernel.

![Residual ranks and paired subspace errors](d3.png)

The experiment measures accuracy. With $\ell\le r+\min(b,r)$ basis vectors, dense projection costs $O(m^2\ell+m\ell^2)$ and the small solve costs $O(\ell^3)$. The code stores B and performs no timing comparison. The observations do not establish a speedup or a guarantee for approximate ILRED input.

## Reproduction

From the repository root with the dependencies in requirements.txt and optional matplotlib for the figure:

~~~bash
python -m d3.experiment
python -m pytest d3 -q
python -m d3.plot
~~~

An existing scikit-learn digits.csv.gz can also be supplied with the --digits option. The CSV records each seed. To connect an existing basis, pass the matrix before deletion, its n-by-r basis, current zero-based indices and desired output rank:

~~~python
from d3 import delete_vertices
Y, theta = delete_vertices(A, Q, deleted=[0, 3], k=6)
~~~

The returned columns follow the original order of surviving vertices. If fewer than k directions survive, the function raises ValueError. For adaptive rank selection, use spaces and ritz with all available directions, then pass the signed Ritz values and squared Frobenius norm of B to the rank selector.

## Experiment 4. ILRED-BASIC and ILRED-FAST followed by D3

From the repository root run `python -m d3.integration`, then `python -m d3.plot_integration`.
The first command also accepts `--digits PATH` for the scikit-learn digits.csv.gz file.
Use `python -m pytest d3 -q` for tests.

For each of the same 20 Digits subsets (seeds 42–61), initialize 12 eigenpairs
on the first 232 samples. Append eight samples sequentially using the repository
implementations of BASIC and FAST with their default thresholds. Reconstruct the
FAST basis from its factors. For each updated basis, independently delete eight
random vertices or eight hubs from the full 240-vertex kernel, using exactly the
same indices as in D3.2 and D3.3. Apply Rayleigh–Ritz with six output vectors in
both spaces. The reference is a fresh eigendecomposition of the retained kernel.

| Input | Deletion | Mean sin(max angle), X | Mean sin(max angle), Z | Reduction | Improved |
|---|---|---:|---:|---:|---:|
| BASIC | Random | 0.015638 | 0.003406 | 78.2% | 20/20 |
| FAST | Random | 0.015638 | 0.003406 | 78.2% | 20/20 |
| BASIC | Hubs | 0.012323 | 0.003366 | 72.7% | 20/20 |
| FAST | Hubs | 0.012323 | 0.003366 | 72.7% | 20/20 |

Reduction is 100 times one minus the ratio of the two means. The 80 rows in
integration.csv represent paired evaluations on 20 subsets. See integration_summary.csv
for aggregates. BASIC and FAST agreed to numerical precision on these metrics.
The stored rank grew from 12 to 20 in every run. The expanded dimension was 27 or 28.
D3.2–3.3 used 12 exact input directions, so the change in reduction cannot be
attributed solely to approximate input. This experiment evaluates accuracy only.

![Paired errors after ILRED updates](integration.png)
