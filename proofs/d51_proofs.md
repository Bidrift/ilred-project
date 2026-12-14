# D5.1 — Recovering the projection after deletion

This file contains the three proof exercises for team member 1.

## Notation

Partition the symmetric matrix and retained eigenspace as

\[
A=\begin{bmatrix}B&C\\C^T&H\end{bmatrix},\qquad
Q=\begin{bmatrix}U\\D\end{bmatrix}.
\]

Let the previously stored projected matrix be

\[
\Lambda=Q^TAQ.
\]

The goal is to recover the projection of the retained principal block \(B\)
without directly forming \(U^TBU\) in the update formula.

## D5.1 — L1: Recovering the projection without B

By block multiplication,

\[
\begin{aligned}
Q^TAQ
&=\begin{bmatrix}U^T&D^T\end{bmatrix}
  \begin{bmatrix}B&C\\C^T&H\end{bmatrix}
  \begin{bmatrix}U\\D\end{bmatrix}\\
&=U^TBU+U^TCD+D^TC^TU+D^THD.
\end{aligned}
\]

Since \(\Lambda=Q^TAQ\), define \(J=U^TCD\). Then
\(J^T=D^TC^TU\), so rearranging gives

\[
\boxed{G=U^TBU=\Lambda-J-J^T-D^THD.}
\]

Thus the small projected matrix \(G\) can be recovered using the old
projection and the blocks involving deleted vertices. The update expression
does not require direct access to \(B\).

## D5.1 — L2: SVD orthonormalization and the reduced projection

Take a compact SVD of \(U\), retaining only the positive singular values:

\[
U=Z_s S V^T,
\]

where \(Z_s^TZ_s=I\), \(V^TV=I\), and S is diagonal with positive entries. Define

\[
T=VS^{-1},\qquad Z=UT.
\]

Then

\[
Z=Z_sSV^TVS^{-1}=Z_s,
\]

because \(V^TV=I\). Consequently,

\[
\boxed{Z^TZ=I.}
\]

Using the identity from L1,

\[
\begin{aligned}
Z^TBZ
&=(UT)^TB(UT)\\
&=T^T(U^TBU)T\\
&=\boxed{T^TGT}.
\end{aligned}
\]

Therefore, the SVD restores an orthonormal basis and converts the projected eigenproblem to the small symmetric matrix \(T^TGT\).

## D5.1 — L3: The diagonal projection invariant

Let the symmetric eigendecomposition of the reduced matrix be

\[
T^TGT=R\Theta R^T,
\]

where R is orthogonal and Theta is diagonal. Define the lifted Ritz basis

\[
Q'=ZR.
\]

Then

\[
\begin{aligned}
Q'^TBQ'
&=R^TZ^TBZR\\
&=R^T(T^TGT)R\\
&=R^T(R\Theta R^T)R\\
&=\boxed{\Theta}.
\end{aligned}
\]

Thus the lifted basis has the diagonal projection Theta. If only a subset of columns of R is retained, let \(R_K\) contain those columns and \(\Theta_K\) the corresponding principal diagonal block. The same calculation gives

\[
(ZR_K)^TB(ZR_K)=R_K^T(T^TGT)R_K=\Theta_K.
\]

Hence any selected subset of the Ritz vectors preserves the diagonal projection invariant.

## Numerical checks used in the implementation

The implementation checks the following identities numerically:

1. Projection recovery: \(G_{\rm update}\approx U^TBU\).
2. SVD transform: \(UT\approx Z\).
3. Orthonormality: \(Z^TZ\approx I\).
4. Ritz projection: \(Q'^TBQ'\approx\Theta\).

The direct products involving B are validation references only; the projection-update function itself does not receive B.
