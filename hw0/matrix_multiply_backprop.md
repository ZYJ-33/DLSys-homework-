# Matrix Multiply Backprop

This note explains why the gradient rules for a matrix product look like

```math
dA = dZ B^T
```

and

```math
dB = A^T dZ
```

when

```math
Z = AB.
```

The goal is to make the indexing and the shapes explicit.

## 1. Shapes

Let:

- `A` have shape `(m, n)`
- `B` have shape `(n, p)`
- `Z = AB` have shape `(m, p)`

So each entry of `Z` is:

```math
Z_{i,j} = \sum_{k=1}^{n} A_{i,k} B_{k,j}
```

## 2. Why the derivative is not just a transpose

People often say:

- `dZ / dA = B^T`
- `dZ / dB = A^T`

This is a shorthand, but it hides an important detail:

- `Z` is a matrix
- `A` is a matrix
- the full derivative is a large Jacobian

So the exact derivative is not literally just a small matrix.

What backprop actually uses is:

- an upstream gradient `dZ`
- a local linear rule for how changes in `A` or `B` change `Z`

That is why the final formulas become:

```math
dA = dZ B^T
```

and

```math
dB = A^T dZ
```

## 3. Start with one entry

Take one output entry:

```math
Z_{i,j} = \sum_{k=1}^{n} A_{i,k} B_{k,j}
```

Now ask:

- if I change `A_{i,k}`, how does `Z_{i,j}` change?
- if I change `B_{k,j}`, how does `Z_{i,j}` change?

### Derivative with respect to `A`

Fix `i` and `j`.

Only the row `i` of `A` affects `Z_{i,j}`.

For one specific element `A_{r,s}`:

```math
\frac{\partial Z_{i,j}}{\partial A_{r,s}}
=
\begin{cases}
B_{s,j}, & r=i \\
0, & r \neq i
\end{cases}
```

Why?

Because `A_{r,s}` appears only in the term with `i=r`, and inside that term it is multiplied by `B_{s,j}`.

### Derivative with respect to `B`

Similarly, for one element `B_{r,s}`:

```math
\frac{\partial Z_{i,j}}{\partial B_{r,s}}
=
\begin{cases}
A_{i,r}, & s=j \\
0, & s \neq j
\end{cases}
```

So each output entry depends only on one row of `A` and one column of `B`.

## 4. Chain rule for the loss

Suppose the loss is `L`, and we already know the gradient with respect to `Z`:

```math
G_{i,j} = \frac{\partial L}{\partial Z_{i,j}}
```

This `G` has the same shape as `Z`, so `G` is `(m, p)`.

Now compute the gradient with respect to `A`.

For one entry `A_{r,s}`:

```math
\frac{\partial L}{\partial A_{r,s}}
= \sum_{i=1}^{m}\sum_{j=1}^{p}
\frac{\partial L}{\partial Z_{i,j}}
\frac{\partial Z_{i,j}}{\partial A_{r,s}}
```

From the derivative above, only the terms with `i=r` survive:

```math
\frac{\partial L}{\partial A_{r,s}}
= \sum_{j=1}^{p} G_{r,j} B_{s,j}
```

That is exactly the `(r, s)` entry of `G B^T`, because:

```math
(G B^T)_{r,s} = \sum_{j=1}^{p} G_{r,j} B^T_{j,s}
= \sum_{j=1}^{p} G_{r,j} B_{s,j}
```

So:

```math
dA = G B^T
```

## 5. Gradient with respect to B

Now do the same for `B_{r,s}`:

```math
\frac{\partial L}{\partial B_{r,s}}
= \sum_{i=1}^{m}\sum_{j=1}^{p}
\frac{\partial L}{\partial Z_{i,j}}
\frac{\partial Z_{i,j}}{\partial B_{r,s}}
```

Only the terms with `j=s` survive:

```math
\frac{\partial L}{\partial B_{r,s}}
= \sum_{i=1}^{m} G_{i,s} A_{i,r}
```

This is exactly the `(r, s)` entry of `A^T G`:

```math
(A^T G)_{r,s} = \sum_{i=1}^{m} A^T_{r,i} G_{i,s}
= \sum_{i=1}^{m} A_{i,r} G_{i,s}
```

So:

```math
dB = A^T G
```

## 6. Final backprop rules

For

```math
Z = AB
```

and upstream gradient

```math
G = \frac{\partial L}{\partial Z},
```

the gradients are:

```math
dA = G B^T
```

```math
dB = A^T G
```

These are the formulas you use in code.

## 7. Shape check

- `A` is `(m, n)`
- `B` is `(n, p)`
- `G` is `(m, p)`
- `dA = G B^T` is `(m, n)`
- `dB = A^T G` is `(n, p)`

The shapes match the original matrices.

## 8. Small intuition

Each element of `A` affects one row of `Z`.
Each element of `B` affects one column of `Z`.

That is why:

- the gradient for `A` uses `B^T`
- the gradient for `B` uses `A^T`

The transpose appears because matrix multiplication sums across the shared dimension.

