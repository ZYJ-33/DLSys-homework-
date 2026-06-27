# Summation and Broadcast

Summation and broadcast are inverse-style operations in deep learning.
They are not perfect algebraic inverses in every case, but they are
backward-pass counterparts in many tensor graphs.

## Core idea

- `summation` reduces dimensions by adding values together.
- `broadcast_to` expands a smaller tensor to a bigger shape by repeating
  values along dimensions of size 1.
- In backprop, if a tensor was broadcast in the forward pass, the gradient
  usually needs to be summed back along the broadcasted axes.

## Example 1: summing a matrix

Suppose

```text
A = [[1, 2, 3],
     [4, 5, 6]]
```

Shape: `(2, 3)`

If we sum over `axis=0`, we add the rows together:

```text
sum(A, axis=0) = [1+4, 2+5, 3+6] = [5, 7, 9]
```

Shape becomes `(3,)`.

If we sum over `axis=1`, we add each row:

```text
sum(A, axis=1) = [1+2+3, 4+5+6] = [6, 15]
```

Shape becomes `(2,)`.

If we sum over all axes, we get one scalar:

```text
sum(A) = 21
```

## Example 2: broadcasting a vector

Take

```text
b = [10, 20, 30]
```

Shape: `(3,)`

Broadcasting it to shape `(2, 3)` means:

```text
[[10, 20, 30],
 [10, 20, 30]]
```

The same values are reused across the new leading axis.

## Example 3: broadcast then sum in backward

Suppose a vector `b` of shape `(3,)` is broadcast to `(2, 3)` and used in a
loss.

Forward:

```text
b -> [[10, 20, 30],
      [10, 20, 30]]
```

Now imagine the gradient arriving from above is:

```text
g = [[1, 1, 1],
     [2, 2, 2]]
```

To get the gradient with respect to `b`, we sum over the broadcasted axis:

```text
grad_b = [1+2, 1+2, 1+2] = [3, 3, 3]
```

That is exactly why broadcast and summation appear as reverse operations in
autograd.

## Example 4: broadcasting a `(4, 1, 6)` tensor

Let

```text
x.shape = (4, 1, 6)
```

Broadcast to `(4, 3, 6)` means the middle axis is expanded from size `1` to
size `3`:

```text
For each fixed (i, k), the value x[i, 0, k] is copied to:
x[i, 0, k], x[i, 1, k], x[i, 2, k]
```

So each original value contributes to 3 positions in the output.

Backward:

```text
out_grad.shape = (4, 3, 6)
```

To recover the gradient for `x`, sum over axis `1`:

```text
grad_x.shape = (4, 1, 6)
```

## Why reshape is needed in backward

If summation removed an axis, the gradient coming back must often be reshaped
so it can be broadcast again.

Example:

- Input shape: `(2, 3, 4)`
- Summation over `axis=1`
- Output shape: `(2, 4)`

In backward, the upstream gradient has shape `(2, 4)`.
Before broadcasting it back to `(2, 3, 4)`, you need to insert a singleton
dimension so it becomes `(2, 1, 4)`.

Then broadcasting can expand that `1` to `3`.

## Short rule of thumb

- `summation` removes repeated information
- `broadcast_to` repeats information
- backward of broadcast is summation
- backward of summation is broadcast after restoring singleton dimensions

## Mental model

Think of broadcast as "copy this value across a larger grid."
Think of summation as "collapse that grid by adding all copies back together."

That is the connection you want for gradient flow.
