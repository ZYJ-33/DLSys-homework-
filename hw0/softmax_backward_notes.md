# Softmax Backward Pass

This note summarizes the math behind the softmax regression gradient.

## 1. Forward pass

For a minibatch:

- `X` has shape `(m, d)`
- `theta` has shape `(d, c)`
- `Z = X @ theta` has shape `(m, c)`

For sample `i` and class `j`:

```math
Z_{i,j} = \sum_k X_{i,k} \theta_{k,j}
```

Then softmax turns logits into probabilities:

```math
p_{i,j} = \frac{e^{Z_{i,j}}}{\sum_t e^{Z_{i,t}}}
```

## 2. Cross-entropy loss

If the true label for sample `i` is `y_i`, then:

```math
L_i = -\log(p_{i,y_i})
```

The batch loss is:

```math
L = \frac{1}{m} \sum_{i=1}^{m} L_i
```

## 3. Gradient with respect to logits

The key result is:

```math
\frac{\partial L_i}{\partial Z_{i,j}} = p_{i,j} - \mathbf{1}(j = y_i)
```

Here is where that comes from.

Start from the single-example loss:

```math
L_i = -\log(p_{i,y_i})
```

Substitute the softmax definition:

```math
L_i = -\log\left(\frac{e^{Z_{i,y_i}}}{\sum_t e^{Z_{i,t}}}\right)
```

Split the log:

```math
L_i = -Z_{i,y_i} + \log\left(\sum_t e^{Z_{i,t}}\right)
```

Now differentiate with respect to one logit `Z_{i,j}`.

### Case 1: `j` is the true class

The derivative of `-Z_{i,y_i}` gives `-1`.

The derivative of the log-sum-exp term is:

```math
\frac{e^{Z_{i,j}}}{\sum_t e^{Z_{i,t}}} = p_{i,j}
```

So:

```math
\frac{\partial L_i}{\partial Z_{i,j}} = p_{i,j} - 1
```

### Case 2: `j` is not the true class

The derivative of `-Z_{i,y_i}` is `0`.

The derivative of the log-sum-exp term is still:

```math
p_{i,j}
```

So:

```math
\frac{\partial L_i}{\partial Z_{i,j}} = p_{i,j}
```

These two cases combine into:

```math
\frac{\partial L_i}{\partial Z_{i,j}} = p_{i,j} - \mathbf{1}(j = y_i)
```

So for the whole batch:

```math
dZ = \frac{P - Y}{m}
```

where:

- `P` is the softmax probability matrix
- `Y` is the one-hot label matrix

## 4. Gradient with respect to theta

Because:

```math
Z = X \theta
```

each logit is a weighted sum of the input features:

```math
Z_{i,j} = \sum_k X_{i,k}\theta_{k,j}
```

To understand the derivative of `Z` with respect to `theta`, look at one entry.
The full derivative is written as:

```math
\frac{\partial Z_{i,j}}{\partial \theta_{k,l}}
```

This means: if we change one parameter `\theta_{k,l}`, how does one logit `Z_{i,j}` change?

There are two cases:

### Case 1: `l != j`

The parameter `\theta_{k,l}` belongs to a different output column, so it does not appear in `Z_{i,j}`.

So:

```math
\frac{\partial Z_{i,j}}{\partial \theta_{k,l}} = 0
```

### Case 2: `l = j`

Now the parameter is inside the sum:

```math
Z_{i,j} = X_{i,1}\theta_{1,j} + X_{i,2}\theta_{2,j} + \cdots + X_{i,d}\theta_{d,j}
```

Only one term depends on `\theta_{k,j}`, so:

```math
\frac{\partial Z_{i,j}}{\partial \theta_{k,j}} = X_{i,k}
```

So the complete rule is:

```math
\frac{\partial Z_{i,j}}{\partial \theta_{k,l}} = X_{i,k}\mathbf{1}(j=l)
```

If you look at the full Jacobian `\partial Z / \partial \theta`, its shape is:

```math
(m, c, d, c)
```

because `Z` has shape `(m, c)` and `theta` has shape `(d, c)`.

Similarly, the full Jacobian `\partial Z / \partial X` has shape:

```math
(m, c, m, d)
```

because `Z` has shape `(m, c)` and `X` has shape `(m, d)`.

In practice, we do not build these large Jacobians directly.
We use the upstream gradient `dZ` and compute the vector-Jacobian products:

```math
d\theta = X^T dZ
```

and

```math
dX = dZ \theta^T
```

These are the actual arrays used in backpropagation.

To see why the `d\theta` formula works, take one weight `\theta_{k,j}`.
That weight only affects the `j`-th logit of each example.

Using the chain rule:

```math
\frac{\partial L}{\partial \theta_{k,j}}
= \sum_{i=1}^{m} \frac{\partial L}{\partial Z_{i,j}}
  \frac{\partial Z_{i,j}}{\partial \theta_{k,j}}
```

Now compute the inner derivative:

```math
\frac{\partial Z_{i,j}}{\partial \theta_{k,j}} = X_{i,k}
```

because `Z_{i,j}` is a sum over the features:

```math
Z_{i,j} = X_{i,1}\theta_{1,j} + X_{i,2}\theta_{2,j} + \cdots + X_{i,d}\theta_{d,j}
```

So the gradient for one weight becomes:

```math
\frac{\partial L}{\partial \theta_{k,j}}
= \sum_{i=1}^{m} X_{i,k} \frac{\partial L}{\partial Z_{i,j}}
```

If we define:

```math
G_{i,j} = \frac{\partial L}{\partial Z_{i,j}}
```

then the whole gradient matrix is:

```math
d\theta = X^T G
```

Shape check:

- `X^T` has shape `(d, m)`
- `G` has shape `(m, c)`
- `X^T G` has shape `(d, c)`

That matches the shape of `theta`.

## 5. SGD update

Then update the weights in place:

```math
\theta \leftarrow \theta - lr \cdot d\theta
```

## 6. NumPy indexing trick

To get the probability of the correct class for every sample:

```python
probs[np.arange(Z.shape[0]), y]
```

This means:

- row `0`, class `y[0]`
- row `1`, class `y[1]`
- row `2`, class `y[2]`
- and so on

This is the quantity used inside the loss:

```python
loss = -np.log(probs[np.arange(Z.shape[0]), y])
```
