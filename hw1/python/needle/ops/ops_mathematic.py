"""Operator implementations."""

from numbers import Number
from typing import Optional, List, Tuple, Union

from ..autograd import NDArray
from ..autograd import Op, Tensor, Value, TensorOp
from ..autograd import TensorTuple, TensorTupleOp
import numpy

# NOTE: we will import numpy as the array_api
# as the backend for our computations, this line will change in later homeworks

BACKEND = "np"
import numpy as array_api

class EWiseAdd(TensorOp):
    def compute(self, a: NDArray, b: NDArray):
        return a + b

    def gradient(self, out_grad: Tensor, node: Tensor):
        return out_grad, out_grad


def add(a, b):
    return EWiseAdd()(a, b)


class AddScalar(TensorOp):
    def __init__(self, scalar):
        self.scalar = scalar

    def compute(self, a: NDArray):
        return a + self.scalar

    def gradient(self, out_grad: Tensor, node: Tensor):
        return out_grad


def add_scalar(a, scalar):
    return AddScalar(scalar)(a)


class EWiseMul(TensorOp):
    def compute(self, a: NDArray, b: NDArray):
        return a * b

    def gradient(self, out_grad: Tensor, node: Tensor):
        lhs, rhs = node.inputs
        return out_grad * rhs, out_grad * lhs


def multiply(a, b):
    return EWiseMul()(a, b)


class MulScalar(TensorOp):
    def __init__(self, scalar):
        self.scalar = scalar

    def compute(self, a: NDArray):
        return a * self.scalar

    def gradient(self, out_grad: Tensor, node: Tensor):
        return (out_grad * self.scalar,)


def mul_scalar(a, scalar):
    return MulScalar(scalar)(a)


class EWisePow(TensorOp):
    """Op to element-wise raise a tensor to a power."""

    def compute(self, a: NDArray, b: NDArray) -> NDArray:
        return array_api.power(a, b)
        
    def gradient(self, out_grad, node):
        a,b = node.inputs
        return (out_grad * EWiseMul()(b, EWisePow()(a, AddScalar(-1)(b))), out_grad * Log()(a) * EWisePow()(a, b)) 
        

def power(a, b):
    return EWisePow()(a, b)


class PowerScalar(TensorOp):
    """Op raise a tensor to an (integer) power."""

    def __init__(self, scalar: int):
        self.scalar = scalar

    def compute(self, a: NDArray) -> NDArray:
        return array_api.power(a, self.scalar)

    def gradient(self, out_grad, node):
        a = node.inputs[0]
        return out_grad * MulScalar(self.scalar)(PowerScalar(self.scalar-1)(a)),


def power_scalar(a, scalar):
    return PowerScalar(scalar)(a)


class EWiseDiv(TensorOp):
    """Op to element-wise divide two nodes."""

    def compute(self, a, b):
       return array_api.divide(a, b)

    def gradient(self, out_grad, node):
        a, b = node.inputs
        return EWiseDiv()(out_grad, b), EWiseMul()(MulScalar(-1)(out_grad), EWiseDiv()(a, PowerScalar(2)(b)))
    

def divide(a, b):
    return EWiseDiv()(a, b)


class DivScalar(TensorOp):
    def __init__(self, scalar):
        self.scalar = scalar

    def compute(self, a):
        return array_api.divide(a, self.scalar)


    def gradient(self, out_grad, node):
        return DivScalar(self.scalar)(out_grad)


def divide_scalar(a, scalar):
    return DivScalar(scalar)(a)


class Transpose(TensorOp):
    def __init__(self, axes: Optional[tuple] = None):
        self.axes = axes

    def compute(self, a):
        if self.axes is None:
            first = a.ndim-2
            second = a.ndim-1
        else:
            first = self.axes[0]
            second = self.axes[1]
        return array_api.swapaxes(a, first, second)

    def gradient(self, out_grad, node):
        return Transpose(self.axes)(out_grad)


def transpose(a, axes=None):
    return Transpose(axes)(a)


class Reshape(TensorOp):
    def __init__(self, shape):
        self.shape = shape

    def compute(self, a):
        return array_api.reshape(a, self.shape)

    def gradient(self, out_grad, node):
        a = node.inputs[0]
        return Reshape(a.shape)(out_grad)


def reshape(a, shape):
    return Reshape(shape)(a)


class BroadcastTo(TensorOp):
    def __init__(self, shape):
        self.shape = shape

    def compute(self, a):
        return array_api.broadcast_to(a, self.shape)

    def gradient(self, out_grad, node):
        a = node.inputs[0]
        original_shape = a.shape
        axis = []
        
        extend_shape = (1, )*(len(self.shape) - len(original_shape)) + original_shape
        
        for i, (ori_axis, broadcast_axis) in enumerate(zip(extend_shape, self.shape)):
            if ori_axis == 1 and broadcast_axis > ori_axis:
                axis.append(i)

        out_grad = Summation(tuple(axis))(out_grad)
        return Reshape(original_shape)(out_grad)




def broadcast_to(a, shape):
    return BroadcastTo(shape)(a)


class Summation(TensorOp):
    def __init__(self, axes: Optional[tuple] = None):
        self.axes = axes
        if type(self.axes) is int:
            self.axes = (self.axes, )

    def compute(self, a):
        return array_api.sum(a, self.axes)

    def gradient(self, out_grad, node):
        a = node.inputs[0]
        reshape_to = []
        if self.axes is None:
            for _ in range(len(a.shape)):
                reshape_to.append(1)
        else:
            reshape_to = list(a.shape)
            for axe in self.axes:
                reshape_to[axe] = 1
        
        out_grad = Reshape(tuple(reshape_to))(out_grad)
        out_grad = BroadcastTo(a.shape)(out_grad)
        return out_grad


def summation(a, axes=None):
    return Summation(axes)(a)


class MatMul(TensorOp):
    def compute(self, a, b):
        return array_api.matmul(a, b)

    def normalize(self, d_matrix, matrix):
        diff = len(d_matrix.shape) - len(matrix.shape)
        axes = [i for i in range(diff)]
        if len(axes) > 0:
            return Summation(tuple(axes))(d_matrix)
        return d_matrix
        

    def gradient(self, out_grad, node):
        a, b = node.inputs
        da, db = MatMul()(out_grad, Transpose()(b)), MatMul()(Transpose()(a), out_grad)
        return self.normalize(da, a), self.normalize(db, b)


def matmul(a, b):
    return MatMul()(a, b)


class Negate(TensorOp):
    def compute(self, a):
        return array_api.negative(a)

    def gradient(self, out_grad, node):
        return Negate()(out_grad)

def negate(a):
    return Negate()(a)


class Log(TensorOp):
    def compute(self, a):
        return array_api.log(a)

    def gradient(self, out_grad, node):
        a = node.inputs[0]
        return EWiseDiv()(out_grad, a)


def log(a):
    return Log()(a)


class Exp(TensorOp):
    def compute(self, a):
        return array_api.exp(a)

    def gradient(self, out_grad, node):
        a = node.inputs[0]
        return out_grad * Exp()(a)

def exp(a):
    return Exp()(a)


class ReLU(TensorOp):
    def compute(self, a):
        return array_api.maximum(a, 0)

    def gradient(self, out_grad, node):
        a = node.inputs[0]
        directive_matrix = array_api.where(a.realize_cached_data()>0, 1, 0)
        directive_matrix = Tensor(directive_matrix)
        return EWiseMul()(out_grad, directive_matrix)

def relu(a):
    return ReLU()(a)

