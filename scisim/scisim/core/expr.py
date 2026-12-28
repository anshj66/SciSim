"""Safe evaluation of user-typed formulas such as ``0.5*x**2 + 3*exp(-x**2)``.

The text is parsed into a syntax tree and only arithmetic, numbers, named variables and a
fixed list of functions are accepted. ``eval`` is never called.
"""

from __future__ import annotations

import ast
import operator

import numpy as np


class ExpressionError(ValueError):
    """The formula uses something that is not allowed, or cannot be evaluated."""


_BINARY = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_COMPARE = {ast.Lt: operator.lt, ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge}
FUNCTIONS = {
    "sin": np.sin,
    "cos": np.cos,
    "tan": np.tan,
    "exp": np.exp,
    "log": np.log,
    "sqrt": np.sqrt,
    "abs": np.abs,
    "sinh": np.sinh,
    "cosh": np.cosh,
    "tanh": np.tanh,
    "sign": np.sign,
    "min": np.minimum,
    "max": np.maximum,
    "step": lambda x: np.where(np.asarray(x) >= 0, 1.0, 0.0),
    "where": np.where,
}
CONSTANTS = {"pi": np.pi, "e": np.e}


def compile_expression(text: str, variables=("x",)):
    """Return a function of ``variables`` for a formula; raises :class:`ExpressionError` if it is not allowed."""
    text = str(text).strip().replace("^", "**")
    if not text or len(text) > 400:
        raise ExpressionError("enter a formula of at most 400 characters")
    try:
        tree = ast.parse(text, mode="eval").body
    except SyntaxError as exc:
        raise ExpressionError(f"cannot read the formula: {exc.msg}") from None
    allowed = set(variables) | set(CONSTANTS)

    def check(node, depth=0):
        if depth > 40:
            raise ExpressionError("the formula is nested too deeply")
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise ExpressionError(f"{node.value!r} is not a number")
        elif isinstance(node, ast.Name):
            if node.id not in allowed:
                raise ExpressionError(f"unknown name {node.id!r}; use {', '.join(sorted(allowed))}")
        elif isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            check(node.left, depth + 1)
            check(node.right, depth + 1)
        elif isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
            check(node.operand, depth + 1)
        elif isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in _COMPARE:
            check(node.left, depth + 1)
            check(node.comparators[0], depth + 1)
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in FUNCTIONS
            and not node.keywords
        ):
            for arg in node.args:
                check(arg, depth + 1)
        else:
            raise ExpressionError(f"not allowed in a formula: {ast.unparse(node)[:60]}")

    check(tree)

    def evaluate(node, names):
        if isinstance(node, ast.Constant):
            return float(node.value)
        if isinstance(node, ast.Name):
            return names[node.id]
        if isinstance(node, ast.BinOp):
            return _BINARY[type(node.op)](evaluate(node.left, names), evaluate(node.right, names))
        if isinstance(node, ast.UnaryOp):
            return _UNARY[type(node.op)](evaluate(node.operand, names))
        if isinstance(node, ast.Compare):
            return np.where(
                _COMPARE[type(node.ops[0])](evaluate(node.left, names), evaluate(node.comparators[0], names)), 1.0, 0.0
            )
        return FUNCTIONS[node.func.id](*[evaluate(a, names) for a in node.args])

    def function(*args, **values):
        values.update(zip(variables, args))
        try:
            with np.errstate(all="ignore"):
                return evaluate(tree, {**CONSTANTS, **values})
        except (KeyError, TypeError, ValueError, OverflowError, ZeroDivisionError) as exc:
            raise ExpressionError(f"cannot evaluate the formula: {exc}") from None

    return function
