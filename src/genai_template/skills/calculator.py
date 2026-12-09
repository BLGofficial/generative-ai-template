"""Safe arithmetic evaluator exposed as a tool. Never `eval()` model output."""

from __future__ import annotations

import ast
import math
import operator
from collections.abc import Callable
from typing import Any

from genai_template.agents.tools import tool

_BINARY: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY: dict[type[ast.unaryop], Callable[[Any], Any]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_FUNCS: dict[str, Callable[..., float]] = {
    "sqrt": math.sqrt,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "abs": abs,
    "round": round,
}
_CONSTS = {"pi": math.pi, "e": math.e, "tau": math.tau}
MAX_EXPONENT = 1000  # `9**999999` would pin a CPU core: a trivial DoS
MAX_RESULT_BITS = 100_000
MAX_LEN = 500


def _eval(node: ast.AST) -> Any:
    match node:
        case ast.Expression(body=body):
            return _eval(body)
        case ast.Constant(value=value) if isinstance(value, int | float) and not isinstance(
            value, bool
        ):
            return value
        case ast.Name(id=name) if name in _CONSTS:
            return _CONSTS[name]
        case ast.BinOp(left=left, op=op, right=right) if type(op) in _BINARY:
            lhs, rhs = _eval(left), _eval(right)
            if isinstance(op, ast.Pow) and (
                abs(rhs) > MAX_EXPONENT
                # (9**1000)**1000 passes the exponent check but still explodes
                or (isinstance(lhs, int) and lhs.bit_length() * abs(rhs) > MAX_RESULT_BITS)
            ):
                raise ValueError("result too large")
            return _BINARY[type(op)](lhs, rhs)
        case ast.UnaryOp(op=op, operand=operand) if type(op) in _UNARY:
            return _UNARY[type(op)](_eval(operand))
        case ast.Call(func=ast.Name(id=fname), args=args, keywords=[]) if fname in _FUNCS:
            return _FUNCS[fname](*(_eval(a) for a in args))
    raise ValueError(f"unsupported expression element: {type(node).__name__}")


def calculate(expression: str) -> str:
    """Evaluate arithmetic: + - * / // % ** and parentheses; functions
    sqrt/log/log10/exp/sin/cos/tan/abs/round; constants pi/e/tau."""
    if len(expression) > MAX_LEN:
        raise ValueError(f"expression longer than {MAX_LEN} chars")
    try:
        result = _eval(ast.parse(expression, mode="eval"))
    except (SyntaxError, ZeroDivisionError, OverflowError, TypeError) as exc:
        raise ValueError(f"cannot evaluate {expression!r}: {exc}") from exc
    return str(result)


calculator = tool(name="calculator")(calculate)
