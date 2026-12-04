#!/usr/bin/env python3
"""Evaluate the narrow v0.10 expression-only Python tasks without executing code.

Input on stdin: {"code": "def solve(...): ...", "tests": [{"args": [...], "expected": ...}]}
This interpreter accepts a small AST whitelist. It is not a general Python sandbox.
"""
from __future__ import annotations

import ast
import json
import operator
import sys

BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.FloorDiv: operator.floordiv}
CMP = {ast.Gt: operator.gt, ast.GtE: operator.ge, ast.Lt: operator.lt, ast.LtE: operator.le, ast.Eq: operator.eq}
FUNCS = {"abs": abs, "min": min, "max": max}


def bounded(value):
    if type(value) is int and abs(value) <= 10**15:
        return value
    if type(value) is str and len(value) <= 10000:
        return value
    if type(value) is bool:
        return value
    raise ValueError("unsupported or oversized value")


def expression(node, env, depth=0):
    if depth > 20:
        raise ValueError("expression too deep")
    child = lambda n: expression(n, env, depth + 1)
    if isinstance(node, ast.Constant):
        return bounded(node.value)
    if isinstance(node, ast.Name) and node.id in env:
        return bounded(env[node.id])
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        x = child(node.operand)
        if type(x) is not int:
            raise ValueError("unary operand must be an integer")
        return bounded(-x if isinstance(node.op, ast.USub) else x)
    if isinstance(node, ast.BinOp) and type(node.op) in BIN:
        left, right = child(node.left), child(node.right)
        if isinstance(node.op, ast.Add) and type(left) is str and type(right) is str:
            return bounded(left + right)
        if type(left) is not int or type(right) is not int:
            raise ValueError("arithmetic operands must be integers")
        return bounded(BIN[type(node.op)](left, right))
    if isinstance(node, ast.Compare) and len(node.ops) == len(node.comparators) == 1 and type(node.ops[0]) in CMP:
        return bounded(CMP[type(node.ops[0])](child(node.left), child(node.comparators[0])))
    if isinstance(node, ast.IfExp):
        condition = child(node.test)
        if type(condition) is not bool:
            raise ValueError("conditional must produce a boolean")
        return child(node.body if condition else node.orelse)
    if isinstance(node, ast.Call) and not node.keywords:
        if isinstance(node.func, ast.Name) and node.func.id in FUNCS and 1 <= len(node.args) <= 4:
            args = [child(n) for n in node.args]
            if any(type(v) is not int for v in args):
                raise ValueError("numeric function arguments must be integers")
            return bounded(FUNCS[node.func.id](*args))
        if isinstance(node.func, ast.Attribute) and node.func.attr in ("strip", "lower") and not node.args:
            text = child(node.func.value)
            if type(text) is not str:
                raise ValueError("text method receiver must be a string")
            return bounded(text.strip() if node.func.attr == "strip" else text.lower())
    raise ValueError("unsupported AST node")


def verify(code, tests):
    if not isinstance(code, str) or len(code) > 10000 or not isinstance(tests, list) or len(tests) > 100:
        raise ValueError("invalid code or tests")
    tree = ast.parse(code)
    if len(list(ast.walk(tree))) > 100 or len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise ValueError("expected one small function")
    fun = tree.body[0]
    if (fun.name != "solve" or fun.decorator_list or fun.returns or fun.args.defaults or fun.args.kw_defaults or
        fun.args.posonlyargs or fun.args.kwonlyargs or fun.args.vararg or fun.args.kwarg or
        len(fun.body) != 1 or not isinstance(fun.body[0], ast.Return) or fun.body[0].value is None or
        any(arg.annotation for arg in fun.args.args)):
        raise ValueError("expected one undecorated solve function with a single return")
    names = [arg.arg for arg in fun.args.args]
    results = []
    for test in tests:
        args, expected = test["args"], bounded(test["expected"])
        if not isinstance(args, list) or len(args) != len(names):
            raise ValueError("argument count mismatch")
        got = expression(fun.body[0].value, dict(zip(names, [bounded(x) for x in args], strict=True)))
        results.append({"passed": type(got) is type(expected) and got == expected, "actual": got, "expected": expected})
    return {"all_passed": bool(results) and all(x["passed"] for x in results),
            "passed": sum(x["passed"] for x in results), "total": len(results), "results": results}


if __name__ == "__main__":
    try:
        payload = json.load(sys.stdin)
        print(json.dumps(verify(payload["code"], payload["tests"]), ensure_ascii=False))
    except (ValueError, KeyError, TypeError, SyntaxError, ZeroDivisionError, OverflowError) as exc:
        print(json.dumps({"all_passed": False, "verifier_error": str(exc)}, ensure_ascii=False))
        sys.exit(2)
