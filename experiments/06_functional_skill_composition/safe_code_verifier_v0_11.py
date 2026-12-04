#!/usr/bin/env python3
"""Small bounded AST interpreter for development code diagnostics, without exec.

Extends the original expression-only checker with local assignments, simple
if/else and simple string interpolation. Unsupported syntax raises ValueError.
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
import safe_code_verifier_v0_10 as base

ALLOWED = (ast.Module, ast.FunctionDef, ast.arguments, ast.arg, ast.Return, ast.Assign,
           ast.AugAssign, ast.If, ast.Name, ast.Load, ast.Store, ast.Constant, ast.BinOp,
           ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.UnaryOp, ast.USub, ast.UAdd,
           ast.Compare, ast.Gt, ast.GtE, ast.Lt, ast.LtE, ast.Eq, ast.IfExp, ast.Call,
           ast.Attribute, ast.JoinedStr, ast.FormattedValue)


def binary(op, left, right):
    if type(op) not in base.BIN:
        raise ValueError('unsupported binary operator')
    if isinstance(op, ast.Add) and type(left) is str and type(right) is str:
        return base.bounded(left + right)
    if type(left) is not int or type(right) is not int:
        raise ValueError('unsupported binary operands')
    return base.bounded(base.BIN[type(op)](left, right))


def expression(node, env, depth=0):
    if depth > 20:
        raise ValueError('expression too deep')
    child = lambda item: expression(item, env, depth + 1)
    if isinstance(node, ast.Constant):
        return base.bounded(node.value)
    if isinstance(node, ast.Name) and node.id in env:
        return base.bounded(env[node.id])
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        value = child(node.operand)
        if type(value) is not int:
            raise ValueError('unary operand must be integer')
        return base.bounded(-value if isinstance(node.op, ast.USub) else value)
    if isinstance(node, ast.BinOp):
        return binary(node.op, child(node.left), child(node.right))
    if isinstance(node, ast.Compare) and len(node.ops) == len(node.comparators) == 1 and type(node.ops[0]) in base.CMP:
        return base.bounded(base.CMP[type(node.ops[0])](child(node.left), child(node.comparators[0])))
    if isinstance(node, ast.IfExp):
        condition = child(node.test)
        if type(condition) is not bool:
            raise ValueError('conditional must be boolean')
        return child(node.body if condition else node.orelse)
    if isinstance(node, ast.Call) and not node.keywords:
        if isinstance(node.func, ast.Name) and node.func.id in base.FUNCS and 1 <= len(node.args) <= 4:
            args = [child(item) for item in node.args]
            if any(type(value) is not int for value in args):
                raise ValueError('numeric function arguments must be integers')
            return base.bounded(base.FUNCS[node.func.id](*args))
        if isinstance(node.func, ast.Attribute) and node.func.attr in ('strip', 'lower') and not node.args:
            text = child(node.func.value)
            if type(text) is not str:
                raise ValueError('text method receiver must be string')
            return base.bounded(text.strip() if node.func.attr == 'strip' else text.lower())
    if isinstance(node, ast.JoinedStr):
        pieces = []
        for part in node.values:
            if isinstance(part, ast.Constant) and type(part.value) is str:
                pieces.append(part.value)
            elif isinstance(part, ast.FormattedValue) and part.conversion in (-1, 115) and part.format_spec is None:
                value = child(part.value)
                if type(value) not in (str, int, bool):
                    raise ValueError('unsupported formatted value')
                pieces.append(str(value))
            else:
                raise ValueError('unsupported string interpolation')
        return base.bounded(''.join(pieces))
    raise ValueError('unsupported expression')


def run_statements(statements, env, budget, depth=0):
    if depth > 20:
        raise ValueError('statement nesting too deep')
    for stmt in statements:
        budget[0] += 1
        if budget[0] > 50:
            raise ValueError('statement budget exceeded')
        if isinstance(stmt, ast.Return) and stmt.value is not None:
            return True, expression(stmt.value, env)
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            env[stmt.targets[0].id] = expression(stmt.value, env)
        elif isinstance(stmt, ast.AugAssign) and isinstance(stmt.target, ast.Name) and stmt.target.id in env:
            env[stmt.target.id] = binary(stmt.op, env[stmt.target.id], expression(stmt.value, env))
        elif isinstance(stmt, ast.If):
            condition = expression(stmt.test, env)
            if type(condition) is not bool:
                raise ValueError('if condition must be boolean')
            returned, result = run_statements(stmt.body if condition else stmt.orelse, env, budget, depth + 1)
            if returned:
                return True, result
        else:
            raise ValueError('unsupported statement')
    return False, None


def verify(code, tests):
    if not isinstance(code, str) or len(code) > 10000 or not isinstance(tests, list) or not (0 < len(tests) <= 100):
        raise ValueError('invalid code or tests')
    tree = ast.parse(code)
    nodes = list(ast.walk(tree))
    if len(nodes) > 150 or any(not isinstance(node, ALLOWED) for node in nodes):
        raise ValueError('unsupported or oversized AST')
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise ValueError('expected one function')
    fun = tree.body[0]
    if (fun.name != 'solve' or fun.decorator_list or fun.returns or fun.args.defaults or fun.args.kw_defaults
            or fun.args.posonlyargs or fun.args.kwonlyargs or fun.args.vararg or fun.args.kwarg
            or any(arg.annotation for arg in fun.args.args) or getattr(fun, 'type_params', [])):
        raise ValueError('unsupported function signature')
    names = [arg.arg for arg in fun.args.args]
    if len(names) != len(set(names)):
        raise ValueError('duplicate parameter')
    results = []
    for test in tests:
        args, expected = test['args'], base.bounded(test['expected'])
        if not isinstance(args, list) or len(args) != len(names):
            raise ValueError('argument count mismatch')
        env = dict(zip(names, [base.bounded(value) for value in args], strict=True))
        returned, actual = run_statements(fun.body, env, [0])
        if not returned:
            raise ValueError('execution finished without a return')
        results.append({'passed': type(actual) is type(expected) and actual == expected,
                        'actual': actual, 'expected': expected})
    return {'all_passed': all(item['passed'] for item in results),
            'passed': sum(item['passed'] for item in results), 'total': len(results), 'results': results}
