#!/usr/bin/env python3
"""Small primitives for independent, clipped SGD branches at a common checkpoint."""
from __future__ import annotations

import math

import torch


def complete_gradients(values, params):
    if len(values) != len(params):
        raise ValueError("Gradient/parameter count mismatch")
    result = []
    for grad, param in zip(values, params, strict=True):
        value = torch.zeros_like(param) if grad is None else grad.detach().clone()
        if value.shape != param.shape or not torch.isfinite(value).all():
            raise ValueError("Invalid or non-finite gradient")
        result.append(value)
    return result


def norm(values):
    return math.sqrt(sum(float(x.detach().double().square().sum().cpu()) for x in values))


def cosine(left, right):
    nl, nr = norm(left), norm(right)
    if nl <= 1e-12 or nr <= 1e-12:
        return None
    dot = sum(float((a.detach().double() * b.detach().double()).sum().cpu())
              for a, b in zip(left, right, strict=True))
    return max(-1.0, min(1.0, dot / (nl * nr)))


def combine(first, second, coefficient):
    if len(first) != len(second) or not math.isfinite(coefficient):
        raise ValueError("Invalid gradient combination")
    return [a + coefficient * b for a, b in zip(first, second, strict=True)]


def apply_clipped_sgd(params, original, gradients, rate, max_norm):
    """Restore the common state and apply exactly one fresh SGD step, no momentum."""
    if len(params) != len(original) or len(params) != len(gradients):
        raise ValueError("Parameter count mismatch")
    if not math.isfinite(rate) or rate <= 0 or not math.isfinite(max_norm) or max_norm <= 0:
        raise ValueError("Invalid learning rate or maximum norm")
    magnitude = norm(gradients)
    scale = min(1.0, max_norm / (magnitude + 1e-6))
    with torch.no_grad():
        for param, initial, grad in zip(params, original, gradients, strict=True):
            if param.shape != initial.shape or param.shape != grad.shape or not torch.isfinite(grad).all():
                raise ValueError("Invalid branch tensor")
            param.copy_(initial)
            param.add_(grad, alpha=-rate * scale)
    return {"gradient_norm_before_clip": magnitude, "clip_scale": scale,
            "actual_parameter_delta_norm": norm([p.detach() - x for p, x in zip(params, original, strict=True)])}


def restore(params, original):
    if len(params) != len(original):
        raise ValueError("Parameter count mismatch")
    with torch.no_grad():
        for param, initial in zip(params, original, strict=True):
            if param.shape != initial.shape:
                raise ValueError("Parameter shape mismatch")
            param.copy_(initial)
