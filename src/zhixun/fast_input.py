"""Precompiled exact input-schema extraction for the line-oriented prediction path."""

from __future__ import annotations

import json
import math

import numpy as np


class _Node:
    __slots__ = ("children", "output", "kind", "names", "nodes", "expected")

    def __init__(self):
        self.children: dict[tuple[str, object], _Node] = {}
        self.output: int | None = None
        self.kind: str | None = None
        self.names: tuple[object, ...] = ()
        self.nodes: tuple[_Node, ...] = ()
        self.expected: frozenset[str] | None = None


class CompiledInputSchema:
    def __init__(self, paths: list[str]):
        if not paths or len(paths) > 4096:
            raise ValueError("expected 1..4096 model paths")
        self.root = _Node()
        self.width = len(paths)
        for output, encoded in enumerate(paths):
            components = json.loads(encoded)
            if not isinstance(components, list) or not components or len(components) > 16:
                raise ValueError("invalid model feature path")
            node = self.root
            for component in components:
                if (not isinstance(component, list) or len(component) != 2
                        or component[0] not in ("key", "index")):
                    raise ValueError("invalid model path component")
                kind, name = component
                if kind == "key" and not isinstance(name, str):
                    raise ValueError("invalid model object key")
                if kind == "index" and (type(name) is not int or name < 0):
                    raise ValueError("invalid model list index")
                node = node.children.setdefault((kind, name), _Node())
            if node.output is not None or node.children:
                raise ValueError("duplicate or prefix-overlapping model paths")
            node.output = output
        self._compile(self.root)

    def _compile(self, node: _Node) -> None:
        if node.output is not None:
            if node.children:
                raise ValueError("leaf model path has children")
            return
        if not node.children:
            raise ValueError("empty model path node")
        kinds = {kind for kind, _ in node.children}
        if len(kinds) != 1:
            raise ValueError("mixed object/list model path node")
        if "index" in kinds:
            indexes = sorted(int(name) for _, name in node.children)
            if indexes != list(range(len(indexes))):
                raise ValueError("model list paths must be contiguous")
        node.kind = next(iter(kinds))
        ordered = tuple(node.children.items())
        node.names = tuple(name for (_, name), _ in ordered)
        node.nodes = tuple(child for _, child in ordered)
        if node.kind == "key":
            node.expected = frozenset(node.names)
        for child in node.nodes:
            self._compile(child)
        node.children.clear()

    def values(self, inputs) -> np.ndarray:
        output = np.empty(self.width, dtype=np.float64)

        def visit(value, node: _Node, depth: int) -> None:
            if depth > 16:
                raise ValueError("input nesting exceeds limit")
            if node.output is not None:
                if (isinstance(value, bool) or not isinstance(value, (int, float))
                        or not math.isfinite(value)):
                    raise ValueError("model inputs must contain finite numeric features only")
                output[node.output] = float(value)
                return
            if node.kind == "key":
                if not isinstance(value, dict):
                    raise ValueError("prediction object schema changed")
                if len(value) != len(node.names) or value.keys() != node.expected:
                    raise ValueError("prediction object schema changed")
                for name, child in zip(node.names, node.nodes, strict=True):
                    visit(value[name], child, depth + 1)
            else:
                if not isinstance(value, list) or len(value) != len(node.names):
                    raise ValueError("prediction list schema changed")
                for index, child in zip(node.names, node.nodes, strict=True):
                    visit(value[index], child, depth + 1)

        visit(inputs, self.root, 0)
        return output
