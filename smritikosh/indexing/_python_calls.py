"""Small, static descriptions of Python receivers. Never evaluate user code."""

from __future__ import annotations

from collections.abc import Iterator

from tree_sitter import Node

from smritikosh.engine import sm


@sm.tracked
def expression(node: Node | None) -> str | None:
    """Keep calls distinct from names, stripping arguments: x.f(42).g()."""
    parts: list[str] = []
    while node:
        if node.type == "identifier":
            parts.append(node.text.decode())
            return "".join(reversed(parts))
        if node.type == "attribute":
            name = node.child_by_field_name("attribute")
            if not name:
                return None
            parts.append("." + name.text.decode())
            node = node.child_by_field_name("object")
        elif node.type == "call":
            parts.append("()")
            node = node.child_by_field_name("function")
        elif node.type == "parenthesized_expression" and node.named_child_count:
            node = node.named_child(0)
        else:
            return None
    return None


@sm.tracked
def returns(function: Node) -> Iterator[Node]:
    """Find explicit returns, excluding nested definitions and closures."""
    body = function.child_by_field_name("body")
    if not body:
        return
    stack = [body]
    while stack:
        node = stack.pop()
        if node.type == "return_statement":
            yield node
        elif node.type in ("block", "case_clause") or node.type.endswith(
            ("_statement", "_clause")
        ):
            stack.extend(reversed(node.named_children))


def _alternatives(value: Node) -> Iterator[Node]:
    if value.type == "parenthesized_expression" and value.named_child_count:
        yield from _alternatives(value.named_child(0))
    elif value.type == "conditional_expression":
        yield from _alternatives(value.named_children[0])
        yield from _alternatives(value.named_children[-1])
    elif value.type != "none":
        yield value


@sm.tracked
def return_facts(function: Node) -> tuple[str | None, list[str]]:
    """Keep class selectors (A) distinct from factory products (A())."""
    hint = annotation(function.child_by_field_name("return_type"))
    values = [
        expression(value)
        for node in returns(function)
        if node.named_child_count
        for value in _alternatives(node.named_child(0))
    ]
    if values and all(v == "self" for v in values):
        return hint or "Self", []
    if not all(v and v.removesuffix("()").isidentifier() for v in values):
        return hint, []
    return hint, sorted({v for v in values if v})


def _unwrap(text: str) -> str:
    while text:
        text = text.strip("\"'").removeprefix("typing.")
        outer, _, inner = text.partition("[")
        if outer in ("Final", "Optional") and inner.endswith("]"):
            text = inner[:-1]
        elif text.endswith("|None"):
            text = text[:-5]
        elif text.startswith("None|"):
            text = text[5:]
        elif outer == "Union" and inner.endswith("]"):
            text = inner[:-1].removesuffix(",None").removeprefix("None,")
        else:
            break
    return text


@sm.tracked
def annotation(node: Node | None) -> str | None:
    """Unwrap type hints with a single non-null receiver, never containers."""
    if node is None:
        return None
    text = _unwrap("".join(node.text.decode().split()))
    return text if text.isidentifier() else None


@sm.tracked
def element_type(node: Node | None) -> str | None:
    """Only infer an item type for homogeneous iterables, not mapping values."""
    if node is None:
        return None
    text = _unwrap("".join(node.text.decode().split()))
    outer, _, inner = text.partition("[")
    if not inner.endswith("]"):
        return None
    if outer in ("tuple", "Tuple") and inner.endswith(",...]"):
        item = _unwrap(inner[:-5])
    elif outer in {
        "list",
        "List",
        "set",
        "Set",
        "frozenset",
        "FrozenSet",
        "Iterable",
        "Sequence",
        "Iterator",
        "Collection",
    }:
        item = _unwrap(inner[:-1])
    else:
        return None
    if item.isidentifier():
        return item
    return None
