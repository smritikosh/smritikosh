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


@sm.tracked
def return_type(function: Node) -> str | None:
    """Only infer an unannotated fluent method if it always returns self."""
    hint = annotation(function.child_by_field_name("return_type"))
    if hint:
        return hint
    values = {
        expression(node.named_child(0)) if node.named_child_count else None
        for node in returns(function)
    }
    return "Self" if values == {"self"} else None


@sm.tracked
def annotation(node: Node | None) -> str | None:
    """Unwrap type hints with a single non-null receiver, never containers."""
    if node is None:
        return None
    text = "".join(node.text.decode().split())
    while text:
        text = text.strip("\"'").removeprefix("typing.")
        if text.isidentifier():
            return text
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
            return None
    return None
