"""Call graph: per-file symbols, calls and imports, resolved once all files are in."""

from __future__ import annotations

import builtins
from collections import defaultdict
from functools import cache
from importlib import resources

from tree_sitter import Node, Query, QueryCursor
from tree_sitter_language_pack import get_language

from smritikosh.engine import sm
from smritikosh.models import Call, Capture, Edge, Import, ParsedFile, Symbol

_KINDS = {
    "definition.function": "function",
    "definition.class": "class",
    "definition.method": "method",
    "definition.class_init": "method",
}
_BUILTINS = frozenset(dir(builtins))


@cache
def _refs_query(language: str) -> Query | None:
    ref = resources.files("smritikosh.queries") / language / "refs.scm"
    if not ref.is_file():
        return None
    return Query(get_language(language), ref.read_text(encoding="utf-8"))


@sm.tracked
def graph_file(
    parsed: ParsedFile, captures: list[Capture]
) -> tuple[list[Symbol], list[Call], list[Import]]:
    query = _refs_query(parsed.language)
    if query is None:
        return [], [], []

    symbols, spans = _symbols(parsed.path, captures)
    owners = {s.id: s.parent for s in symbols if s.kind == "method"}
    bindings: dict[tuple[str, str], set[str | None]] = defaultdict(set)
    locals_by_scope: dict[tuple[str, str], tuple[int, str | None]] = {}
    calls: list[Call] = []
    imports: list[Import] = []
    for _, match in QueryCursor(query).matches(parsed.tree.root_node):
        if "binding" in match:
            node = match["binding"][0]
            scope = _innermost(spans, node.start_byte, node.end_byte)
            if scope is None:
                continue
            value = _assigned_type(node)
            rhs = node.child_by_field_name("right")
            if value is None and rhs and rhs.type == "identifier":
                _, value = locals_by_scope.get((scope, rhs.text.decode()), (0, None))
            if "local" in match:
                key = (scope, match["local"][0].text.decode())
                if key[1] in ("self", "cls"):
                    continue
                if key in locals_by_scope and locals_by_scope[key][1] != value:
                    value = None  # Branches or reassignments disagree.
                locals_by_scope[key] = (node.end_byte, value)
            elif owner := owners.get(scope):
                field = match["field"][0].text.decode()
                bindings[owner, field].add(value)
            continue
        text = {key: nodes[0].text.decode() for key, nodes in match.items()}
        if "import" in text:
            imports.append(
                Import(
                    path=parsed.path,
                    module=_absolute(text["module"], parsed.path),
                    name=text.get("name"),
                    alias=text.get("alias"),
                )
            )
            continue
        receiver = f"self.{text['field']}" if "field" in text else text.get("receiver")
        if receiver is None and text["name"] in _BUILTINS:
            continue
        node = match["call"][0]
        scope = _innermost(spans, node.start_byte, node.end_byte)
        if scope is None:
            continue
        if receiver and (scope, receiver) in locals_by_scope:
            end, value = locals_by_scope[scope, receiver]
            if end <= node.start_byte and value:
                receiver = value
        calls.append(
            Call(
                path=parsed.path,
                scope=scope,
                receiver=receiver,
                name=text["name"],
                line=node.start_point[0] + 1,
            )
        )
    # Methods can precede __init__. Only normalize an attribute to a class
    # candidate when every assignment agrees; lookup still has to prove it.
    for call in calls:
        if call.receiver and call.receiver.startswith("self."):
            owner = owners.get(call.scope)
            field = call.receiver.removeprefix("self.")
            candidates = bindings.get((owner, field)) if owner else None
            if candidates and len(candidates) == 1 and None not in candidates:
                call.receiver = next(iter(candidates))
    return symbols, calls, imports


@sm.tracked
def _annotation(node: Node | None) -> str | None:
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


@sm.tracked
def _assigned_type(assignment: Node) -> str | None:
    """Recognize constructors, type-annotated assignments and parameters."""
    value = assignment.child_by_field_name("right")
    while value and value.type == "parenthesized_expression":
        value = value.named_child(0)
    if value and value.type == "call":
        constructor = value.child_by_field_name("function")
        if constructor and constructor.type == "identifier":
            return constructor.text.decode()
    return _annotation(assignment.child_by_field_name("type"))


@sm.tracked
def _symbols(
    path: str, captures: list[Capture]
) -> tuple[list[Symbol], list[tuple[int, int, str]]]:
    defs = sorted(
        (c for c in captures if c.capture_name in _KINDS),
        key=lambda c: c.node.start_byte,
    )
    classes: list[tuple[int, int, str]] = []
    spans: list[tuple[int, int, str]] = []
    qualnames: dict[str, str] = {}
    symbols: list[Symbol] = []
    for capture in defs:
        node = capture.node
        kind = _KINDS[capture.capture_name]
        parent = _innermost(classes, node.start_byte, node.end_byte)
        qualname = f"{qualnames[parent]}.{capture.name}" if parent else capture.name
        symbol_id = f"{path}:{qualname}"
        if symbol_id in qualnames:
            symbol_id = f"{symbol_id}@{node.start_point[0] + 1}"
        qualnames[symbol_id] = qualname
        span = (node.start_byte, node.end_byte, symbol_id)
        spans.append(span)
        bases = []
        if kind == "class":
            classes.append(span)
            arguments = node.child_by_field_name("superclasses")
            if arguments:
                bases = [
                    base.text.decode()
                    for base in arguments.named_children
                    if base.type not in ("keyword_argument", "comment")
                ]
        symbols.append(
            Symbol(
                id=symbol_id,
                name=capture.name,
                kind=kind,
                path=path,
                start_line=node.start_point[0] + 1,
                end_line=node.end_point[0] + 1,
                parent=parent,
                bases=bases,
            )
        )
    return symbols, spans


def _innermost(spans: list[tuple[int, int, str]], start: int, end: int) -> str | None:
    inside = [span for span in spans if span[0] <= start and end <= span[1]]
    return inside[-1][2] if inside else None


def _absolute(module: str, path: str) -> str:
    dots = len(module) - len(module.lstrip("."))
    if not dots:
        return module
    package = path.split("/")[:-1]
    package = package[: len(package) - dots + 1]
    rest = module[dots:]
    return ".".join([*package, rest] if rest else package)


def resolve(
    paths: set[str],
    symbols: list[Symbol],
    calls: list[Call],
    imports: list[Import],
) -> list[Edge]:
    index = _Index(paths, symbols, imports)
    edges: list[Edge] = []
    for call in calls:
        target = index.target(call)
        if target is not None:
            edges.append(Edge(call.scope, target, call.path, call.line))
    return edges


def _one(ids: list[str]) -> str | None:
    return ids[0] if len(ids) == 1 else None


class _Index:
    def __init__(
        self, paths: set[str], symbols: list[Symbol], imports: list[Import]
    ) -> None:
        self.kind: dict[str, str] = {}
        self.parent: dict[str, str | None] = {}
        self.in_file: dict[tuple[str, str], list[str]] = defaultdict(list)
        self.members: dict[tuple[str, str], list[str]] = defaultdict(list)
        for s in symbols:
            self.kind[s.id] = s.kind
            self.parent[s.id] = s.parent
            if s.parent is None:
                self.in_file[(s.path, s.name)].append(s.id)
            else:
                self.members[(s.parent, s.name)].append(s.id)

        self.modules: dict[str, list[str]] = defaultdict(list)
        for path in paths:
            if path.endswith(".py"):
                for name in _module_names(path, paths):
                    self.modules[name].append(path)

        self.from_imports: dict[tuple[str, str], tuple[str, str]] = {}
        self.aliases: dict[tuple[str, str], str] = {}
        for i in imports:
            if i.name is None:
                local = i.alias or i.module.split(".")[0]
                self.aliases[(i.path, local)] = i.module if i.alias else local
            else:
                self.from_imports[(i.path, i.alias or i.name)] = (i.module, i.name)

        self.bases = {
            s.id: [self.lookup(s.path, name) for name in s.bases]
            for s in symbols
            if s.kind == "class"
        }
        self.orders: dict[str, list[str] | None] = {}

    def _mro(self, owner: str) -> list[str] | None:
        """C3 lookup order. Unknown bases block lookup beyond them."""
        if owner in self.orders:
            return self.orders[owner]
        self.orders[owner] = None  # A cycle or inconsistent hierarchy stays unknown.
        parents = [base or "" for base in self.bases[owner]]
        sequences = []
        for base in parents:
            order = self._mro(base) if base in self.bases else [base]
            if order is None:
                return None
            sequences.append(order.copy())
        sequences.append(parents)
        result = [owner]
        while any(sequences):
            tails = {item for seq in sequences for item in seq[1:]}
            head = next(
                (seq[0] for seq in sequences if seq and seq[0] not in tails), None
            )
            if head is None:
                return None
            result.append(head)
            for seq in sequences:
                if seq and seq[0] == head:
                    seq.pop(0)
        self.orders[owner] = result
        return result

    def _method(self, owner: str, name: str, *, skip_owner: bool = False) -> str | None:
        order = self._mro(owner) or [owner]
        for base in order[1:] if skip_owner else order:
            if base not in self.bases:
                return None
            matches = self.members.get((base, name))
            if matches:
                return _one(matches)
        return None

    def target(self, call: Call) -> str | None:
        if call.receiver in ("self", "cls", "super"):
            owner = self.parent.get(call.scope)
            if owner is None:
                return None
            return self._method(owner, call.name, skip_owner=call.receiver == "super")
        if call.receiver is None:
            return self.lookup(call.path, call.name)
        module = self.module_of(call.path, call.receiver)
        if module is not None:
            return _one(self.in_file.get((module, call.name), []))
        owner = self.lookup(call.path, call.receiver)
        if owner is not None and self.kind[owner] == "class":
            return self._method(owner, call.name)
        return None

    def lookup(self, path: str, name: str) -> str | None:
        local = self.in_file.get((path, name))
        if local:
            return _one(local)
        imported = self.from_imports.get((path, name))
        if imported:
            module = self.module_path(imported[0])
            if module is None:
                return None
            return _one(self.in_file.get((module, imported[1]), []))
        return None

    def module_of(self, path: str, local: str) -> str | None:
        if (path, local) in self.aliases:
            return self.module_path(self.aliases[(path, local)])
        imported = self.from_imports.get((path, local))
        if imported:
            return self.module_path(".".join(imported))
        return None

    def module_path(self, module: str) -> str | None:
        return _one(self.modules.get(module, []))


def _module_names(path: str, paths: set[str]) -> set[str]:
    parts = path.removesuffix(".py").split("/")
    if parts[-1] == "__init__":
        parts.pop()
    dirs = path.split("/")[:-1]
    root = len(dirs)
    while root and "/".join(dirs[:root]) + "/__init__.py" in paths:
        root -= 1
    return {".".join(parts), ".".join(parts[root:])} - {""}
