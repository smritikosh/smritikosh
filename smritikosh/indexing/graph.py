"""Call graph: per-file symbols, calls and imports, resolved once all files are in."""

from __future__ import annotations

import builtins
import sys
from collections import defaultdict
from functools import cache
from importlib import resources

from tree_sitter import Node, Query, QueryCursor
from tree_sitter_language_pack import get_language

from smritikosh.engine import sm
from smritikosh.indexing._python_calls import (
    annotation,
    element_type,
    expression,
    return_facts,
    unpack,
)
from smritikosh.models import Call, CallSite, Capture, Edge, Import, ParsedFile, Symbol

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
    elements: dict[tuple[str, str], str] = {}
    loop_ends: dict[tuple[str, str], int] = {}
    globals_by_name: dict[str, Node | None] = {}
    calls: list[Call] = []
    imports: list[Import] = []

    def bind_receiver(scope: str, receiver: str, node: Node) -> str:
        # Resolve the object in `await client.load()` before a later assignment
        # can shadow client. The producer's return type is resolved across files.
        prefix = "await " if receiver.startswith("await ") else ""
        root, dot, rest = receiver.removeprefix(prefix).partition(".")
        key = (scope, root)
        if key not in locals_by_scope:
            return receiver
        end, value = locals_by_scope[key]
        inside = key not in loop_ends or node.end_byte <= loop_ends[key]
        if inside and end <= node.start_byte and value:
            return prefix + value + dot + rest
        # A local of unknown type still shadows a same-named global.
        return f"<local>.{receiver}"

    for _, match in QueryCursor(query).matches(parsed.tree.root_node):
        if "unpack" in match:
            node = match["unpack"][0]
            scope = _innermost(spans, node.start_byte, node.end_byte)
            if scope:
                rhs = node.child_by_field_name("right")
                for name, value in unpack(match["targets"][0], rhs):
                    if value:
                        value = bind_receiver(scope, value, node)
                    key = (scope, name)
                    elements.pop(key, None)
                    loop_ends.pop(key, None)
                    if key in locals_by_scope and locals_by_scope[key][1] != value:
                        value = None
                    locals_by_scope[key] = (node.end_byte, value)
            continue
        if "loop" in match:
            body = match["loop"][0]
            scope = _innermost(spans, body.start_byte, body.end_byte)
            if scope:
                iterable = match["iterable"][0].text.decode()
                key = (scope, match["item"][0].text.decode())
                locals_by_scope[key] = (
                    body.start_byte,
                    elements.get((scope, iterable)),
                )
                loop_ends[key] = body.end_byte
                elements.pop(key, None)
            continue
        if "binding" in match:
            node = match["binding"][0]
            scope = _innermost(spans, node.start_byte, node.end_byte)
            if scope is None:
                if "local" in match and node.type == "assignment":
                    name = match["local"][0].text.decode()
                    # A conditional or repeated write is not a stable singleton.
                    top_level = node.parent == parsed.tree.root_node
                    globals_by_name[name] = (
                        node if top_level and name not in globals_by_name else None
                    )
                continue
            value = _assigned_type(node)
            rhs = node.child_by_field_name("right")
            if value and value.endswith("()"):
                value = bind_receiver(scope, value, node)
            if value is None and rhs and rhs.type == "identifier":
                _, value = locals_by_scope.get((scope, rhs.text.decode()), (0, None))
            if "local" in match:
                key = (scope, match["local"][0].text.decode())
                if key[1] in ("self", "cls"):
                    continue
                if key in loop_ends and node.start_byte >= loop_ends[key]:
                    del loop_ends[key]
                    del locals_by_scope[key]
                item = element_type(node.child_by_field_name("type"))
                if key in locals_by_scope and elements.get(key) != item:
                    item = None  # Branches or reassignments disagree.
                if item:
                    elements[key] = item
                else:
                    elements.pop(key, None)
                if key in locals_by_scope and locals_by_scope[key][1] != value:
                    value = None  # Branches or reassignments disagree.
                locals_by_scope[key] = (node.end_byte, value)
            elif owner := owners.get(scope):
                field = match["field"][0].text.decode()
                bindings[owner, field].add(value)
            continue
        text = {
            key: nodes[0].text.decode()
            for key, nodes in match.items()
            if key not in ("call", "result")
        }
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
        receiver = text.get("receiver")
        if "result" in match:
            receiver = expression(match["result"][0])
            if not receiver:
                continue
        if receiver is None and text["name"] in _BUILTINS:
            continue
        node = match["call"][0]
        scope = _innermost(spans, node.start_byte, node.end_byte)
        if scope is None:
            continue
        name = text["name"]
        if receiver:
            receiver = bind_receiver(scope, receiver, node)
        else:
            end, value = locals_by_scope.get((scope, name), (0, None))
            if end <= node.start_byte and value and value.endswith("()"):
                receiver, name = value, "__call__"
        calls.append(
            Call(
                path=parsed.path,
                scope=scope,
                receiver=receiver,
                name=name,
                line=match["name"][0].start_point[0] + 1,
                column=match["name"][0].start_point[1] + 1,
                display=expression(node.child_by_field_name("function"))
                or text["name"],
            )
        )
    # Methods can precede __init__. Only normalize an attribute to a class
    # candidate when every assignment agrees; lookup still has to prove it.
    for call in calls:
        if call.receiver and call.receiver.startswith("self."):
            owner = owners.get(call.scope)
            field, dot, rest = call.receiver.removeprefix("self.").partition(".")
            candidates = bindings.get((owner, field)) if owner else None
            if candidates and len(candidates) == 1 and None not in candidates:
                call.receiver = next(iter(candidates)) + dot + rest
    for symbol in symbols:
        # A factory can instantiate a class chosen by a separate selector:
        # `cls_to_use = Factory.select(...); return cls_to_use(...)`.
        for pos, product in enumerate(symbol.returned_classes):
            name = product.removesuffix("()")
            _, binding = locals_by_scope.get((symbol.id, name), (0, None))
            if binding and binding.endswith("()"):
                symbol.returned_classes[pos] = binding + product[len(name) :]
    symbols.extend(_instances(parsed.path, globals_by_name, symbols))
    return symbols, calls, imports


@sm.tracked
def _instances(
    path: str, assignments: dict[str, Node | None], symbols: list[Symbol]
) -> list[Symbol]:
    """Persist bindings in their own module so unchanged importers can re-resolve."""
    defined = {s.name for s in symbols if s.parent is None}
    instances = []
    for name, node in assignments.items():
        if node is None or name in defined:
            continue
        if not node.child_by_field_name("right"):
            continue
        value = annotation(node.child_by_field_name("type")) or _assigned_type(node)
        if not value or not all(
            part.isidentifier() for part in value.removesuffix("()").split(".")
        ):
            continue
        instances.append(
            Symbol(
                id=f"{path}:{name}",
                name=name,
                kind="instance",
                path=path,
                start_line=node.start_point[0] + 1,
                end_line=node.end_point[0] + 1,
                parent=None,
                return_type=value.removesuffix("()"),
            )
        )
    return instances


@sm.tracked
def _assigned_type(assignment: Node) -> str | None:
    """Recognize constructors, type-annotated assignments and parameters."""
    value = assignment.child_by_field_name("right")
    while (
        value and value.type == "parenthesized_expression" and value.named_child_count
    ):
        value = value.named_child(0)
    if value and value.type in ("call", "await"):
        return expression(value)
    return annotation(assignment.child_by_field_name("type"))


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
        # The extractor includes decorators in the captured source range.
        definition = node.child_by_field_name("definition") or node
        bases = []
        if kind == "class":
            classes.append(span)
            arguments = definition.child_by_field_name("superclasses")
            if arguments:
                bases = [
                    base.text.decode()
                    for base in arguments.named_children
                    if base.type not in ("keyword_argument", "comment")
                ]
        hint, products = return_facts(definition) if kind != "class" else (None, [])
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
                return_type=hint,
                returned_classes=products,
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
    *,
    sites: list[CallSite] | None = None,
) -> list[Edge]:
    """Resolve once per occurrence. An optional report keeps even non-edge sites."""
    index = _Index(paths, symbols, imports)
    edges: list[Edge] = []
    for call in calls:
        products = index.products(call)
        possible = len(products or ()) > 1
        if products is None:
            targets = set()  # Several candidates, but no static way to follow them.
        elif products:
            targets = {index._method(owner, call.name) for owner in products}
        else:
            targets = {index.target(call)}
        destinations = sorted(t for t in targets if t)
        for dst in destinations:
            edges.append(Edge(call.scope, dst, call.path, call.line, possible))
        if sites is None:
            continue
        if destinations:
            status = "possible" if possible else "resolved_internal"
            reason = "factory alternatives" if possible else "resolved symbol"
        else:
            origin = "unknown" if products is None else index.origin(call)
            if origin == "external":
                continue
            status = origin
            reason = (
                "no unique internal target"
                if origin == "unresolved_internal"
                else "receiver or origin unknown"
            )
        sites.append(
            CallSite(
                call.scope,
                call.line,
                call.column,
                call.display or call.name,
                status,
                reason,
                destinations,
            )
        )
    return edges


def _one(ids: list[str]) -> str | None:
    return ids[0] if len(ids) == 1 else None


class _Index:
    def __init__(
        self, paths: set[str], symbols: list[Symbol], imports: list[Import]
    ) -> None:
        self.symbols = {s.id: s for s in symbols}
        self.parent: dict[str, str | None] = {}
        self.in_file: dict[tuple[str, str], list[str]] = defaultdict(list)
        self.members: dict[tuple[str, str], list[str]] = defaultdict(list)
        for s in symbols:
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
        self.roots = {name.partition(".")[0] for name in self.modules}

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

    def _external_import(self, path: str, name: str) -> bool:
        """Follow import aliases and re-exports without importing user code."""
        seen = set()
        while (path, name) not in seen:
            seen.add((path, name))
            if (path, name) in self.in_file:
                return False
            module = self.aliases.get((path, name))
            if module:
                return module.partition(".")[0] not in self.roots
            imported = self.from_imports.get((path, name))
            if not imported:
                return name in sys.stdlib_module_names and name not in self.roots
            module, name = imported
            if module.partition(".")[0] not in self.roots:
                return True
            source = self.module_path(module)
            if not source:
                break
            path = source
        return False

    def _class_origin(self, owner: str) -> str:
        # An inherited library method is not evidence of a missing local edge.
        for base in self._mro(owner) or [owner]:
            if base in self.bases:
                symbol = self.symbols[base]
                if any(self._external_import(symbol.path, b) for b in symbol.bases):
                    return "unknown"
        return "unresolved_internal"

    def origin(self, call: Call) -> str:
        """Classify a miss by its binding, never by a global method-name match."""
        receiver = (call.receiver or call.name).removeprefix("await ")
        root = receiver.partition(".")[0].removesuffix("()")
        if root.startswith("super("):
            root = "super"
        path = call.path
        if root == "<local>":
            return "unknown"
        if receiver.endswith("()") and "." in receiver and root != "super":
            producer = self._producer(path, call.scope, receiver)
            if producer:
                owner = self._result(producer.id, producer.parent)
                return self._class_origin(owner) if owner in self.bases else "unknown"
        if root in ("self", "cls", "super"):
            # self.field without an inferred type is not a method on self.
            owner = self.parent.get(call.scope)
            if "." in receiver or owner not in self.bases:
                return "unknown"
            return self._class_origin(owner)
        target = self.lookup(path, root)
        if target:
            symbol = self.symbols[target]
            if symbol.kind == "instance" and symbol.return_type:
                path = symbol.path
                root = symbol.return_type.partition(".")[0]
                owner = self._instance_owner(target)
                if owner in self.bases:
                    return self._class_origin(owner)
            elif symbol.kind == "class":
                return self._class_origin(target) if "." not in receiver else "unknown"
            else:
                # An internal function can return an object from anywhere.
                return "unknown"
        if self._external_import(path, root):
            return "external"
        if (
            (path, root) in self.in_file
            or (path, root) in self.from_imports
            or (path, root) in self.aliases
        ):
            return "unresolved_internal"
        return "unknown"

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

    def _method(self, owner: str, name: str, *, after: str | None = None) -> str | None:
        """Look up `name` in owner's MRO, starting past `after` for super()."""
        order = self._mro(owner) or [owner]
        if after is not None:
            if after not in order:
                return None
            order = order[order.index(after) + 1 :]
        for base in order:
            if base not in self.bases:
                return None
            matches = self.members.get((base, name))
            if matches:
                return _one(matches)
        return None

    def _producer(self, path: str, scope: str, expr: str) -> Symbol | None:
        receiver, _, name = (
            expr.removeprefix("await ").removesuffix("()").rpartition(".")
        )
        target = self.target(Call(path, scope, receiver or None, name, 0))
        if not target:
            return None
        symbol = self.symbols[target]
        asynchronous = (symbol.return_type or "").startswith("Awaitable[")
        return symbol if asynchronous == expr.startswith("await ") else None

    def products(self, call: Call) -> set[str] | None:
        """Classes from explicit constructor alternatives, never all subclasses.

        Empty means no factory is involved. None means a factory offered several
        classes and a later step in the chain could not be followed for all of them.
        """
        if not call.receiver or not call.receiver.endswith("()"):
            return set()
        inner_receiver, _, name = call.receiver.removesuffix("()").rpartition(".")
        if inner_receiver:
            inner = self.products(Call(call.path, call.scope, inner_receiver, name, 0))
            if inner is None:
                return None
            if len(inner) > 1:
                results: set[str] = set()
                for owner in inner:
                    method = self._method(owner, name)
                    result = self._result(method, owner) if method else None
                    if result not in self.bases:
                        return None
                    results.add(result)
                return results
        factory = self._producer(call.path, call.scope, call.receiver)
        if not factory or not factory.returned_classes:
            return set()
        owners: set[str] = set()
        for product in factory.returned_classes:
            if not product.endswith("()"):
                return set()
            if product.endswith("()()"):
                selector = self._producer(factory.path, factory.id, product[:-2])
                if not selector or not selector.returned_classes:
                    return set()
                names = selector.returned_classes
                path = selector.path
            else:
                names = [product[:-2]]
                path = factory.path
            for name in names:
                owner = self.lookup(path, name)
                if owner not in self.bases:
                    return set()
                owners.add(owner)
        return owners

    def _projected_owner(self, call: Call, receiver: str) -> str | None:
        """Resolve `await make()` or one fixed slot, e.g. `await make()[0/2]`."""
        expr, _, position = receiver.partition("[")
        if not expr.endswith("()"):
            return None
        producer = self._producer(call.path, call.scope, expr)
        if not producer or not producer.return_type:
            return None
        hint = producer.return_type
        if expr.startswith("await "):
            hint = hint.removeprefix("Awaitable[")[:-1]
        if position:
            if not hint.startswith("tuple["):
                return None
            slots = hint[6:-1].split(",")
            index, _, size = position.removesuffix("]").partition("/")
            if (
                size != str(len(slots))
                or not index.isdigit()
                or int(index) >= len(slots)
            ):
                return None
            hint = slots[int(index)]
        if hint == "Self":
            # The awaited object is the receiver, not the method's declaring class.
            receiver = expr.removeprefix("await ").removesuffix("()").rpartition(".")[0]
            if not receiver:
                return None
            return self._receiver(call.path, call.scope, receiver)[0]
        return self.lookup(producer.path, hint)

    def _result(self, target: str, owner: str | None) -> str | None:
        symbol = self.symbols[target]
        if symbol.kind == "class":
            return target
        if symbol.return_type == "Self":
            return owner
        if symbol.return_type:
            # The annotation belongs to the callee, not its caller's namespace.
            return self.lookup(symbol.path, symbol.return_type)
        return None

    def _instance_owner(self, target: str) -> str | None:
        symbol = self.symbols[target]
        binding = symbol.return_type
        if not binding:
            return None
        if "." in binding:
            prefix, _, name = binding.rpartition(".")
            module = self.module_of(symbol.path, prefix)
            if not module:
                return None
            return _one(self.in_file.get((module, name), []))
        return self.lookup(symbol.path, binding)

    def target(self, call: Call) -> str | None:
        if call.receiver is None:
            target = self.lookup(call.path, call.name)
            if target and self.symbols[target].kind == "instance":
                return None
            return target
        if call.receiver.startswith("await ") or call.receiver.endswith("]"):
            owner = self._projected_owner(call, call.receiver)
            return self._method(owner, call.name) if owner in self.bases else None
        if "." not in call.receiver:
            module = self.module_of(call.path, call.receiver)
            if module is not None:
                target = _one(self.in_file.get((module, call.name), []))
                if target and self.symbols[target].kind == "instance":
                    return None
                return target
        owner, after = self._receiver(call.path, call.scope, call.receiver)
        if owner not in self.bases:
            return None
        return self._method(owner, call.name, after=after)

    def _receiver(
        self, path: str, scope: str, receiver: str
    ) -> tuple[str | None, str | None]:
        """The class a receiver holds, and the class a super() lookup starts after."""
        root, *steps = receiver.split(".")
        after = None
        if root in ("self", "cls", "super()"):
            owner = self.parent.get(scope)
            after = owner if root == "super()" else None
        elif root.startswith("super("):
            owner = self.parent.get(scope)
            after = self.lookup(path, root[6:-1])
            if after is None:
                return None, None
        elif root.endswith("()"):
            target = self.lookup(path, root[:-2])
            owner = self._result(target, None) if target else None
        else:
            module = self.module_of(path, root)
            if module is not None:
                if not steps:
                    return None, None
                first = steps.pop(0)
                owner = _one(self.in_file.get((module, first.removesuffix("()")), []))
                if owner and first.endswith("()"):
                    owner = self._result(owner, None)
            else:
                owner = self.lookup(path, root)
            if owner and self.symbols[owner].kind == "instance":
                owner = self._instance_owner(owner)
        for step in steps:
            if owner not in self.bases or not step.endswith("()"):
                return None, None
            target = self._method(owner, step[:-2], after=after)
            owner = self._result(target, owner) if target else None
            after = None
        return owner, after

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
