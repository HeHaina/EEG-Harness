"""Compile typed operator nodes into a deterministic order before creating a Job."""
from .guards import GuardError
from ..tools.registry import get
from jsonschema import Draft202012Validator


def compile_nodes(nodes, inputs=()):
    available = set(inputs)
    pending = []
    for node in nodes:
        if not isinstance(node, dict) or set(node) - {"operator", "parameters"}:
            raise GuardError("invalid_operator_node")
        try:
            op = get(node["operator"])
        except KeyError:
            raise GuardError("unknown_operator") from None
        if op.unavailable_reason:
            raise GuardError("operator_disabled", operator=op.name)
        params = node.get("parameters", {})
        error = next(Draft202012Validator(op.json_schema).iter_errors(params), None)
        if error:
            raise GuardError("invalid_operator_parameters", operator=op.name, field=list(error.path), rule=error.validator)
        pending.append((op, params))
    ordered = []
    while pending:
        for index, (op, params) in enumerate(pending):
            if set(op.consumes) <= available:
                break
        else:
            raise GuardError("unresolved_operator_dependencies", missing=sorted({t for op,_ in pending for t in op.consumes} - available))
        pending.pop(index)
        ordered.append(dict(operator=op.name, step=op.step, parameters=params, gate=op.mandatory_gate))
        available.update(op.produces)
    return ordered
