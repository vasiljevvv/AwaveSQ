"""Allowlisted application tools exposed to the AI assistant.

Schemas intentionally support a small, auditable JSON Schema subset. Tools are
registered by application code; a model can never register or execute code.
"""
from __future__ import annotations

import math
import re
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType

from awavesq.application.agent.policy import AgentMode, ToolAccess, mode_allows
from awavesq.application.ports.ai_model import ModelBackend, ModelTool

type ToolHandler = Callable[
    [Mapping[str, object]], Awaitable[Mapping[str, object]]
]
type ToolApprovalCheck = Callable[[Mapping[str, object]], Awaitable[bool]]
_NAME_PATTERN = re.compile(r"^[a-z][a-z0-9_]{1,63}$")
_SUPPORTED_TYPES = {"object", "string", "number", "integer", "boolean", "array"}
_MAX_SCHEMA_DEPTH = 16
_MAX_ARGUMENT_DEPTH = 16
_MAX_COLLECTION_ITEMS = 1_024
_MAX_STRING_LENGTH = 65_536


def _is_finite_number(value: object) -> bool:
    try:
        return math.isfinite(float(value))
    except (OverflowError, TypeError, ValueError):
        return False


def _freeze_schema(value: object, depth: int = 0) -> object:
    """Recursively detach and freeze a schema supplied by trusted app code."""
    if depth > _MAX_SCHEMA_DEPTH:
        raise ValueError(f"Schema values exceed {_MAX_SCHEMA_DEPTH} nesting levels.")
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise TypeError("Schema object keys must be strings.")
        return MappingProxyType(
            {key: _freeze_schema(child, depth + 1) for key, child in value.items()}
        )
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_schema(child, depth + 1) for child in value)
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Schema numeric values must be finite.")
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"Unsupported schema value type: {type(value).__name__}.")


def _thaw_schema(value: object) -> object:
    """Return a provider-friendly detached JSON-compatible schema."""
    if isinstance(value, Mapping):
        return {key: _thaw_schema(child) for key, child in value.items()}
    if isinstance(value, tuple):
        return [_thaw_schema(child) for child in value]
    return value


@dataclass(frozen=True, slots=True)
class ApplicationTool:
    name: str
    description: str
    input_schema: Mapping[str, object]
    mutating: bool
    handler: ToolHandler
    approval_check: ToolApprovalCheck | None = None
    local_only: bool = False
    access: ToolAccess | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not _NAME_PATTERN.fullmatch(self.name):
            raise ValueError("Tool name must match [a-z][a-z0-9_]{1,63}.")
        if not isinstance(self.description, str) or not self.description.strip():
            raise ValueError("Tool description must be non-empty.")
        if not isinstance(self.mutating, bool):
            raise TypeError("Tool mutating flag must be boolean.")
        if not callable(self.handler):
            raise TypeError("Tool handler must be callable.")
        if self.mutating and not callable(self.approval_check):
            raise ValueError(
                "Mutating tools must provide an approval_check that revalidates current state."
            )
        if self.approval_check is not None and not callable(self.approval_check):
            raise TypeError("approval_check must be callable.")
        if not isinstance(self.local_only, bool):
            raise TypeError("local_only must be boolean.")
        access = self.access
        if access is None:
            access = ToolAccess.DEVICE_WRITE if self.mutating else ToolAccess.READ
        if not isinstance(access, ToolAccess):
            raise TypeError("access must be a ToolAccess.")
        if self.mutating != (access is ToolAccess.DEVICE_WRITE):
            raise ValueError(
                "Only DEVICE_WRITE tools may be mutating; READ and PROPOSE tools must be non-mutating."
            )
        object.__setattr__(self, "access", access)
        _validate_schema_definition(self.input_schema)
        if self.input_schema.get("type") != "object":
            raise ValueError("Tool input schema must have an object at its root.")
        frozen = _freeze_schema(self.input_schema)
        if not isinstance(frozen, Mapping):
            raise TypeError("Tool input schema must be an object.")
        object.__setattr__(self, "input_schema", frozen)


def _validate_schema_definition(
    schema: object, path: str = "$", depth: int = 0
) -> None:
    if depth > _MAX_SCHEMA_DEPTH:
        raise ValueError(f"Schema nesting exceeds {_MAX_SCHEMA_DEPTH} levels.")
    if not isinstance(schema, Mapping):
        raise TypeError(f"Schema at {path} must be an object.")
    schema_type = schema.get("type")
    if not isinstance(schema_type, str) or schema_type not in _SUPPORTED_TYPES:
        raise ValueError(f"Unsupported or missing schema type at {path}.")
    allowed_keys = {
        "object": {"type", "properties", "required", "additionalProperties", "enum"},
        "array": {"type", "items", "enum"},
        "string": {"type", "minLength", "maxLength", "enum"},
        "number": {"type", "minimum", "maximum", "enum"},
        "integer": {"type", "minimum", "maximum", "enum"},
        "boolean": {"type", "enum"},
    }[schema_type]
    unknown_keys = set(schema) - allowed_keys
    if unknown_keys:
        raise ValueError(
            f"Unsupported schema keyword(s) at {path}: {sorted(unknown_keys)}."
        )
    if schema_type == "object":
        properties = schema.get("properties", {})
        required = schema.get("required", [])
        if not isinstance(properties, Mapping) or not isinstance(required, (list, tuple)):
            raise TypeError(f"Object schema at {path} has invalid properties/required.")
        if any(not isinstance(key, str) for key in properties):
            raise TypeError(f"Property names at {path} must be strings.")
        if any(not isinstance(key, str) for key in required):
            raise TypeError(f"Required names at {path} must be strings.")
        if len(required) != len(set(required)):
            raise ValueError(f"Required names at {path} must be unique.")
        if not set(required).issubset(properties):
            raise ValueError(f"Required properties at {path} must be declared.")
        if schema.get("additionalProperties") is not False:
            raise ValueError("Tool schemas must explicitly set additionalProperties to false.")
        for key, child in properties.items():
            _validate_schema_definition(child, f"{path}.{key}", depth + 1)
    elif schema_type == "array":
        _validate_schema_definition(schema.get("items"), f"{path}[]", depth + 1)
    if "enum" in schema:
        if not isinstance(schema["enum"], (list, tuple)) or not schema["enum"]:
            raise TypeError(f"enum at {path} must be a non-empty array.")
    for bound in ("minimum", "maximum"):
        if bound in schema:
            candidate = schema[bound]
            if (
                isinstance(candidate, bool)
                or not isinstance(candidate, (int, float))
                or not _is_finite_number(candidate)
            ):
                raise ValueError(f"{bound} at {path} must be finite numeric.")
    if "minimum" in schema and "maximum" in schema:
        if float(schema["minimum"]) > float(schema["maximum"]):
            raise ValueError(f"minimum exceeds maximum at {path}.")
    for bound in ("minLength", "maxLength"):
        if bound in schema and (
            isinstance(schema[bound], bool)
            or not isinstance(schema[bound], int)
            or schema[bound] < 0
        ):
            raise ValueError(f"{bound} at {path} must be a non-negative integer.")
    if "minLength" in schema and "maxLength" in schema:
        if schema["minLength"] > schema["maxLength"]:
            raise ValueError(f"minLength exceeds maxLength at {path}.")


def validate_tool_arguments(schema: Mapping[str, object], arguments: object) -> None:
    """Validate untrusted model arguments against the supported schema subset."""
    _validate_value(schema, arguments, "$")


def _validate_value(
    schema: Mapping[str, object], value: object, path: str, depth: int = 0
) -> None:
    if depth > _MAX_ARGUMENT_DEPTH:
        raise ValueError(f"Tool argument nesting exceeds {_MAX_ARGUMENT_DEPTH} levels.")
    if isinstance(value, (Mapping, list, tuple)) and len(value) > _MAX_COLLECTION_ITEMS:
        raise ValueError(f"Tool argument {path} exceeds the collection size limit.")
    if isinstance(value, str) and len(value) > _MAX_STRING_LENGTH:
        raise ValueError(f"Tool argument {path} exceeds the string size limit.")
    schema_type = schema["type"]
    valid = {
        "object": isinstance(value, Mapping),
        "string": isinstance(value, str),
        "number": isinstance(value, (int, float)) and not isinstance(value, bool),
        "integer": isinstance(value, int) and not isinstance(value, bool),
        "boolean": isinstance(value, bool),
        "array": isinstance(value, (list, tuple)),
    }[str(schema_type)]
    if not valid:
        raise ValueError(f"Invalid type for tool argument {path}; expected {schema_type}.")
    if schema_type in {"number", "integer"} and not _is_finite_number(value):
        raise ValueError(f"Tool argument {path} must be finite.")
    if "enum" in schema and value not in schema["enum"]:
        raise ValueError(f"Value for tool argument {path} is not an allowed option.")

    if schema_type == "object":
        properties = schema.get("properties", {})
        assert isinstance(properties, Mapping)
        required = schema.get("required", [])
        assert isinstance(required, (list, tuple))
        if any(not isinstance(key, str) for key in value):
            raise ValueError(f"Object keys at {path} must be strings.")
        unknown = set(value) - set(properties)  # type: ignore[arg-type]
        if unknown:
            raise ValueError(f"Unknown tool argument(s) at {path}: {sorted(unknown)}.")
        missing = set(required) - set(value)  # type: ignore[arg-type]
        if missing:
            raise ValueError(f"Missing required tool argument(s) at {path}: {sorted(missing)}.")
        for key, child_schema in properties.items():
            if key in value:
                assert isinstance(child_schema, Mapping)
                _validate_value(child_schema, value[key], f"{path}.{key}", depth + 1)  # type: ignore[index]
    elif schema_type == "array":
        item_schema = schema.get("items")
        assert isinstance(item_schema, Mapping)
        for index, item in enumerate(value):  # type: ignore[union-attr]
            _validate_value(item_schema, item, f"{path}[{index}]", depth + 1)
    elif schema_type in {"number", "integer"}:
        numeric = float(value)  # type: ignore[arg-type]
        if "minimum" in schema and numeric < float(schema["minimum"]):
            raise ValueError(f"Tool argument {path} is below its minimum.")
        if "maximum" in schema and numeric > float(schema["maximum"]):
            raise ValueError(f"Tool argument {path} exceeds its maximum.")
    elif schema_type == "string":
        if "minLength" in schema and len(value) < int(schema["minLength"]):  # type: ignore[arg-type]
            raise ValueError(f"Tool argument {path} is too short.")
        if "maxLength" in schema and len(value) > int(schema["maxLength"]):  # type: ignore[arg-type]
            raise ValueError(f"Tool argument {path} is too long.")


class ToolRegistry:
    """Registry populated by trusted application code."""

    def __init__(self) -> None:
        self._tools: dict[str, ApplicationTool] = {}

    def register(self, tool: ApplicationTool) -> None:
        if not isinstance(tool, ApplicationTool):
            raise TypeError("Only ApplicationTool instances can be registered.")
        if tool.name in self._tools:
            raise ValueError(f"Tool {tool.name!r} is already registered.")
        self._tools[tool.name] = tool

    def get(self, name: str) -> ApplicationTool:
        try:
            return self._tools[name]
        except KeyError as exc:
            raise KeyError(f"Tool {name!r} is not allowlisted.") from exc

    def model_tools(
        self, *, backend: ModelBackend, mode: AgentMode
    ) -> tuple[ModelTool, ...]:
        """Return detached descriptions allowed by backend privacy and user mode."""
        if not isinstance(backend, ModelBackend):
            raise TypeError("backend must be a ModelBackend.")
        if not isinstance(mode, AgentMode):
            raise TypeError("mode must be an AgentMode.")
        return tuple(
            ModelTool(
                name=tool.name,
                description=tool.description,
                input_schema=_thaw_schema(tool.input_schema),
                requires_confirmation=tool.mutating,
                requires_local=tool.local_only,
            )
            for tool in self._tools.values()
            if mode_allows(mode, tool.access)
            and not (tool.local_only and backend is ModelBackend.CLOUD)
        )

    def __len__(self) -> int:
        return len(self._tools)
