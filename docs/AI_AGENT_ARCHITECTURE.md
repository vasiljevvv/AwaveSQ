# Hybrid AI assistant architecture

## Decision

AwaveSQ uses a hybrid, provider-neutral AI architecture. The application can
route a request to either a cloud model or a locally hosted model. Both are
behind the same application port; neither provider SDK is imported by
`domain` or `core`.

## Responsibilities

- **AI model:** interpret the user's request, explain evidence, propose a
  measurement workflow, and select from explicitly exposed AwaveSQ tools.
- **Application use cases:** validate inputs, invoke the deterministic
  algorithms, assemble project context, and enforce approval requirements.
- **Core:** remain the sole authority for numerical signal processing,
  crossover synthesis, phase/group-delay calculations, and AutoEQ.
- **Infrastructure:** implement cloud/local model adapters, secure credential
  access, local inference transport, and audit persistence.
- **UI:** expose backend/privacy choice, show evidence and proposed changes,
  and request confirmation before any mutating action.

## Routing and privacy

The initial routing policy is deterministic:

| Preference | Context | Routing |
|---|---|---|
| Auto | Standard | Cloud if available, otherwise local |
| Auto | Sensitive | Local only |
| Cloud preferred | Standard | Cloud if available, otherwise local |
| Cloud preferred | Sensitive | Local only |
| Local only | Any | Local only |

Sensitive context is never silently sent to a cloud backend. If no permitted
backend is available, the request fails closed with a clear error; there is no
privacy-bypassing fallback. The UI must let the user choose local-only mode.

The first implementation should classify raw measurements, project archives,
calibration data, device identifiers, and personal notes as sensitive by
default. A later explicit per-request consent mechanism may permit a user to
send a minimized, redacted context to a cloud model.

## Tool execution and safety

Models receive only a registry of named tools with JSON-schema arguments.
They do not receive Python execution, shell access, filesystem access, arbitrary
network access, or direct DSP/device write access.

Tools should wrap existing application use cases, for example:

- summarize a project and inspect measurement quality;
- calculate a DSP channel response;
- analyze crossover integration and phase alignment;
- run the validated AutoEQ optimizer;
- compare measured and predicted responses.

Every tool call is validated against its schema and current project state.
Read-only analysis may run without approval. Any action that changes a project,
DSP profile, connected device, or exported preset requires an explicit user
confirmation showing the complete proposed change. The model cannot approve
its own action.

All model requests, selected backend/model ID, tool calls, validated arguments,
results, and user approvals/declines should be auditable. Secrets and API keys
must never be written to project files, prompts, logs, or source control; use
the operating system's credential store.

## Numerical integrity

The model may explain results and suggest candidate settings, but it must not
invent measurement values or calculate authoritative filter coefficients.
All numeric results are produced and validated by AwaveSQ's deterministic
application/core functions. The DSP capability model remains IIR-only:
PEQ, HPF/LPF when represented by supported IIR sections, shelves, all-pass,
polarity, delay, and the A10D's discrete 6-degree phase rotation. No FIR
capability is implied.

## Delivery sequence

1. Provider-neutral model and routing contracts (this change).
2. Allowlisted tool registry and bounded agent orchestration with confirmation
   gates and audit events.
3. Mock-backed tests for tool validation, privacy routing, failure handling,
   and confirmation enforcement.
4. Local adapter, then cloud adapter, each independently configurable.
5. UI controls for backend, privacy mode, evidence, and proposed changes.

No cloud provider or local model runtime is hard-coded at this stage.
