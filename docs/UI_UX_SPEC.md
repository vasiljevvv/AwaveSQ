# AwaveSQ 2.0 — UI/UX specification

**Status:** implementation baseline  
**Primary language:** Russian  
**Desktop target:** Windows 11 only, keyboard and mouse  
**UI framework:** PySide6 (replaceable presentation adapter)  
**Visual direction:** restrained dark technical workspace; high information density without decorative clutter.

## 1. Product principles

1. AwaveSQ is a measurement and acoustic-tuning workstation, not a generic DSP settings editor.
2. Measurement integrity is visible. Invalid, clipped, weakly excited, unresolved or low-confidence data must never look equivalent to trustworthy data.
3. No simulated hardware operations. A control is enabled only when its application use case and required adapter are available.
4. UI is a replaceable adapter. No DSP mathematics, measurement state, audio routing or persistence rules live in widgets.
5. Every consequential change is reviewable, reversible where possible, and associated with project history/provenance.
6. Units and constraints are explicit. Frequency in Hz, level in dB, delay in ms, phase in degrees, sample rate in Hz.
7. Progressive disclosure: expose the important workflow first; detailed controls remain accessible without overcrowding the default view.

## 2. Main window layout

Persistent shell:
- **Header:** application/project name, project dirty/saved state, audio-device status, microphone/calibration status, DSP connection status, AI model/provider status, project actions.
- **Left navigation:** Overview, Measurements, Analysis, Equalization, Crossover Alignment, DSP, Project Data, AI Assistant.
- **Central workspace:** active task and its primary visualization.
- **Inspector panel:** context-sensitive properties for the selected measurement, trace, filter, channel or crossover. Hide/show and resize.
- **Bottom status area:** operation progress, current project path, non-modal diagnostics and event log access.

The shell must support 1280x800 as a practical baseline, smaller laptop windows, high-DPI scaling and keyboard navigation. Graph workspaces should take priority over fixed-width side panels.

## 3. Navigation and workspaces

### 3.1 Overview
- Project identity, path, last saved/modified state.
- Counts for measurements, DSP profiles, target curves and AutoEQ results.
- Readiness summary for audio I/O, microphone calibration, timing reference, DSP and AI.
- Recent project activity and actionable warnings.
- Empty state with create/open actions.

### 3.2 Measurements
Three subviews:
- **Equipment:** playback and capture device selection, channel routing, supported sample formats/rates, buffer configuration, clock-domain information, microphone calibration file and hash, orientation (0°/90°), input/output level checks, acoustic timing-reference source.
- **MMM:** periodic pink-noise setup, duration/averaging, position/session management, level and clipping meters, progress, capture quality and validity diagnostics.
- **Sweep:** sweep range/duration/level, timing-reference setup, pre/post markers, drift estimate, IR gate parameters, repeatability checks and capture diagnostics.

Before capture, show a preflight checklist. Block the operation on missing routing, unsupported format, clipping/unsafe level, missing required calibration or invalid timing reference. Do not equate spatial variation with temporal coherence failure.

### 3.3 Analysis
- Shared frequency axis and synchronized cursor across magnitude, phase, impulse, group delay and quality/coherence views.
- Multiple named traces, visibility toggles, colors/styles, left/right comparison and before/after comparison.
- Target curve overlay and trace metadata.
- Log-frequency axis; zoom/pan; exact cursor readout; configurable smoothing; trace selection.
- Quality masks shown explicitly (gaps/hatched or muted regions with reason on hover); do not interpolate through invalid bands as if measured.
- Trace provenance panel: device/routing, sample rate, calibration identity/orientation, timing-reference ID/session ID, capture settings and processing/gate parameters.

### 3.4 Equalization
- Select source measurement, target curve, channel and operating band.
- AutoEQ constraints: up to 31 PEQ bands, Q/frequency/gain limits, boost/cut asymmetry, smoothing and headroom reserve.
- Show measured, target, predicted corrected response and residual separately.
- Filter table: type, frequency, gain, Q, enabled state, contribution.
- Manual editing by table and graph handles; undo/redo; A/B bypass.
- Report maximum boost/cut, peak predicted level, headroom estimate, residual error, excluded/low-confidence regions and warnings.
- Existing channel gain, shelves, crossover filters and available device headroom must be included in any headroom prediction. No silent clipping/clamping.
- Narrow/deep cancellation regions are not candidates for aggressive boost; preserve visibility of the measured null and explain the exclusion.

### 3.5 Crossover alignment
- Select two or more adjacent bands and their measured responses.
- Display individual magnitude/phase and complex sum over the overlap band.
- Candidate controls: HPF/LPF type/order/frequency, delay (A10D range 0–15 ms), polarity, All-Pass and phase rotation (0–360° in 6° increments).
- Rank multiple candidate configurations using a documented overlap-band objective; show magnitude ripple, phase behavior, group delay, headroom and uncertainty.
- Require compatible timing-reference identity/session and valid phase data before coherent optimization.
- Candidate preview is not a measurement. Require a fresh measurement to validate the applied configuration.
- Never expose FIR controls: Awave A10D is treated as IIR-only.

### 3.6 DSP
- Channel overview and routing matrix.
- Per-channel controls: input routing, level/preamp, delay, polarity, phase rotation, HPF/LPF, PEQ, low/high shelves and All-Pass.
- Clear distinction between project configuration, connected-device readback and pending changes.
- Validate A10D limits before proposing or applying changes.
- Until a verified native A10D adapter exists, export/write controls remain unavailable and must say why. Vendor-neutral JSON is not presented as a native A10D preset.
- Any future Executor write requires explicit review/confirmation and device readback.

### 3.7 Project Data
- Measurements, DSP profiles, target curves, AutoEQ results and provenance in searchable tables.
- Detail/inspector view with relationships and source links.
- Import/export actions only when backed by implemented use cases.
- Archive integrity/errors presented clearly.

### 3.8 AI Assistant
- Dockable side panel available from every workspace plus a full conversation page.
- Context is explicit: selected trace/channel/target and project summary are shown before sending.
- Roles: Observer (read-only), Advisor (structured proposal/diff), Executor (device changes only after explicit confirmation and verified adapter/readback).
- Local Ollama/Qwen3 default. YandexGPT, GigaChat and DeepSeek are explicit provider choices; cloud sharing requires per-send consent.
- Model readiness, endpoint and actual model identity are visible. Never report ready from a stale marker.
- Advisor proposals include evidence, affected parameters, expected result, risks, constraints and rollback.
- Tool results are returned to the model for bounded multi-step analysis; UI shows each step and its evidence.
- Raw project/measurement data is not attached silently.

## 4. Visual system

- Dark graphite background, slightly lighter panels, subtle borders, neutral typography.
- One restrained blue accent for primary actions and selection.
- Green only for verified ready/success, amber for caution, red for critical fault.
- Avoid excessive gradients, large decorative cards and animations.
- Use consistent spacing, readable labels, aligned numeric columns and tabular numerals.
- Graph traces must remain distinguishable in color and line style; provide a legend and trace visibility controls.
- Provide light theme later without changing the information architecture.
- Persist panel sizes, visibility and last workspace in user preferences, not in the project’s measurement model.

## 5. Interaction and safety

- Long operations run asynchronously and expose progress, cancellation and diagnostic outcome.
- Disable conflicting controls while a hardware operation owns a device.
- Errors are actionable and non-modal where possible; critical data-loss or device-write confirmation may be modal.
- Undo/redo for project edits; no undo claim for physical DSP writes unless readback and restoration are verified.
- Destructive actions require confirmation.
- Every disabled operation has a concise explanation of the missing dependency/capability.
- Keyboard focus, accessible names, tooltips and high-DPI behavior are required.

## 6. UI architecture boundary

Presentation widgets render immutable view data and emit user intents. View models/presenters translate those intents to application use cases and map typed results/events back to view state. Widgets must not import numerical core, concrete audio adapters, DSP transport or project archive implementations.

Suggested modules:
- `ui/main_window.py`: shell, navigation, global status and workspace composition.
- `ui/theme.py`: palette, typography, spacing and reusable stylesheet.
- `ui/components/`: status badges, cards, trace legend, graph frame, parameter editor.
- `ui/workspaces/`: overview, measurements, analysis, equalization, crossover, DSP, project data, assistant.
- `ui/view_models/`: UI-facing state and intent coordination; no numerical algorithms.
- `application/use_cases/`: all real work and validation.
- `application/ports/`: device, audio, DSP and service contracts.

No Qt type may cross into domain/core/application. No numerical formula belongs in a widget or view model.

## 7. Implementation phases and acceptance

1. **Shell foundation:** navigation, responsive panels, shared theme, project state and honest capability indicators.
2. **Graph foundation:** reusable frequency/phase plotting adapter, trace model, cursor, zoom/pan and quality masks; no fabricated measurement traces.
3. **Measurement workflow:** device discovery/preflight and MMM/Sweep screens, only when audio ports/adapters are available.
4. **Analysis:** provenance and synchronized diagnostic plots.
5. **Equalization:** manual/AutoEQ workflow connected to application use cases and project persistence.
6. **Crossover:** complex-response candidate exploration with timing-identity/phase-validity gates.
7. **DSP:** routing/channel editor, constraints and verified A10D read/write integration.
8. **AI:** context-aware Observer/Advisor/Executor integrated with typed application tools.
9. **UX verification:** Windows smoke tests, high-DPI/manual keyboard review, performance tests and regression suite.

A UI phase is accepted only when:
- widgets contain no DSP calculations or hardware access;
- every enabled action is backed by an application use case;
- unavailable capabilities are visibly and accurately disabled;
- UI tests cover navigation, state transitions, error states and project persistence;
- numerical behavior remains covered by core/application tests independent of Qt.
