# AwaveSQ desktop layout and graph workspace

## Layout contract

- Prefer one-screen stages: the default window target is 1280 × 800, with a 900 × 600 minimum working size.
- Avoid introducing page-level horizontal or vertical scroll areas for primary workflows. Fit controls by reducing redundant descriptions, margins and control height before shrinking plot areas.
- Use compact buttons, combo boxes and table headers with a font size appropriate to their physical size. Keep readable text and tooltips for full diagnostics.
- The Analysis workspace is graph-first. Its contextual inspector, global device-status labels and app subtitle are hidden while Analysis is selected, then restored on other stages.
- The Measurement stage uses a compact device/calibration/preflight layout, concise readiness status with full detail in tooltips, and a project measurement table; redundant capability cards are omitted.
- Graph tabs share the available workspace area; no separate graph window is required for normal inspection.

## Graph workspace

- Separate tabs: magnitude response, unwrapped phase in degrees, group delay in milliseconds, and impulse response versus stored time.
- Sweep phase is already unwrapped by the numerical core. The plot preserves those values and automatically fits its vertical range to valid finite samples; it must not wrap phase back to +/-180 degrees or discard large adjacent phase changes.
- Group delay is displayed from the stored Sweep analysis array and its persisted validity mask. The core derives that mask conservatively from the phase-valid derivative stencil, excludes DC and non-finite bins, and stores it with the analysis. Project restoration revalidates the stored mask against phase validity, including masks from older archives. Its vertical range is fitted to valid finite samples; no additional smoothing or differentiation is performed by the UI.
- Frequency and XY plots preserve input samples and validity masks. Invalid samples are drawn as gaps; the plot layer must not interpolate, smooth, unwrap or otherwise alter measurement data.
- Mouse wheel zooms the horizontal axis around the cursor. Shift + wheel zooms the vertical axis. Middle-button drag pans both axes. Axis ticks are regenerated at each zoom level. Double-click restores the last data-fit view; the frequency response has a dedicated full-range reset.
- Frequency response includes a cursor crosshair and readout, dB autoscale over valid visible samples, and fixed logarithmic frequency grid.
- Repeated measurements receive distinct numbered trace labels. Click a trace's legend entry to hide or restore that individual series. Hidden traces remain in the project/presentation data and can be re-enabled from the legend; dB autoscale ignores hidden traces. The same legend interaction is available on phase, group-delay and impulse plots. When a new trace is added or a project is restored, automatic axis fitting uses only currently visible traces; hiding every trace leaves the raw series available for re-enabling without triggering an invalid range calculation.
- Phase, group-delay and impulse plots include independent axis labels, grid, cursor readout and interactive zoom/pan.
- Adding an MMM magnitude trace must not clear phase, group-delay or impulse traces belonging to previously displayed Sweep measurements.
- The Analysis toolbar must remain compact and must not consume the area needed for graph readability.

## Validation

- UI tests cover tab availability, inspector visibility, axis fitting/reset behavior, and preservation of valid-data masks.
- A screenshot/visual smoke pass at 1280 × 800 and 900 × 600 is still required on Windows before calling the no-scroll layout visually verified.
