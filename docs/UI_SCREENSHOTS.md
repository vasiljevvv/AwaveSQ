# Desktop UI screenshots

The Windows CI workflow captures screenshots from the production PySide6 main
window. The capture script instantiates `AwaveSQMainWindow`, applies the real
application theme and saves the widget tree rendered by Qt. It does not create
a separate mockup or fabricate measurement results.

The `desktop-ui` job publishes the following PNG files as the
`AwaveSQ-UI-Screenshots` workflow artifact:

- `01-overview.png` — project overview.
- `02-measurements-mmm-preflight.png` — measurement workspace with MMM
  preparation instructions.
- `03-measurements-sweep-preflight.png` — the same workspace with Sweep's
  fixed-microphone procedure.
- `04-analysis.png` — analysis workspace.

To retrieve them, open the relevant GitHub Actions CI run and download the
`AwaveSQ-UI-Screenshots` artifact. Artifacts are retained for 14 days.

The capture uses the real production widgets but intentionally runs without
physical audio devices. Device selectors therefore show the unavailable /
unselected state, and no measurement data is invented. These are UI screenshots
from the CI rendering environment, not photographs of a physical monitor or
proof of hardware operation.


The screenshot script also verifies that the selected Qt font contains Russian Cyrillic
glyphs before capturing. The application theme performs the same font-family selection
and fails explicitly if no suitable installed font is available. This prevents a
successful CI artifact upload from silently publishing screenshots containing missing-
glyph boxes.
