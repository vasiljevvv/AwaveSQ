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


The screenshot job installs the bundled Noto Sans font (Open Font License) before
rendering. The application registers this font when it is present, verifies Russian
Cyrillic glyph coverage, and otherwise falls back to a verified system font. Capture
fails instead of publishing screenshots containing missing-glyph boxes. The Windows
installer build also bundles Noto Sans and its license, so the UI does not depend on
the end user having a particular system font installed.
