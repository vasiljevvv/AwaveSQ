# UI font assets

AwaveSQ bundles **Noto Sans** for deterministic rendering of Russian UI text on systems
where Qt cannot discover an installed Cyrillic font (including headless/offscreen
rendering environments).

- Upstream: https://github.com/google/fonts/tree/ea38d571f5afd617cab890d5e86377c75ced3e99/ofl/notosans
- Font: `NotoSans[wdth,wght].ttf`
- License: SIL Open Font License 1.1, distributed as `OFL.txt` alongside the font.
- The font is fetched at Windows installer build time and in the Windows UI screenshot CI
  job. It is not downloaded by the installed application at runtime.
- The application registers the font with Qt, checks for Cyrillic glyph coverage, and
  applies the selected family to the UI. If the bundled font is absent, a verified system
  font is used; startup fails with a clear diagnostic rather than silently displaying
  missing-glyph boxes.

The font file and its license are included in the PyInstaller data bundle.
