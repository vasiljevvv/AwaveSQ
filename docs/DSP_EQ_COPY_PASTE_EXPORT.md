# DSP EQ Copy-Paste Export — product specification

## Decision

AwaveSQ adopts the workflow principle of a Copy-Paste EQ handoff: the application calculates and validates parametric EQ, then presents the EQ parameters in a form the user can transfer into the DSP software. AwaveSQ does not reproduce another author's exact text format or claim compatibility with an unverified clipboard parser.

The first implementation target is the Awave A10D workflow. Any device-specific clipboard syntax must be verified against the actual receiving application before it is advertised as directly paste-compatible.

## MVP boundary

The Copy-Paste export contains **PEQ filters only**:

- filter type;
- centre frequency in Hz;
- gain in dB;
- Q.

Each DSP channel is exported separately and is clearly labelled by its project speaker/channel assignment. The output must preserve the numerical precision needed to reproduce the calculated filters; display rounding must not alter the copied values.

The following settings are explicitly **not part of the Copy-Paste block** and remain manual in the DSP application:

- HPF/LPF crossover frequencies, alignments and slopes;
- channel gain / output level;
- polarity or phase settings;
- delay / time alignment;
- any other non-PEQ DSP processing.

The recommended AutoEQ preamp/headroom value is not silently inserted into the PEQ block. It is shown separately as a safety/level note with an explanation of how to apply or verify it manually.

## User workflow

1. Select the DSP device profile and confirm the available PEQ-band limit.
2. Select a speaker/DSP channel and review its calculated PEQ filters.
3. Review validation results: filter count, supported frequency/gain/Q ranges, duplicate or suspicious entries, and available headroom.
4. Copy the channel's PEQ data using a clearly labelled action.
5. Paste or enter the PEQ values in the DSP application.
6. Apply crossover, gain, polarity/phase and delay manually using the separate setup checklist.
7. Re-measure the installed system and verify the resulting acoustic response. Export completion is not proof that the DSP was configured correctly.

## Format and compatibility rules

- Keep the EQ data model independent from any UI toolkit and vendor-specific clipboard syntax.
- Implement clipboard formatting behind a dedicated export formatter/adapter.
- Do not claim multi-row paste support until it has been tested in the target DSP application.
- If the target application cannot reliably parse a multi-row block, provide unambiguous per-filter copy fields or a documented tabular fallback.
- Use explicit decimal formatting and a locale-independent decimal point.
- Never silently omit filters when the channel exceeds the device PEQ limit. Block export and report the exact excess count.
- Validate every filter against the selected device capability profile before enabling copy.
- Clearly distinguish a copied PEQ set from a complete DSP configuration.

## Architecture

The numerical AutoEQ result remains in the core. The application layer prepares an immutable, channel-scoped EQ export view model. A dedicated infrastructure formatter converts that view model into clipboard text for a verified target format. The UI only displays the result and invokes the copy action.

The existing vendor-neutral DSP profile and JSON interchange format remain separate. Their ability to represent delay, polarity, crossovers or other processing does not authorize the Copy-Paste export to include those values.

## Required tests and acceptance gates

- Exact PEQ filter count and channel identity are preserved.
- Frequency, gain and Q values survive serialization at the required precision.
- Decimal separator is always a period, independent of OS locale.
- Unsupported filter count or parameter ranges block export with actionable diagnostics.
- Empty EQ produces a clear empty-state message and no misleading clipboard payload.
- No crossover, gain, phase/polarity or delay fields appear in the PEQ payload.
- The separate manual checklist contains all excluded settings.
- Formatter output is covered by deterministic golden tests.
- Direct-paste compatibility is accepted only after a manual test in the actual target DSP software and a round-trip comparison of entered values.

## Non-goals for the first version

- Writing a complete DSP configuration.
- Automatically programming crossovers, channel gains, phase/polarity or delays.
- Claiming native Awave A10D file/clipboard compatibility without verification.
- Treating a successful copy operation as proof of successful DSP entry or acoustic validation.
