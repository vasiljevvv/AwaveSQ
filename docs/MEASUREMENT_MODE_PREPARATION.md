# Measurement mode preparation: MMM vs Sweep

The two measurement modes are separate procedures. A completed preparation for one mode must never authorize the other mode.

## MMM — spatial moving-microphone measurement

The microphone is held by the operator and moved through the defined region around the listener's head/ear positions while the periodic stimulus is playing. This spatial movement is part of the measurement method, not an error condition.

Before starting, the UI must explain and obtain explicit confirmation that:
- the listener remains in the normal listening position;
- the operator will move the microphone through the intended head-area path, including both ear regions, without touching or obstructing the microphone;
- microphone orientation matches the selected calibration file;
- the microphone is not accidentally left fixed at one point for the whole run.

The UI must not instruct the user to mount the microphone on a rigid stand for spatial MMM. It should show the active spatial movement procedure and progress.

## Sweep — fixed-position impulse-response measurement

The microphone must be mounted rigidly on a stand at the defined listening position. Its capsule position and orientation must remain unchanged for the entire sweep and for every repeat intended to be compared or combined.

Before starting, the UI must explain and obtain explicit confirmation that:
- the stand is stable and the microphone is rigidly secured;
- the capsule is at the selected listening point and has the intended orientation;
- nobody will touch, move, rotate or adjust the microphone during the sweep;
- repeated measurements in one comparison set will use the same microphone position and orientation.

Any accidental movement invalidates the affected Sweep take for phase, impulse, timing and repeatability comparisons. The take must be discarded and reacquired after the microphone is restored and the position is re-established. Do not silently average or combine takes made at different positions.

## Shared preflight

Each mode independently requires the selected USB microphone, verified calibration/orientation, verified output routing, and a passing ambient-noise preflight with matching microphone/calibration provenance.

Changing mode resets all preparation confirmations. The software cannot infer physical microphone movement from ordinary USB audio samples; the fixed/moving setup is an explicit operator attestation, not an automated motion sensor.

## Software enforcement

`application/use_cases/measurement_preparation.py` implements an immutable mode-specific checklist. It rejects cross-mode confirmations and blocks the ready transition until all common and mode-specific requirements are confirmed. The UI must bind separate checklists to the MMM and Sweep screens and call `require_ready()` immediately before acquisition. Acquisition APIs must not silently bypass this gate when invoked through the desktop workflow.

## Acceptance criteria

- MMM screen says the microphone must be moved through the listener's head area.
- Sweep screen says the microphone must be rigidly fixed and must not move.
- Switching modes clears all prior confirmations.
- The two mode-specific confirmations cannot be substituted for each other.
- An incomplete checklist cannot start acquisition.
- A Sweep series is position-consistent; movement invalidates the affected take.
- No UI text suggests that moving MMM microphones or fixed Sweep microphones share one generic preparation procedure.


## Desktop preparation panel

The Measurement workspace now presents a mode-specific preparation panel tied to the selected MMM/Sweep mode. Switching the mode clears the physical confirmation. The MMM panel instructs the operator to move the microphone smoothly through the head/ear listening area; the Sweep panel instructs the operator to secure the microphone on a stable stand at one fixed listening point and invalidate/repeat a take after any movement.

The panel does not claim that physical conditions are sensor-verified. It records an explicit operator confirmation only. USB microphone presence and loaded calibration are reflected from the current device/calibration state. Output routing and ambient-noise preflight deliberately remain unconfirmed until their actual verification/acquisition workflows are connected. Consequently, the panel cannot mark a measurement as fully ready and does not expose a false start-ready state. Actual MMM/Sweep acquisition buttons are still not wired to this panel.
