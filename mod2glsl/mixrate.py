"""mixrate.py — THE single source of truth for the render sample rate.

Every module that needs the mix rate imports it from here instead of
hardcoding 44100/48000:

    import mixrate
    sr = mixrate.SR()          # 48000 by default

`mod_player.py --mixrate 44|48` sets it once at startup, before anything
else reads it. Kept as a tiny module (rather than a constant) precisely so
the CLI can change it and every consumer sees the same value — the Python
equivalent of an includable header.

WHY THIS EXISTS
---------------
The rate used to be hardcoded in at least four places that had to agree:
  * the GLSL sound tab           (SAMP_PER_SEC)
  * the NNA blob header          (NNA_SR)
  * the JS player                (this.sampleRate)
  * Only3D's allpass coefficients(_ONLY3D_SR)
If any drifted, pitch and timing silently diverged between the shader and
the JS player. One import removes that whole class of bug.

⚠ FIDELITY NOTE — the C++ mikIT oracle, the NNA tick maths (samples/tick
derived from BPM) and Only3D's allpass coefficients were all TUNED AT
44100. Running at 48000 matches the typical browser AudioContext (so the
output is not resampled), but any oracle A/B must be done at a matched
rate or the envelopes will not line up — that trap already cost a session
once (48k reference vs 44.1k render = 8.84% stretch).
"""

_SR = [48000]          # default: match the usual browser AudioContext
_ALLOWED = {44: 44100, 48: 48000, 44100: 44100, 48000: 48000}


def SR():
    """Current render sample rate in Hz."""
    return _SR[0]


def khz():
    """Current rate as the CLI shorthand (44 or 48)."""
    return 44 if _SR[0] == 44100 else 48


def set_rate(value):
    """Set the global rate from 44/48 (or 44100/48000). Returns the Hz value."""
    try:
        v = int(value)
    except (TypeError, ValueError):
        raise ValueError(f"--mixrate: expected 44 or 48, got {value!r}")
    if v not in _ALLOWED:
        raise ValueError(f"--mixrate: expected 44 or 48, got {value!r}")
    _SR[0] = _ALLOWED[v]
    return _SR[0]


def is_default():
    return _SR[0] == 48000
