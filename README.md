# mod2glsl (ModPlayer) v2.1 with SYNTHGRI-LA v2.1

Turns tracker modules into a standalone HTML player. With `--glsl` it also writes a ShaderToy shader (sound +
visuals) as a one-click-import `.json`. With `--modal` the instruments are played by SYNTHGRI-LA, its synth-model
engine (below).

Formats: SymMOD, MED, IT, MPTM, XM, S3M, STM, MTM, MOD, M15, NST, WOW.

- `.it`, `.mptm` (OpenMPT, read as IT), `.xm`, `.s3m`, `.mod`, `.nst` (NoiseTracker): read as they are.
- `.symmod` (Symphonie Pro), `.med` (MED / OctaMED; also `.mmd0`-`.mmd3`, `.mmdc`), `.stm` (Scream Tracker 2),
  `.mtm` (MultiTracker): converted to `SONG.it` next to the song first (`mod2glsl/symmod2it.py`;
  `mod2glsl/fmt2it.py`, a port of the Surrealizer app's loaders).
- `.m15` (15-instrument Soundtracker; also a `.mod` without a tag) and `.wow` (Mod's Grave, 8 channels): converted
  to a standard MOD next to the song first (`SONG.mod`, or `SONG_m15.mod` / `SONG_wow.mod` beside a `.mod`), by
  `mod2glsl/fmt2it.py`.

## Install (once)

```
cd mod2glsl_package
./install.sh
```

This makes `.venv` in this folder with numpy, scipy, Pillow and scikit-learn. It uses `python3` from PATH (3.9 or newer);
`PYTHON=/path/to/python3 ./install.sh` picks another one, and `VENV_ARGS=--system-site-packages ./install.sh` reuses the
packages that Python already has instead of downloading them. If `./install.sh` answers "permission denied" (some
unzip tools drop the execute bit), run `bash install.sh` and `bash mod_player.sh SONG.mod` instead.

## Use

```
./mod_player.sh mods/intro6.s3m           # a demo song from mods/ (intro6.s3m, med_11thhour.med): any .symmod/.med/.it/.mptm/.xm/.s3m/.stm/.mtm/.mod/.m15/.nst/.wow path works
./mod_player.sh SONG.mod                  # standalone HTML player (the default recipe), 48 kHz
./mod_player.sh SONG.s3m --glsl           # + the ShaderToy json and tabs, 44.1 kHz (ShaderToy's Sound tab rate)
./mod_player.sh SONG.xm --no-png          # without the data PNG: the samples are encoded into the shader
./mod_player.sh SONG.xm --shadertoy       # for shadertoy.com: no PNG at all, the data in the shader (json + tabs, 44.1 kHz, one bundle; the site plays the whole song, then the GUI stops on the last row; --cap-180 keeps the old 180 s; START_VIEW at the top of the Common tab picks the opening view, 4 = visualizer only)
./mod_player.sh SONG.xm --cut 180         # cut the song after 180 s (also 180s, 3:00, 3m): it ends at the last pattern boundary by then and the page loops there (smaller files, faster load)
./mod_player.sh SONG.mod --modal          # SYNTHGRI-LA: harmonic samples as synth models (smaller, faster shader compile)
./mod_player.sh SONG.mod --export-midi    # the notes as a MIDI file (written next to SONG itself)
./mod_player.sh SONG.mod --verysimplegui  # minimal on-screen GUI (see below)
./mod_player.sh SONG.mod --twister        # the visualizer behind the GUI: --twister, --nullpunkt, --melee, --crystal (see below)
./mod_player.sh mods/intro6.s3m --only-model --twister   # options combine
./mod_player.sh --help                    # every option, including each `--no-…` that drops part of the default recipe
```

The files of a build go to `output/SONG/` in the folder you run it from (`output/SONG/SONG-png_player.html` and so on);
the script prints that folder at the end. `MOD2GLSL_OUT=/some/folder ./mod_player.sh SONG.mod` puts them in
`/some/folder/SONG/` instead. The player page is self-contained: its textures are inside it as base64, so the `.html`
alone plays anywhere.

GUI on the player page: `--simplegui` (or `--simple-gui`) shows one compact row of per-track note + effect and a volume meter above the
oscilloscope instead of the scrolling tracker grid; `--verysimplegui` (or `--very-simple-gui`) also drops the whole top text block (header,
title, pattern / row / BPM rows, progress bar). `--no-scope` compiles the oscilloscope and spectrum out (less GPU work too). They combine with every other
option (`--modal`, `--only-model`, `--glsl`, `--viz N`).
The page opens on view 3 (since v2.1): the oscilloscope strip without the tracker grid. `--view N` picks another
start: 0 oscilloscope + tracker grid, 1 spectrum, 2 collapsed, 3 no tracker grid, 4 the visualizer alone (3-4: tracker
builds). Clicking the scope strip cycles them live; the ShaderToy json holds it in its Common tab as `START_VIEW`.

REC on the player page saves an MP4 of what the page shows. The codec button beside it (bottom right) opens the REC
audio menu: AAC 320 kbps or ALAC (stereo: the page's own sound, with its headphone FX and volume), or AAC 7.1
(1120 kbps, 8 channels) or AAC 5.1 (800 kbps, 6 channels). The menu starts on AAC 5.1 (since v2.1; AAC 320 on a page
built without the 7.1 / 5.1 files) and keeps your pick. For 7.1 / 5.1 the build renders the song once more in
7.1 + 5.1 (the `--mp3s51` mixer, with its `--s51-*` switches), runs the page's headphone FX on every channel (the FX
mode the page starts in, with the page's own code: `surround_fx.js`) and writes `PAGE_rec71.js` and `PAGE_rec51.js`
next to the page (PAGE = the page's name); a take is cut from them to the span it played, so keep them beside the
`.html`. The FX are in the files: switching the page's FX mode during a take changes its stereo sound, not the
7.1 / 5.1. `M2G_REC_FX=0 ./mod_player.sh ...` makes them dry. That needs `node` (Node.js: it runs the FDK AAC encoder
and the FX) and what `--mp3` needs (see Optional parts). It adds about three minutes to a 4-minute song (the FX included), several
minutes more to an IT song on the NNA engine; the FX take about a sixth of the song's length per layout on a 10-core Mac (a
third while audio plays: two cores then). A rebuild of the same song with the same mixer and FX keeps the files. `--no-rec-surround` skips it. A page without the files shows 7.1 / 5.1 greyed out in the menu,
with the reason on hover.
A 7.1 / 5.1 take also holds the page's own stereo sound (AAC 320, as the AAC 320 choice records it) as its first
audio track: browsers and QuickTime play that one, at the page's level (their own fold of 7.1 to stereo plays
quieter, Firefox's by about 8 dB). The 7.1 / 5.1 track is the second one: Surrealizer (builds after 2026-12-16)
picks it by itself; a player with an audio-track menu (VLC, mpv) or `ffmpeg -map 0:a:1` takes it too.
`PAGE.html?recstereo=0` records the 7.1 / 5.1 track alone, as before.
AAC 320 takes and that stereo track are raised so the take's own loudest peak sits at -1 dBFS (up to +12 dB, no
limiter: the page's sound, only louder); they are encoded when REC stops. `PAGE.html?recmax=0` keeps the page's level.
`--binaural` (in the default recipe since 2026-12-17; `--no-binaural` leaves it out) adds "AAC binaural" to that
menu: the 7.1 take's eight channels, after the page's
FX, placed at their speaker angles (front 30, centre 0, side 90, rear 150 degrees) as 3rd-order ambisonics and
decoded for headphones with the SADIE KU100 dummy-head filters (University of York, as in Google Omnitone:
`LICENSES/SADIE-Omnitone-LICENSE.txt`). The build writes it as `PAGE_recbin.js` beside the page (AAC 320 stereo,
about 3 MB a minute of song and about 10 s more build time; not with `--no-rec-surround`); a take holds it as its only audio track, so every player
plays it as it is. Each channel plays as loud as in the stereo fold of the 7.1 (a voice between two channels: up to
2 dB over one channel alone, 4 dB when the depth puts it half behind; the fold gives 3 / 5 dB). The eight summed peak
higher than each one, so a look-ahead limiter keeps the track under -1 dBFS (on intro6 it holds the gain under -1 dB
44 % of the time); `M2G_BIN_TRIM=-3 ./mod_player.sh ... --binaural` turns it down 3 dB first (1.5 dB quieter, under
-1 dB 6 % of the time). The 7.1 / 5.1 files are the same with or without it. With `--mp3s51` it also writes
`SONG_bin.wav` next to `SONG_71.wav` (from the dry 7.1, turned down to -1 dBFS when it peaks over, no limiter), and
`.venv/bin/python3 mod2glsl/surround_bin.py SONG_71.wav` does the same for any 7.1 float WAV (FL FR FC LFE BL BR SL SR).

A default build (the default recipe holds `--fx soundfield --binaural` since v2.1) gives the 🎧 menu at the bottom
right a fourth choice and starts the page on soundfield: off / maxi / soundfield / binaural (A cycles). Binaural plays
`PAGE_recbin.js` in place of the page's own sound, fitted to the song's loop sample by sample. The page loads and
decodes the track as it opens (a few seconds; the menu shows "binaural …"). When the track is ready before the sound
starts, binaural plays from the first note; if the sound starts first, soundfield plays until the track is ready and
a 40 ms crossfade switches over. The visuals keep following the page's synth; REC
records what plays. It plays at the track's own level, which on intro6 is about 5 dB louder than the page's own sound
(as the REC 7.1 / 5.1 tracks are); `PAGE.html?bindb=-5` plays it 5 dB quieter (-24 to +12 dB). `PAGE.html?bin=1`
starts the page on binaural. `--fx binaural` (or maxi / off) builds a page that
starts there; `--no-binaural` builds one without the track, with three choices.

Full screen and big windows: the page renders at most 1366 px on its long side (720 on phones). When the window has
more pixels than that (full screen, a big window, a Retina screen), FSR 1.0 (AMD FidelityFX Super Resolution, as in
Surrealizer's web player) upscales the picture to the screen's own pixels and sharpens it. When frames come slower
than 50 a second, the page renders smaller in steps (87, 76, 66 %), FSR keeping the picture sharp: about 1.7 x the
frame rate at 66 % (measured with `--melee`). It goes back up a step after 3 s faster than 77 frames a second (screens
above 60 Hz), and to full size on a resize or a switch to or from full screen. The on-screen text grows with each
step, as in a smaller window, and the steps stop before the render gets shorter than 600 px with the full GUI (400 px
with `--simplegui` / `--verysimplegui`). The size readout in the bar under the picture adds `FSR WxH` (the render
size) while FSR is on. REC takes keep the size they always had; the steps pause during a take (one started after a
step down is rendered at that step and upscaled to the take's size). `PAGE.html?fsr=0` = as before (no FSR),
`?fsrauto=0` = FSR without the steps, `?fsrscale=0.75` = always render at that scale (0.35 to 1).
Click the fps readout in the bar to start an average from that moment (it shows `(avg N)`; click again to restart it).
The steps start fast: a slow frame rate jumps straight to the step that fits (about 2.5 s after the page starts, not
8-10), and the page keeps the step it found - a resize or full screen keeps it, and the next load of the same page
starts from it (`?fsrjump=0` / `?fsrkeep=0` = one step a second from the full size, as before). REC copies each frame
on the GPU and reads it back a frame later, at an even canvas size, instead of reading the canvas back on the spot
(`?recpbo=0` / `?receven=0` = as before).
Hold SHIFT and move the mouse up / down over the picture to zoom: up = the camera moves closer, down = farther
(melee and skyscraper move the camera itself; SHIFT-drag does the same; double-click resets; `?shiftzoom=0` = off).

Visualizers (the picture behind the GUI): `--viz N` picks one by number, `--viz` alone lists them. Three come from
Surrealizer and its SDK, each with its own flag:

- `--twister` (`--viz 37`): the SDK demo's hyperspace wormhole, flown by the music, one jolt per beat.
- `--nullpunkt` (`--viz 38`): PCrush's Nullpunkt (shadertoy.com/view/7fjcWc), the SDK demo's viz #15: obsidian cubes,
  god rays, golden ribbons; its camera cuts every 4 beats at the song's tempo.
- `--melee` (`--viz 39`): Melee Island Tours, the Gaussian-splat Melee Island orbited, with THE JET flying in and
  lightning on the beat (the island stays still under the strikes: no ground quake). Its island is the texture
  `textures/monkey_gs.png`, inlined into the page (about 1.5 MB per
  pass that reads it, so the page is bigger).

Their beat comes from the song's own tempo (no beat detection), their spectrum and waveform from the player's audio
analysis. In a `--glsl` ShaderToy json, `--melee` still names `/media/a/monkey_gs.png`, which shadertoy.com does not have:
the island needs that texture supplied there; the player page has it inside.

`--crystal` (`--viz 40`): Crystal, a bloom of refracting crystal prisms orbited by the camera, with a looping-noise
refraction over the picture. It runs on its own clock and does not follow the music.

## SYNTHGRI-LA (`--modal`)

`--modal` stores each harmonic sample as a model instead of PCM: partial envelopes (12 bytes per partial, 20-70 times
smaller than the sample), or a synth patch when one matches the sample better: a source-filter patch (oscillator +
filter) or an FM patch. Drums, noise and speech stay on the PCM path. Every file of a `--modal` run is branded
SYNTHGRI-LA V2.1.

```
./mod_player.sh SONG.mod --modal          # harmonicity threshold 0.35
./mod_player.sh SONG.mod --modal 0.5      # a stricter threshold: fewer samples modelled
./mod_player.sh SONG.s3m --modal --glsl   # the ShaderToy json too
```

`--model` and `--models` are the same option as `--modal` (part samples, part models); `--only-model` / `--only-models`
(below) model all they can.

- `--modal-snr DB`, `--sf-snr DB`, `--fm-snr DB`: how good a fit must be to replace the sample, for the partial,
  source-filter and FM models. `--no-synth` and `--no-fm` switch the two synth-patch tiers off.
- `--modal-spread W`: stereo spread of the synth voices (0 = mono, default 0.6); `--no-modal-pseudo` drops their
  pseudo-stereo.
- `--modal-legato`: also model instruments played with tone-portamento.
- `--only-model` (or `--only-models`, the same option): every sample a model can do becomes a model (implies `--modal`
  and `--modal-legato`); short one-shots and drum hits are modelled too. Vocals, phrases (words, riffs, drum loops) and complex
  samples that no model reproduces well enough keep their sample playback. The build lists them at the end, with the reason.
- `--modal-it`: IT modules too: IT / MPTM, and SymMOD / MED / STM / MTM (converted to IT). Experimental: the IT
  Sound path is not verified.
- With PyTorch installed (`.venv/bin/pip install torch`) the synth fits get a gradient refinement (`ddsp_refine.py`).
  Without it that step is skipped; `--no-ddsp` skips it anyway.
- `mod2glsl/tools/synthgrila/` holds the FM tier's timbre table (`tinysynth_gm.json`: webaudio-tinysynth's General MIDI timbres) and
  SYNTHGRI-LA's own tools: `fm_table.py MODULE.it OUT.pkl` prints which tier each sample gets, `fm_ab.py` renders
  original-vs-model A/B MP3s from that table, `it_samples.py` reads an IT module's samples, `tinysynth_tables.py`
  rebuilds the timbre table from webaudio-tinysynth's source, and `fm_glsl_check.py` checks the FM shader code against
  its CPU twin (it also needs `moderngl` and a GPU).

## Optional parts

- `--mp3` (renders the ShaderToy Sound tab on the CPU): needs an Apple silicon Mac, the Xcode Command Line Tools
  (`xcode-select --install`) and `ffmpeg` or `lame` on PATH. The shader compilers it uses are included
  (`mod2glsl/glslang`, `mod2glsl/spirv-cross`); `install.sh` lifts the download quarantine from this folder so macOS
  lets them run.
- `--mp3s51` (the Sound tab rendered on the CPU in 7.1 and 5.1, saved as `SONG_71.wav`, 8-channel float FL FR FC LFE
  BL BR SL SR, `SONG_51.wav`, 6-channel float L R C LFE Ls Rs, and `SONG_mp3s51.mp3`, MP3 Surround 5.1): needs what
  `--mp3` needs, plus `sox`, `lame` and the MP3 Surround encoder (`encode_51.sh` with the tools built beside it,
  `mp3s_enc` and `mp3s_down51`; not part of this package; `MP3S51_ENCODER=/path/to/encode_51.sh`). Without the
  encoder only the WAVs are written. Voices are mixed
  like Surrealizer's MOD playback: its 8 VBAP lanes are the 7.1 (hard left = the left side speaker), folded per voice to
  the 5.1 with each voice's level kept. Switches: `--s51-mix lanes|ring` (ring: the first mixer, VBAP on the 5.1 ring,
  no 7.1 file), `--s51-level stereo|unit` (each voice as loud as in the stereo mix, or at constant power),
  `--s51-hard 60|90` (ring only: hard pans narrowed to 60 degrees, or Surrealizer's 90), `--s51-lfe off|surrendo`,
  `--s51-depth on|off`, `--s51-kit on|off`, `--s51-lfloor on|off`, `--s51-kbps N` (default 256).
- The speaker-IR bakes (`--dolby`, `--dts`, `--quad`, `--razor`, …) read `.irs` impulse-response sets from
  `mod2glsl/irs/`. Those sets are not part of this package.
- The island (3D splat) player is not part of this package.

## What's inside

- `mod_player.sh`, `install.sh`, `requirements.txt`
- `mod2glsl/`: the player and its helper scripts (SYNTHGRI-LA's fitters: `modal_bake.py`, `sf_bake.py`, `fm_bake.py`,
  `ddsp_refine.py`, `pseudo_bake.py`; its timbre table and tools in `tools/synthgrila/`), visualizer data, textures, the
  `--mp3` shader toolchain
- `mid2glsl/`: the synth-model analysis and calibration that `--modal` uses
- `LICENSES/`: licenses of the bundled third-party parts

Built on macOS (Apple silicon).
