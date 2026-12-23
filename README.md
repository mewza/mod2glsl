<div align="center">

# $${\color{cyan}{\normalsize\textsf{🎵}}\ {\Huge\textsf{MOD2GLSL v2.1}}\ {\Huge\textsf{🎵}}}$$

https://github.com/user-attachments/assets/ec801396-16c6-4d4d-912b-ad1f043580c1

![Version](https://img.shields.io/badge/version-2.1-orange?style=flat-square)
![Python](https://img.shields.io/badge/python-3.9%2B-blue?style=flat-square&logo=python&logoColor=white)
![Platform](https://img.shields.io/badge/platform-ShaderToy%20%2B%20HTML-7e57c2?style=flat-square)
![License](https://img.shields.io/badge/license-non--commercial-green?style=flat-square)
![MOD](https://img.shields.io/badge/MOD-ProTracker-ff69b4?style=flat-square)
![IT](https://img.shields.io/badge/IT-ImpulseTracker-blueviolet?style=flat-square)
![XM](https://img.shields.io/badge/XM-FastTracker2-orange?style=flat-square)
![S3M](https://img.shields.io/badge/S3M-ScreamTracker3-1ca7c0?style=flat-square)
![SymMOD](https://img.shields.io/badge/SymMOD-Symphonie-00a693?style=flat-square)
![MED](https://img.shields.io/badge/MED-OctaMED-e6a800?style=flat-square)
![STM](https://img.shields.io/badge/STM-ScreamTracker2-2d7dd2?style=flat-square)
![MTM](https://img.shields.io/badge/MTM-MultiTracker-8e6c4f?style=flat-square)
![MPTM](https://img.shields.io/badge/MPTM-OpenMPT-3f8fd2?style=flat-square)
![M15](https://img.shields.io/badge/M15-Soundtracker-c0504d?style=flat-square)
![NST](https://img.shields.io/badge/NST-NoiseTracker-6d8a9c?style=flat-square)
![WOW](https://img.shields.io/badge/WOW-Mod%27s%20Grave-8e44ad?style=flat-square)

$${\Large\color[RGB]{184,170,156}\textsf{SymMOD, MED, IT, MPTM, XM, S3M, STM, MTM, MOD, M15, NST and WOW}}$$
$${\Large\color{lightgray}\textsf{player engine - now with Synthgri-la AI that replaces samples with}}$$
$${\Large\color[RGB]{184,170,156}\textsf{soft-synth models that mimic samples in the mod and renders}}$$
$${\Large\color{lightgray}\textsf{into standalone HTML page and ShaderToy shader w/}}$$
$${\Large\color[RGB]{184,170,156}\textsf{5.1 and 7.1 Surround sound VBAP360 mixer}}$$
$${\Large\color{dimgray}\textsf{© 2026 Orblivius — All rights reserved}}$$

<a href="https://www.paypal.com/ncp/payment/N3NBQH7E3C29N"><img src="https://github.com/user-attachments/assets/edd57a66-322f-405d-ab82-922c6897f238" alt="Donate Now" width="186" height="42"></a><br>

$${\LARGE\color{deepskyblue}\textsf{🎬 Live demo}}$$

https://github.com/user-attachments/assets/14213d1d-1a07-40e6-b30e-4db7a50b8cd8

<samp>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;</samp>$`{\color{orange}\pmb{\textsf{Digital-Innovations.MOD}}}`$ <samp>• <a href="https://www.shadertoy.com/view/7cffzj">shadertoy.com/view/7cffzj</a></samp>

</div>

## $${\color{deepskyblue}\textsf{🚀 What's new in v2.1}}$$

$\color{deepskyblue}{\tiny\blacksquare}$ &nbsp; Fixed sluggish gfx refresh rate  <br>
$\color{deepskyblue}{\tiny\blacksquare}$ &nbsp; $`\color{lightgray}\textsf{Wired VU meters into visualizers}`$  <br>
$\color{deepskyblue}{\tiny\blacksquare}$ &nbsp; Optimized load time for ShaderToy glsl shaders  <br>
$\color{deepskyblue}{\tiny\blacksquare}$ &nbsp; $`\color{lightgray}\textsf{OctaMED (MED) support}`$  <br>
$\color{deepskyblue}{\tiny\blacksquare}$ &nbsp; OpenMPT (MPTM) support  <br>
$\color{deepskyblue}{\tiny\blacksquare}$ &nbsp; $`\color{lightgray}\textsf{Soundtracker (M15) support}`$  <br>
$\color{deepskyblue}{\tiny\blacksquare}$ &nbsp; NoiseTracker (NST) support  <br>
$\color{deepskyblue}{\tiny\blacksquare}$ &nbsp; $`\color{lightgray}\textsf{Mod's Grave (WOW) support}`$  <br>
$\color{deepskyblue}{\tiny\blacksquare}$ &nbsp; Compact `_small.json` from every `--shadertoy` build  <br>
$\color{deepskyblue}{\tiny\blacksquare}$ &nbsp; $`\color{lightgray}\textsf{Adaptive RVQ bitrate by HF content:}`$ $`\color{lightgray}\textsf{cymbals and hi-hats stay crisp}`$  <br>
$\color{deepskyblue}{\tiny\blacksquare}$ &nbsp; Voice codec for long vocal samples  <br>
$\color{deepskyblue}{\tiny\blacksquare}$ &nbsp; $`\color{lightgray}\textsf{SYNTHGRI-LA v2.1 sample modelling:}`$ $`\color{lightgray}\textsf{partials, source-filter and FM patches}`$  <br>
$\color{deepskyblue}{\tiny\blacksquare}$ &nbsp; Added `--mp3s51` 7.1 / 5.1 WAVs and MP3 Surround  <br>
$\color{deepskyblue}{\tiny\blacksquare}$ &nbsp; $`\color{lightgray}\textsf{Added}`$ `--export-midi` $`\color{lightgray}\textsf{the notes as a MIDI file}`$  <br>

---

## $${\color{cyan}\textsf{📖 Overview}}$$

`mod_player.sh` converts mod files into a standalone, self-contained HTML page and a ShaderToy JSON that you load
with the [ShaderToy plug-in](https://github.com/mewza/shadertoy_plugin). It has two modes:

- **`--png`** (the default): the mod is embedded in a PNG.
- **`--shadertoy`**: the mod is embedded in the code, for shadertoy.com. These are the most efficient builds: a JSON
  that you import with the ShaderToy plug-in.

I made a plug-in build that works with the current shadertoy.com website (it may stop working if they change the
website). Here's the Firefox build, working as of today, Dec 19, 2026: https://github.com/mewza/shadertoy_plugin

**Supported formats (12):** `.symmod` / `.med` (`.mmd0`–`.mmd3` / `.mmdc`) / `.it` / `.mptm` / `.xm` / `.s3m` / `.stm` / `.mtm` / `.mod` / `.m15` / `.nst` / `.wow`

<div align="center">

| Extension | Format |
|---|---|
| `.symmod` | Symphonie (SymMOD) |
| `.med` `.mmd0`–`.mmd3` `.mmdc` | MED / OctaMED |
| `.it` | Impulse Tracker |
| `.mptm` | OpenMPT (read as IT) |
| `.xm` | FastTracker 2 |
| `.s3m` | Scream Tracker 3 |
| `.stm` | Scream Tracker 2 |
| `.mtm` | MultiTracker |
| `.mod` | ProTracker |
| `.m15` | 15-instrument Soundtracker |
| `.nst` | NoiseTracker |
| `.wow` | Mod's Grave (8 channels) |

</div>

---

## $${\color{orange}\textsf{✨ Features}}$$

$\color{orange}{\LARGE\bullet}$ &nbsp; $`\color{lightgray}\pmb{\textsf{Format loaders:}}`$ $`\color[RGB]{197,188,187}\textsf{SymMOD, IT, MPTM, XM, S3M, STM,}`$ $`\color[RGB]{197,188,187}\textsf{MED, MTM, MOD, M15, NST, WOW}`$<br>
$\color{orange}{\LARGE\bullet}$ &nbsp; $`\color{lightgray}\pmb{\textsf{REC to MP4}}`$ $`\color[RGB]{197,188,187}\textsf{HTML player records what it}`$ $`\color[RGB]{197,188,187}\textsf{shows, with AAC 320 / ALAC}`$ $`\color[RGB]{197,188,187}\textsf{stereo, AAC 7.1 / 5.1 or AAC}`$ $`\color[RGB]{197,188,187}\textsf{binaural audio; it starts on}`$ $`\color[RGB]{197,188,187}\textsf{AAC 5.1}`$<br>
$\color{orange}{\LARGE\bullet}$ &nbsp; $`\color{lightgray}\pmb{\textsf{New visualizers}}`$ `--twister` `--nullpunkt` `--melee` `--crystal` $`\color[RGB]{197,188,187}\textsf{every visualizer also has a}`$ $`\color[RGB]{197,188,187}\textsf{one-word flag: skyscraper = viz 18}`$<br>
$\color{orange}{\LARGE\bullet}$ &nbsp; $`\color{lightgray}\pmb{\textsf{Adaptive RVQ bitrate}}`$ `--bitrate-adaptive` $`\color[RGB]{197,188,187}\textsf{each sample's tier set by its}`$ $`\color[RGB]{197,188,187}\textsf{HF share, cymbals and hi-hats}`$ $`\color[RGB]{197,188,187}\textsf{get ultra}`$<br>
$\color{orange}{\LARGE\bullet}$ &nbsp; $`\color{lightgray}\pmb{\textsf{Voice codec}}`$ `--vc` $`\color[RGB]{197,188,187}\textsf{long vocal samples as a}`$ $`\color[RGB]{197,188,187}\textsf{harmonic + noise model, bits}`$ $`\color[RGB]{197,188,187}\textsf{set by a masking model}`$ $`\color[RGB]{197,188,187}\textsf{(cotton.xm 3.20 → 2.34 MB)}`$<br>
$\color{orange}{\LARGE\bullet}$ &nbsp; $`\color{lightgray}\pmb{\textsf{SYNTHGRI-LA v2.1}}`$ `--modal` $`\color[RGB]{197,188,187}\textsf{harmonic samples as synth}`$ $`\color[RGB]{197,188,187}\textsf{models, partial envelopes}`$ $`\color[RGB]{197,188,187}\textsf{20–70× smaller than PCM, or}`$ $`\color[RGB]{197,188,187}\textsf{source-filter / FM patches}`$<br>
$\color{orange}{\LARGE\bullet}$ &nbsp; $`\color{lightgray}\pmb{\textsf{Per-channel gain}}`$ $`\color[RGB]{197,188,187}\textsf{one constant per channel from}`$ $`\color[RGB]{197,188,187}\textsf{its loudest note (instrument}`$ $`\color[RGB]{197,188,187}\textsf{peak × note volume, every order)}`$ `--no-ch-gain` $`\color[RGB]{197,188,187}\textsf{turns it off}`$<br>
$\color{orange}{\LARGE\bullet}$ &nbsp; $`\color{lightgray}\pmb{\textsf{2-stage Residual VQ}}`$ $`\color[RGB]{197,188,187}\textsf{K-means sample compression,}`$ $`\color[RGB]{197,188,187}\textsf{≈14.7 dB SNR at ≈2.1 bits/sample}`$<br>
$\color{orange}{\LARGE\bullet}$ &nbsp; $`\color{lightgray}\pmb{\textsf{Per-sample FFT bandwidth analysis}}`$ $`\color[RGB]{197,188,187}\textsf{auto-decimates low-bandwidth}`$ $`\color[RGB]{197,188,187}\textsf{samples, preserves HF shimmer}`$<br>
$\color{orange}{\LARGE\bullet}$ &nbsp; $`\color{lightgray}\pmb{\textsf{Loop-seam smoothing}}`$ $`\color[RGB]{197,188,187}\textsf{patches post-loop guard so VQ}`$ $`\color[RGB]{197,188,187}\textsf{doesn't break loop boundaries}`$<br>
$\color{orange}{\LARGE\bullet}$ &nbsp; $`\color{lightgray}\pmb{\textsf{Configurable resampler}}`$ $`\color[RGB]{197,188,187}\textsf{linear, B-spline, or Lanczos-3}`$<br>
$\color{orange}{\LARGE\bullet}$ &nbsp; $`\color{lightgray}\pmb{\textsf{3D Surround, Phat Bass, Soft Limiter, FAT}}`$ $`\color[RGB]{197,188,187}\textsf{Hilbert bass enhance +}`$ $`\color[RGB]{197,188,187}\textsf{channel-pair widening}`$<br>
$\color{orange}{\LARGE\bullet}$ &nbsp; $`\color{lightgray}\pmb{\textsf{RLE pattern compression}}`$ $`\color[RGB]{197,188,187}\textsf{bitmap + dictionary +}`$ $`\color[RGB]{197,188,187}\textsf{O(1) row seek}`$<br>
$\color{orange}{\LARGE\bullet}$ &nbsp; **`ivec4`** $`\color{lightgray}\pmb{\textsf{chunked data loader}}`$ $`\color[RGB]{197,188,187}\textsf{4 bytes per int32,}`$ $`\color[RGB]{197,188,187}\textsf{beats GLSL array limits}`$<br>
$\color{orange}{\LARGE\bullet}$ &nbsp; $`\color{lightgray}\pmb{\textsf{41 Visualizers backdrop for ShaderToy builds}}`$ `--viz 0..40` $`\color[RGB]{197,188,187}\textsf{without a number,}`$ $`\color[RGB]{197,188,187}\textsf{it lists them}`$<br>
$\color{orange}{\LARGE\bullet}$ &nbsp; $`\color{lightgray}\pmb{\textsf{Tracker style UI}}`$ $`\color[RGB]{197,188,187}\textsf{overlay of pattern grid, oscilloscope/FFT}`$ $`\color[RGB]{197,188,187}\textsf{toggle, BPM/Speed/Position}`$<br>
$\color{orange}{\LARGE\bullet}$ &nbsp; $`\color{lightgray}\pmb{\textsf{Full output bundle}}`$ $`\color[RGB]{197,188,187}\textsf{HTML player + JSON import w/}`$ $`\color[RGB]{197,188,187}\textsf{ShaderToy plugin or 4 ShaderToy}`$ $`\color[RGB]{197,188,187}\textsf{tabs + PNG + REC 7.1 / 5.1 /}`$ $`\color[RGB]{197,188,187}\textsf{binaural tracks}`$<br>
$\color{orange}{\LARGE\bullet}$ &nbsp; **`--png`** $`\color[RGB]{197,188,187}\textsf{fast-compile alternative,}`$ $`\color[RGB]{197,188,187}\textsf{raw 8-bit samples via texelFetch}`$<br>
$\color{orange}{\LARGE\bullet}$ &nbsp; **`--no-rvq2`** $`\color[RGB]{197,188,187}\textsf{single-stage RVQ, ≈⅓ smaller}`$ $`\color[RGB]{197,188,187}\textsf{Sound, ≈4 dB SNR cost}`$<br>
$\color{orange}{\LARGE\bullet}$ &nbsp; **`--shadertoy`** $`\color{lightgray}\pmb{\textsf{builds}}`$ $`\color[RGB]{197,188,187}\textsf{no PNG anywhere, all data in}`$ $`\color[RGB]{197,188,187}\textsf{the shader, one bundle; the}`$ $`\color[RGB]{197,188,187}\textsf{whole song plays, the GUI stops}`$ $`\color[RGB]{197,188,187}\textsf{on the last row}`$<br>
$\color{orange}{\LARGE\bullet}$ &nbsp; **`ivec4`** $`\color{lightgray}\pmb{\textsf{data tabs}}`$ `--ivec4-tables` $`\color[RGB]{197,188,187}\textsf{big tables split across}`$ $`\color[RGB]{197,188,187}\textsf{Buffers A/B/C with per-tab}`$ $`\color[RGB]{197,188,187}\textsf{macro readers, under Firefox's}`$ $`\color[RGB]{197,188,187}\textsf{private-variable limit}`$<br>
$\color{orange}{\LARGE\bullet}$ &nbsp; $`\color{lightgray}\pmb{\textsf{Compact}}`$ **`_small.json`** $`\color[RGB]{197,188,187}\textsf{written by every ShaderToy}`$ $`\color[RGB]{197,188,187}\textsf{build: the same code without}`$ $`\color[RGB]{197,188,187}\textsf{comments and indentation}`$ $`\color[RGB]{197,188,187}\textsf{(skyscraper 892 → 672 KB)}`$<br>
$\color{orange}{\LARGE\bullet}$ &nbsp; $`\color{lightgray}\pmb{\textsf{ShaderToy level}}`$ $`\color[RGB]{197,188,187}\textsf{FAT knee at 0.90, then}`$ $`\color[RGB]{197,188,187}\textsf{a fixed make-up gain,}`$ $`\color[RGB]{197,188,187}\textsf{no limiter;}`$ `GAIN_ADJ` $`\color[RGB]{197,188,187}\textsf{at the top of Common}`$ $`\color[RGB]{197,188,187}\textsf{sets the volume}`$<br>
$\color{orange}{\LARGE\bullet}$ &nbsp; $`\color{lightgray}\pmb{\textsf{View modes}}`$ `START_VIEW` $`\color[RGB]{197,188,187}\textsf{click the bottom area:}`$ $`\color[RGB]{197,188,187}\textsf{oscilloscope, spectrum, collapsed}`$ $`\color[RGB]{197,188,187}\textsf{scope, no tracker grid, visualizer}`$ $`\color[RGB]{197,188,187}\textsf{only; the define in Common picks}`$ $`\color[RGB]{197,188,187}\textsf{the first: view 3 (no tracker}`$ $`\color[RGB]{197,188,187}\textsf{grid) by default,}`$ `--view N`<br>
$\color{orange}{\LARGE\bullet}$ &nbsp; $`\color{lightgray}\pmb{\textsf{Headphone FX}}`$ $`\color[RGB]{197,188,187}\textsf{off / maxi / soundfield /}`$ $`\color[RGB]{197,188,187}\textsf{binaural (3rd-order ambisonics,}`$ $`\color[RGB]{197,188,187}\textsf{SADIE KU100 filters); the page}`$ $`\color[RGB]{197,188,187}\textsf{opens on soundfield}`$<br>
$\color{orange}{\LARGE\bullet}$ &nbsp; $`\color{lightgray}\pmb{\textsf{FSR 1.0 upscaling}}`$ $`\color[RGB]{197,188,187}\textsf{sharp full screen; the render}`$ $`\color[RGB]{197,188,187}\textsf{scale steps down when frames}`$ $`\color[RGB]{197,188,187}\textsf{drop under 50 fps}`$<br>
$\color{orange}{\LARGE\bullet}$ &nbsp; $`\color{lightgray}\pmb{\textsf{CPU renders}}`$ `--mp3` `--mp3s51` `--wav` $`\color[RGB]{197,188,187}\textsf{the Sound tab's real output;}`$ $`\color[RGB]{197,188,187}\textsf{mp3s51 adds 7.1 / 5.1 WAVs +}`$ $`\color[RGB]{197,188,187}\textsf{MP3 Surround}`$<br>
$\color{orange}{\LARGE\bullet}$ &nbsp; $`\color{lightgray}\pmb{\textsf{Mouse control}}`$ $`\color[RGB]{197,188,187}\textsf{to horizontal scroll tracks}`$ $`\color[RGB]{197,188,187}\textsf{with rubber banding}`$ $`\color[RGB]{197,188,187}\textsf{and channel solo}`$<br>
$\color{orange}{\LARGE\bullet}$ &nbsp; $`\color{lightgray}\pmb{\textsf{Downsampling integrated with RVQ}}`$ `--downsample 1`, `2` or `4`<br>
$\color{orange}{\LARGE\bullet}$ &nbsp; **`--vec-dim 8`** $`\color[RGB]{197,188,187}\textsf{better results than}`$ `--downsample 2`<br>
$\color{orange}{\LARGE\bullet}$ &nbsp; $`\color{lightgray}\pmb{\textsf{Support for up to 32 channels}}`$<br>
$\color{orange}{\LARGE\bullet}$ &nbsp; **`--cut SEC`** $`\color[RGB]{197,188,187}\textsf{end the song at the last pattern}`$ $`\color[RGB]{197,188,187}\textsf{boundary by SEC;}`$ `--cap-180` $`\color[RGB]{197,188,187}\textsf{keeps the old 180 s cap}`$<br>
$\color{orange}{\LARGE\bullet}$ &nbsp; **`--simplegui`**, **`--verysimplegui`** $`\color[RGB]{197,188,187}\textsf{for lighter and simpler GUI}`$<br>
$\color{orange}{\LARGE\bullet}$ &nbsp; **`--background`** $`\color[RGB]{197,188,187}\textsf{writes only}`$ `SONG_background.html` $`\color[RGB]{197,188,187}\textsf{a fullscreen backdrop for a}`$ $`\color[RGB]{197,188,187}\textsf{website or a presentation: the visualizer}`$ $`\color[RGB]{197,188,187}\textsf{and the music, no tracker grid or controls,}`$ $`\color[RGB]{197,188,187}\textsf{resizes with the window}`$<br>

Convert any SymMOD, MED, IT, MPTM, XM, S3M, STM, MTM, MOD, M15, NST or WOW module into a ShaderToy shader, complete with visualization and a note/effect overlay view,
together with oscilloscope and spectrum rendering, fully customizable however you like!

Examples: <br>
&nbsp; % ./mod_player.sh beyond.mod --png --viz 6<br>
&nbsp; % ./mod_player.sh Firestorm.it --no-rvq2 --bitrate hi --viz 3<br>

---

> [!WARNING]
> **Don't release large MOD shaders publicly on ShaderToy.com.**
> I recently got banned for posting all my fancy MODs — proud that I'd squeezed them into the 64K stack — but the admin didn't take it lightly. If you want to use this:
> - Clone your shader as **Private** or **Unlisted**, **or**
> - Build your own with small MOD files.
>
> Large MODs take forever to load in embedded mode and crash Linux 3D graphics drivers. Users complain → you get banned. You've been warned.

<details>
<summary>🔧 <b>Why does it crash, technically?</b></summary>

The 64K stack-space limit. As shader local-variable usage approaches that ceiling, some Linux 3D drivers spill internal variables into that space when they shouldn't, and the driver crashes. The WebGL/ANGLE standard requires the 64K local-variable stack to be respected — apparently Linux 3D driver developers don't know this, or ignore it.

</details>

---

### Command-line reference

```math
\color[RGB]{148,141,140}\small
\begin{array}{l}
\strut\verb!mod2glsl_package % ./mod_player.sh --help!\\
\strut\verb!⚙️  defaults: --view 3 --upsample 2 --declip-ai --wide --dealias --beats --vlc-mix --bwe!\\
\strut\verb!              --mids 0.8 --auto-center --fx soundfield --binaural!\\
\strut\verb!usage: mod_player.py [-h] [--bamboo-verb] [--aura] [--wide] [--declip] [--declip-ai] [--no-declip] [--bwe [AMT]]!\\
\strut\verb!                     [--upsample N] [--16bit] [--inst-pan INST:PAN[,INST:PAN...]] [--pan CH PAN] [--sep [AMT]]!\\
\strut\verb!                     [--xbass [AMT]] [--xbass-post] [--glsl] [--mixrate {44,48}] [--shadertoy] [--auto-center]!\\
\strut\verb!                     [--lpf] [--dealias] [--modal-it] [--ivec4-tables] [--gain DB] [--no-modal-pseudo]!\\
\strut\verb!                     [--no-dc-remove] [--auto-decimate] [--decimate-max-trig N] [--decimate IDX:F,...]!\\
\strut\verb!                     [--drop-unused] [--modal-legato] [--only-model] [--sf-snr DB] [--no-synth] [--no-fm]!\\
\strut\verb!                     [--fm-snr DB] [--no-ddsp] [--modal-spread W] [--modal-snr DB] [--modal [THRESH]]!\\
\strut\verb!                     [--vc [auto|LIST]] [--vc-nmr DB] [--pseudo [N]] [--dolby [WET]] [--quad [WET]]!\\
\strut\verb!                     [--dts [WET]] [--razor [WET]] [--beats [WET]] [--no-beats] [--no-wide] [--no-dealias]!\\
\strut\verb!                     [--no-vlc-mix] [--no-auto-center] [--no-verysimplegui] [--no-bwe] [--no-mids] [--no-png]!\\
\strut\verb!                     [--no-xbass] [--mids [MIDS_DB]] [--fx {off,maxi,soundfield,binaural}] [--seg]!\\
\strut\verb!                     [--dolby-verb [WET]] [--helix [WET]] [--helix-cycle QUADS] [--no-reverb] [--no-simplegui]!\\
\strut\verb!                     [--downsample DOWNSAMPLE] [--bitrate {lo,med,hi,ultra}] [--bitrate-adaptive FLOOR]!\\
\strut\verb!                     [--no-bitrate-adaptive] [--vec-dim {2,4,8}] [--resampler {linear,bspline,lanczos3}] [--aa]!\\
\strut\verb!                     [--vlc-mix] [--vlc-nr] [--no-json] [--viz [0..40]] [--simplegui] [--cube-grid]!\\
\strut\verb!                     [--verysimplegui] [--no-scope] [--rechunk N] [--no-noskip] [--noskip-div N]!\\
\strut\verb!                     [--noskip-bands N] [--noskip-maxw PX] [--render-max-width PX] [--rechunk-html N]!\\
\strut\verb!                     [--samples] [--samples-dir SAMPLES_DIR] [--solo CH] [--positions A-B] [--intro-silence SEC]!\\
\strut\verb!                     [--mp3] [--mp3-secs SEC] [--xfade SAMPLES] [--start POS] [--compat] [--view N]!\\
\strut\verb!                     [--part N[-M]] [--verbose] [--effects] [--wfir-cutoff C] [--suppress LIST] [--wav [FILE]]!\\
\strut\verb!                     [--wav-secs S] [--mp3s51] [--s51-mix {lanes,ring}] [--s51-level {stereo,unit}]!\\
\strut\verb!                     [--s51-hard {60,90}] [--s51-lfe {off,surrendo}] [--s51-depth {on,off}] [--s51-kit {on,off}]!\\
\strut\verb!                     [--s51-lfloor {on,off}] [--s51-kbps KBPS] [--no-rec-surround] [--binaural] [--no-binaural]!\\
\strut\verb!                     [--mute-effect LIST] [--cap-180] [--cut SECONDS] [--size-budget-kb KB] [--no-rvq2]!\\
\strut\verb!                     [--background] [--sf] [--no-sf] [--preserve PRESERVE] [--raw-perc] [--no-raw-perc]!\\
\strut\verb!                     [--raw-perc-budget BYTES] [--png] [--export-midi [OUT.mid]] [--lut]!\\
\strut\verb!                     [--reverb-size {full,small}] [--reverb] [--no-reverb-3d] [--surround | --no-surround]!\\
\strut\verb!                     [--megabass | --no-megabass] [--xbass-bake | --no-xbass-bake]!\\
\strut\verb!                     [--xbass-bake-gain XBASS_BAKE_GAIN] [--ch-gain | --no-ch-gain] [--megabass-inst N,N]!\\
\strut\verb!                     [--megabass-depth MEGABASS_DEPTH] [--megabass-cutoff MEGABASS_CUTOFF]!\\
\strut\verb!                     [--phatbass | --no-phatbass] [--phatbass-mode {auto,sample,mix}] [--fat4x | --no-fat4x]!\\
\strut\verb!                     [--no-filters] [--no-dsp] [--fft-n {64,128,256,512,1024,2048}] [--max-compat]!\\
\strut\verb!                     modfile!\\
\strut\verb!!\\
\strut\verb!SymMOD/MED/IT/MPTM/XM/S3M/STM/MTM/MOD/M15/NST/WOW → HTML player + ShaderToy GLSL (+ optional PNG samples).!\\
\strut\verb!!\\
\strut\verb!positional arguments:!\\
\strut\verb!  modfile               .symmod / .med (.mmd0-.mmd3 / .mmdc) / .it / .mptm / .xm / .s3m / .stm / .mtm / .mod /!\\
\strut\verb!                        .m15 / .nst / .wow file to play!
\end{array}
```

---

## $${\color{plum}\textsf{👋 About the author}}$$

I've been an audio guy my whole life. At 6 years old I was picked from the crowd and told *"you — must do music,"* so from age 6 to 16 I learned piano and music theory. I write small tunes — nothing too amazing, but at least I can call them my own. You can find them on my SoundCloud:

🎧 **https://soundcloud.com/analogintelligence**

---

### Requirements

```bash
cd mod2glsl_package
./install.sh
```

`install.sh` makes `.venv` in the package folder with numpy, scipy, Pillow and scikit-learn, using `python3` from
PATH (3.9 or newer). `PYTHON=/path/to/python3 ./install.sh` picks another Python, and
`VENV_ARGS=--system-site-packages ./install.sh` reuses the packages that Python already has. If `./install.sh`
answers "permission denied" (some unzip tools drop the execute bit), run `bash install.sh` and
`bash mod_player.sh SONG.mod` instead.

Optional:
- `--mp3` / `--wav` (the Sound tab rendered on the CPU): an Apple silicon Mac and the Xcode Command Line Tools
  (`xcode-select --install`); `--mp3` also needs `ffmpeg` or `lame`. The shader compilers are in the package.
- REC 7.1 / 5.1 / binaural tracks: `node` (Node.js) plus what `--mp3` needs.
- SYNTHGRI-LA's gradient refinement: PyTorch (`.venv/bin/pip install torch`).

---

## $${\color{gold}\textsf{🚀 Usage}}$$

### Basic conversion

```bash
% ./mod_player.sh yourfavorite.mod
```

The standalone HTML player (the default recipe, 48 kHz). The files go to `output/yourfavorite/` in the folder you
run it from; `MOD2GLSL_OUT=/some/folder ./mod_player.sh ...` puts them in `/some/folder/yourfavorite/` instead.

### ShaderToy build

```bash
% ./mod_player.sh --shadertoy mods/intro6.s3m
```

No PNG at all: every table is in the shader (44.1 kHz, ShaderToy's Sound rate). Import
`output/intro6/intro6-glsl_shadertoy_small.json` with the plug-in. The site plays the whole song and the
GUI stops on its last row (`--cap-180` keeps the old 180 s). Add `--ivec4-tables` to keep every table a plain
`ivec4` array in data tabs (Buffers A/B/C). The demo songs are in `mods/` (`intro6.s3m`,
`med_11thhour.med`).

> [!NOTE]
> Smaller mods load faster: shadertoy.com compiles the whole shader when it loads the JSON (SKYSCRAPER.S3M with
> `--modal --vc`: about 6.5 s in Firefox). For a big song, `--modal`, `--vc`, `--cut` or a lower
> `--bitrate-adaptive` floor make it smaller and faster to load (below).

### Other formats

```bash
% ./mod_player.sh mods/med_11thhour.med    # also .mmd0-.mmd3 / .mmdc, .stm, .mtm, .m15, .wow
```

MED / OctaMED, STM and MTM songs are first converted to an `.it` next to the song (here `mods/med_11thhour.it`;
`mod2glsl/fmt2it.py`, a port of the Surrealizer app's loaders); the build then plays that. M15 (15-instrument
Soundtracker) and WOW (Mod's Grave, 8 channels) songs become a standard MOD next to the song first (`fmt2it.py`
too); MPTM (OpenMPT) plays as IT and NST (NoiseTracker) as MOD.

### Smaller and faster

```bash
% ./mod_player.sh --shadertoy song.xm --modal      # SYNTHGRI-LA: harmonic samples as synth models
% ./mod_player.sh --shadertoy song.xm --vc         # voice codec for long vocal samples
% ./mod_player.sh --shadertoy song.xm --cut 3:00   # end at the last pattern boundary by 3:00
% ./mod_player.sh song.xm --no-rec-surround        # skip the REC 7.1 / 5.1 render (faster build)
```

### Generated files

For `mods/intro6.s3m`, the ShaderToy build above writes to `output/intro6/`:

| File | Purpose |
|---|---|
| 🌐 `intro6-glsl_player.html` | The player page: self-contained, plays anywhere |
| 📦 `intro6-glsl_shadertoy_small.json` | ShaderToy import: the one to load with the plug-in |
| 📦 `intro6-glsl_shadertoy.json` | The same, with comments and indentation |
| 🟦 `intro6-glsl_shadertoy_common.glsl` | Common tab |
| 🟨 `intro6-glsl_shadertoy_bufferA.glsl` | Buffer A tab |
| 🟧 `intro6-glsl_shadertoy_image.glsl` | Image tab |
| 🟩 `intro6-glsl_shadertoy_sound.glsl` | Sound tab |
| 🎞️ `intro6-glsl_player_rec71.js`, `_rec51.js`, `_recbin.js` | REC's 7.1 / 5.1 / binaural tracks: keep them beside the `.html` |

The default build (`./mod_player.sh mods/intro6.s3m`) names its files `intro6-png_…` and adds the data PNG
(`intro6-png_player_data.png`, also inside the `.html`); it writes the JSON and the tabs only with `--glsl`.

### Setup on shadertoy.com

1. Install the ShaderToy plug-in in Firefox: https://github.com/mewza/shadertoy_plugin
2. Import `intro6-glsl_shadertoy_small.json` with the plug-in: it sets up every tab and its channels.
3. The `.glsl` files are the same tabs, for reading or diffing.

### In the player

- Click the bottom area of the picture to cycle the views: oscilloscope → spectrum → collapsed scope → no tracker
  grid → visualizer only. `#define START_VIEW` at the top of the Common tab picks the opening view (0–4; 3 = no tracker grid by default,
  `--view N` at build time).
- Drag the tracker sideways to scroll the tracks, with rubber banding.
- 🎧 menu (bottom right): off / maxi / soundfield / binaural; the page opens on soundfield, the **A** key cycles them.
- **REC** records an MP4 of the page; the codec button beside it picks AAC 320 / ALAC stereo, AAC 7.1, AAC 5.1 or
  AAC binaural (it starts on AAC 5.1).
- Hold **SHIFT** and move the mouse up / down over the picture to zoom; double-click resets.
- Page options: `PAGE.html?bin=1` starts on binaural, `?bindb=-5` plays binaural 5 dB quieter, `?fsr=0` turns
  FSR off.

---

## $${\color{mediumseagreen}\textsf{⚙️ How it works}}$$

### 1. Loading

Each format has its own loader. MOD, NST, S3M, XM, IT and MPTM are read directly; SymMOD goes through
`symmod2it.py` and MED / STM / MTM through `fmt2it.py`, both into IT; M15 and WOW become a standard MOD first
(`fmt2it.py`).

### 2. Samples

- 2-stage residual vector quantization: K-means codebooks, `--vec-dim` 2 / 4 / 8 samples per vector
- Each sample's bitrate tier (lo / med / hi / ultra) follows how much of its energy is high frequency
- Low-bandwidth samples are decimated; loop seams are patched so the codes don't break the loop
- Long vocals can use the voice codec (`--vc`), harmonic instruments SYNTHGRI-LA's synth models (`--modal`)

### 3. Patterns

Patterns are RLE-compressed (a bitmap of the used cells + a dictionary of cells), with row-start tables for O(1)
row seek.

### 4. Where the data lives

- **`--png`**: one data PNG, read with `texelFetch`; the HTML page carries it inside.
- **`--shadertoy`**: `const ivec4` tables in the shader. With `--ivec4-tables` they go to data tabs: Buffers A/B/C
  write their tables into their pixels (alpha channel only), and the Sound and Image tabs read those pixels through
  `#define` readers that Common declares and each tab redefines. Without it, tables over Firefox's private-variable
  budget are moved inline.

### 5. Playback

- The Sound tab computes the song sample by sample: the pattern engine walks the rows and mixes up to 32 channels
  with the chosen resampler. IT songs in `--png` builds play on the NNA engine: a per-tick table of voices (New Note
  Actions, envelopes, fadeout) baked at build time.
- DSP: 3D surround, the FAT soft knee, per-channel gain.
- Buffer D draws the tracker grid, the oscilloscope / spectrum and the visualizer behind them; the Image tab
  shows Buffer D. Buffer A follows the song for the scope, the spectrum and the player state.
- The HTML player runs the same shaders in WebGL and adds the headphone FX, REC and FSR upscaling.

---

## $${\color{tomato}\textsf{🔬 Technical details}}$$

### Data format

**`--png` data PNG**

- A 1024 × 1024 `RGBA8` PNG, read with `texelFetch`
- Samples as raw 8-bit, with the patterns and tables beside them
- In the JSON: one copy for Sound and a 13.5 KB copy (header + pattern tables) for Buffer A

**Embedded (`--shadertoy`)**

- `const ivec4` arrays: four int32 per entry, 4 bytes per int32
- The RVQ codebooks and codes, the pattern bitmap and dictionary, the sample table
- With `--ivec4-tables`: data tabs in Buffers A/B/C, their pixels in the alpha channel only

### Limitations

> [!CAUTION]
> - shadertoy.com keeps no custom textures: a `--png` JSON loses its data PNG there, so build with `--shadertoy` for the site
> - Big songs compile slowly in embedded (`--shadertoy`) mode and can crash weak drivers (see the warning above)
> - MED: synth / hybrid instruments play without their synth sequences; MTM: MultiTracker's speed/tempo reset rule is not carried
> - `--modal-it` (SYNTHGRI-LA on IT and SymMOD) is experimental

---

## $${\color{coral}\textsf{🎛️ IT effects reference}}$$

How each build plays IT commands; MPTM, SymMOD, MED, STM and MTM songs load as IT. ✓ supported · ≈ approximate · – not supported

<div align="center">

| Command | Effect | `--png` (default) | `--shadertoy` |
|---|---|:-:|:-:|
| `Axx` | Set speed | ✓ | ✓ |
| `Bxx` | Jump to order | ✓ | ≈ |
| `Cxx` | Break to row | ✓ | ≈ |
| `Dxy` | Volume slide, fine `DxF` / `DFx` | ✓ | ✓ |
| `Exx` / `Fxx` | Pitch slide down / up | ✓ | ≈ |
| `Gxx` | Tone portamento | ✓ | ≈ |
| `Hxy` | Vibrato | ✓ | ≈ |
| `Ixy` | Tremor | ✓ | – |
| `Jxy` | Arpeggio | ✓ | ✓ |
| `Kxy` | Vibrato + volume slide | ✓ | ✓ |
| `Lxy` | Tone portamento + volume slide | ✓ | ✓ |
| `Mxx` | Set channel volume | ✓ | – |
| `Nxy` | Channel volume slide | ✓ | – |
| `Oxx` | Sample offset | ✓ | ✓ |
| `Pxy` | Panning slide | ✓ | – |
| `Qxy` | Retrigger | ✓ | – |
| `Rxy` | Tremolo | ✓ | ✓ |
| `S8x` | Set panning | ✓ | – |
| `SBx` | Pattern loop | ✓ | – |
| `SCx` | Note cut | ✓ | ✓ |
| `SDx` | Note delay | ✓ | ≈ |
| `Txx` | Set tempo | ✓ | ✓ |
| `T0x` / `T1x` | Tempo slide | ✓ | – |
| `Uxy` | Fine vibrato | ✓ | ≈ |
| `Vxx` | Set global volume | ✓ | – |
| `Wxy` | Global volume slide | ✓ | – |
| `Xxx` | Set panning | ✓ | – |
| `v00`–`v64` | Volume column: set volume | ✓ | ✓ |
| `a` / `b` | Volume column: fine volume slide up / down | ✓ | – |
| `c` / `d` | Volume column: volume slide up / down | ✓ | – |
| `e` / `f` | Volume column: pitch slide down / up | ✓ | – |
| `p00`–`p64` | Volume column: set panning | ✓ | – |
| `g` | Volume column: tone portamento | ✓ | – |
| `h` | Volume column: vibrato depth | ✓ | – |
| `===` / `^^^` | Note off / note cut | ✓ | – |

</div>

Not supported in either build: `SEx` pattern delay, `S0x`–`S7x` / `S9x` / `SAx` / `SFx`, `Yxy` panbrello, `Zxx` MIDI macro, `~~~` note fade.

---

## $${\color{dodgerblue}\textsf{🛠️ Advanced usage}}$$

### Default settings

Every build starts with these (the first line of `--help`):

```bash
--view 3 --upsample 2 --declip-ai --wide --dealias --beats --vlc-mix --bwe \
--mids 0.8 --auto-center --fx soundfield --binaural
```

### Sample quality and size

```bash
% ./mod_player.sh song.it --shadertoy --bitrate-adaptive med             # lower floor: smaller
% ./mod_player.sh song.it --shadertoy --no-bitrate-adaptive --bitrate hi # one bitrate for all
% ./mod_player.sh song.it --shadertoy --vec-dim 8                        # 8 samples per vector
% ./mod_player.sh song.it --downsample 2                                 # 22 kHz samples
% ./mod_player.sh song.it --only-model                                   # SYNTHGRI-LA everywhere
```

With `--bitrate-adaptive`, samples with a lot of high frequencies still go up to ultra. `--downsample 2` keeps
cymbals and rides at the full rate; `--only-model` models every sample a model can do.

### Parts of a song

```bash
% ./mod_player.sh song.s3m --positions 35-36   # order positions 35..36 only (0-based)
% ./mod_player.sh song.s3m --solo 3            # channel 3 alone (1-based)
% ./mod_player.sh song.s3m --samples           # every sample as a WAV (no build)
% ./mod_player.sh song.s3m --export-midi       # the notes as a MIDI file (no build)
```

### Audio files

```bash
% ./mod_player.sh song.xm --glsl --mp3   # + an MP3 of the ShaderToy Sound tab (CPU render)
% ./mod_player.sh song.xm --wav          # only a WAV of the Sound tab (no page, no JSON)
% ./mod_player.sh song.xm --mp3s51       # + 7.1 / 5.1 WAVs (+ MP3 Surround with its encoder)
```

### Look

```bash
% ./mod_player.sh song.mod --viz             # list the visualizers
% ./mod_player.sh song.mod --melee           # one-word flags: --skyscraper, --twister, ...
% ./mod_player.sh song.mod --verysimplegui   # minimal GUI (also --simplegui, --no-scope)
% ./mod_player.sh song.mod --fx binaural     # the page starts on binaural (default: soundfield)
% ./mod_player.sh song.mod --view 0          # opens with the tracker grid (default: view 3, without it)
```

### Testing

Try the demo songs in `mods/`:

```bash
% ./mod_player.sh mods/intro6.s3m
% ./mod_player.sh --shadertoy mods/intro6.s3m
% ./mod_player.sh mods/med_11thhour.med
```

---

## $${\color{salmon}\textsf{🚨 Troubleshooting}}$$

| Problem | Solution |
|---|---|
| 🟥 Firefox: "Total size of declared private variables exceeds implementation-defined limit" | Build with `--shadertoy --ivec4-tables`: the tables go to data tabs in Buffers A/B/C |
| 🟧 The build log says a tab "WILL FAIL" | Make the data smaller: `--modal`, `--vc`, `--cut` or a lower `--bitrate-adaptive` floor |
| 🟨 A `--png` JSON loads on shadertoy.com but stays silent or black | The site drops the data PNG: build with `--shadertoy` |
| 🟦 Slow first load on shadertoy.com | `--modal`, `--vc` or `--cut` (see Smaller and faster) |
| 🟪 REC shows 7.1 / 5.1 greyed out | The build needs `node` and the `--mp3` tools to write `_rec71.js` / `_rec51.js`; keep them beside the page |
| 🟫 The build takes long | `--no-rec-surround` skips the REC 7.1 / 5.1 render (about three minutes for a 4-minute song) |
| ⬜ The site plays too quiet or too loud | `--gain DB` drives the mix into the soft knee before FAT |

---

## $${\color{lightgray}\textsf{📜 Credits \\& License}}$$

Created for converting tracker modules (SymMOD, MED, IT, MPTM, XM, S3M, STM, MTM, MOD, M15, NST, WOW) to ShaderToy and standalone HTML.
Based on the ProTracker specification and the ShaderToy audio API. The bundled third-party parts and their licenses
are in the package's `LICENSES/` folder.

**License:** Free for non-commercial use. Contact the author for any other use.

### Contact

👤 **Orblivius** &nbsp;&nbsp; <subband@gmail.com><br>

Please support this tremendous effort that took many years to refine. Go to the top and 
click on Donate Now button. Thank you!

### Links

- 🎨 [ShaderToy](https://www.shadertoy.com/)
- 🧩 [ShaderToy plug-in for Firefox](https://github.com/mewza/shadertoy_plugin)
- 📦 [The Mod Archive](https://modarchive.org/)
- 📘 [ProTracker Spec](http://16-bits.org/mod/)

<div align="center">

---

$${\small\color{gray}\textsf{Made with ♥ and questionable amounts of caffeine}}$$

</div>
