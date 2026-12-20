<div align="center">

# $${\color{cyan}{\normalsize\textsf{🎵}}\ {\Huge\textsf{MOD2GLSL v2.0}}\ {\Huge\textsf{🎵}}}$$
![Version](https://img.shields.io/badge/version-2.0-orange?style=flat-square)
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

$${\Large\color[RGB]{184,170,156}\textsf{SymMOD, IT, XM, S3M, MTM, MED, and MOD player engine - now with Synthgri-la AI}}$$
$${\Large\color[RGB]{184,170,156}\textsf{that replaces samples with soft-synth models that mimic samples in the mod}}$$
$${\Large\color[RGB]{184,170,156}\textsf{and renders into standalone HTML page and ShaderToy shader}}$$
$${\Large\color[RGB]{184,170,156}\textsf{w/ 5.1 and 7.1 Surround sound VBAP360 mixer}}$$
$${\Large\color{lightgray}\textsf{© 2026 Orblivius — All rights reserved}}$$

$${\LARGE\color{deepskyblue}\textsf{🎬 Live demo}}$$

https://github.com/user-attachments/assets/14213d1d-1a07-40e6-b30e-4db7a50b8cd8

<samp>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;$`{\color{orange}\mmlToken{mtext}[fontfamily="ui-monospace,SFMono-Regular,SF Mono,Menlo,Consolas,Liberation Mono,monospace",fontweight="bold"]{SKYSCRAPER.S3M}}`$ • <a href="https://www.shadertoy.com/view/NfXfRS">shadertoy.com/view/NfXfRS</a></samp>

</div>

## $${\color{cyan}\textsf{📖 Overview}}$$

`mod_player.sh` converts mod files into a standalone, self-contained HTML page and a ShaderToy JSON that you load
with the [ShaderToy plug-in](https://github.com/mewza/shadertoy_plugin). It has two modes:

- **`--png`** (the default): the mod is embedded in a PNG.
- **`--shadertoy`**: the mod is embedded in the code, for shadertoy.com. These are the most efficient builds: a JSON
  that you import with the ShaderToy plug-in.

I made a plug-in build that works with the current shadertoy.com website (it may stop working if they change the
website). Here's the Firefox build, working as of today, Dec 19, 2026: https://github.com/mewza/shadertoy_plugin

## $${\color{orange}\textsf{✨ Features}}$$

$\color{orange}{\LARGE\bullet}$ &nbsp; $`\color{lightgray}\mmlToken{mtext}[fontfamily="-apple-system,BlinkMacSystemFont,Segoe UI,Noto Sans,Helvetica,Arial,sans-serif",fontweight="bold"]{2-stage Residual VQ}`$ $`\color[RGB]{184,170,156}\textsf{K-means sample compression,}`$ $`\color[RGB]{184,170,156}\textsf{≈14.7 dB SNR at ≈2.1 bits/sample}`$<br>
$\color{orange}{\LARGE\bullet}$ &nbsp; $`\color{lightgray}\mmlToken{mtext}[fontfamily="-apple-system,BlinkMacSystemFont,Segoe UI,Noto Sans,Helvetica,Arial,sans-serif",fontweight="bold"]{Per-sample FFT bandwidth analysis}`$ $`\color[RGB]{184,170,156}\textsf{auto-decimates low-bandwidth}`$ $`\color[RGB]{184,170,156}\textsf{samples, preserves HF shimmer}`$<br>
$\color{orange}{\LARGE\bullet}$ &nbsp; $`\color{lightgray}\mmlToken{mtext}[fontfamily="-apple-system,BlinkMacSystemFont,Segoe UI,Noto Sans,Helvetica,Arial,sans-serif",fontweight="bold"]{Loop-seam smoothing}`$ $`\color[RGB]{184,170,156}\textsf{patches post-loop guard so VQ}`$ $`\color[RGB]{184,170,156}\textsf{doesn't break loop boundaries}`$<br>
$\color{orange}{\LARGE\bullet}$ &nbsp; $`\color{lightgray}\mmlToken{mtext}[fontfamily="-apple-system,BlinkMacSystemFont,Segoe UI,Noto Sans,Helvetica,Arial,sans-serif",fontweight="bold"]{Configurable resampler}`$ $`\color[RGB]{184,170,156}\textsf{linear, B-spline, or Lanczos-3}`$<br>
$\color{orange}{\LARGE\bullet}$ &nbsp; $`\color{lightgray}\mmlToken{mtext}[fontfamily="-apple-system,BlinkMacSystemFont,Segoe UI,Noto Sans,Helvetica,Arial,sans-serif",fontweight="bold"]{3D Surround, PhatBass, Comb Reverb, FAT}`$ $`\color[RGB]{184,170,156}\textsf{Hilbert bass enhance +}`$ $`\color[RGB]{184,170,156}\textsf{channel-pair widening}`$<br>
$\color{orange}{\LARGE\bullet}$ &nbsp; $`\color{lightgray}\mmlToken{mtext}[fontfamily="-apple-system,BlinkMacSystemFont,Segoe UI,Noto Sans,Helvetica,Arial,sans-serif",fontweight="bold"]{RLE pattern compression}`$ $`\color[RGB]{184,170,156}\textsf{bitmap + dictionary +}`$ $`\color[RGB]{184,170,156}\textsf{O(1) row seek}`$<br>
$\color{orange}{\LARGE\bullet}$ &nbsp; **`ivec4`** $`\color{lightgray}\mmlToken{mtext}[fontfamily="-apple-system,BlinkMacSystemFont,Segoe UI,Noto Sans,Helvetica,Arial,sans-serif",fontweight="bold"]{chunked data loader}`$ $`\color[RGB]{184,170,156}\textsf{4 bytes per int32,}`$ $`\color[RGB]{184,170,156}\textsf{beats GLSL array limits}`$<br>
$\color{orange}{\LARGE\bullet}$ &nbsp; $`\color{lightgray}\mmlToken{mtext}[fontfamily="-apple-system,BlinkMacSystemFont,Segoe UI,Noto Sans,Helvetica,Arial,sans-serif",fontweight="bold"]{41 built-in visualizers}`$ `--viz 0..40` $`\color[RGB]{184,170,156}\textsf{without a number,}`$ $`\color[RGB]{184,170,156}\textsf{it lists them}`$<br>
$\color{orange}{\LARGE\bullet}$ &nbsp; $`\color{lightgray}\mmlToken{mtext}[fontfamily="-apple-system,BlinkMacSystemFont,Segoe UI,Noto Sans,Helvetica,Arial,sans-serif",fontweight="bold"]{Tracker style UI}`$ $`\color[RGB]{184,170,156}\textsf{pattern grid, oscilloscope/FFT}`$ $`\color[RGB]{184,170,156}\textsf{toggle, BPM/Speed/Position}`$<br>
$\color{orange}{\LARGE\bullet}$ &nbsp; $`\color{lightgray}\mmlToken{mtext}[fontfamily="-apple-system,BlinkMacSystemFont,Segoe UI,Noto Sans,Helvetica,Arial,sans-serif",fontweight="bold"]{Full output bundle}`$ $`\color[RGB]{184,170,156}\textsf{HTML player + JSON import w/}`$ $`\color[RGB]{184,170,156}\textsf{ShaderToy plugin or 4 ShaderToy}`$ $`\color[RGB]{184,170,156}\textsf{tabs + PNG + REC 7.1 / 5.1 /}`$ $`\color[RGB]{184,170,156}\textsf{binaural tracks}`$<br>
$\color{orange}{\LARGE\bullet}$ &nbsp; **`--png`** $`\color[RGB]{184,170,156}\textsf{fast-compile alternative,}`$ $`\color[RGB]{184,170,156}\textsf{raw 8-bit samples via texelFetch}`$<br>
$\color{orange}{\LARGE\bullet}$ &nbsp; **`--no-rvq2`** $`\color[RGB]{184,170,156}\textsf{single-stage RVQ, ≈⅓ smaller}`$ $`\color[RGB]{184,170,156}\textsf{Sound, ≈4 dB SNR cost}`$<br>
$\color{orange}{\LARGE\bullet}$ &nbsp; $`\color{lightgray}\mmlToken{mtext}[fontfamily="-apple-system,BlinkMacSystemFont,Segoe UI,Noto Sans,Helvetica,Arial,sans-serif",fontweight="bold"]{8 module formats}`$ $`\color[RGB]{184,170,156}\textsf{SymMOD, IT, XM, S3M, MOD,}`$ $`\color[RGB]{184,170,156}\textsf{MED, STM, MTM (MED / STM / MTM}`$ $`\color[RGB]{184,170,156}\textsf{via fmt2it.py, a port of the}`$ $`\color[RGB]{184,170,156}\textsf{Surrealizer app's loaders)}`$<br>
$\color{orange}{\LARGE\bullet}$ &nbsp; **`--shadertoy`** $`\color{lightgray}\mmlToken{mtext}[fontfamily="-apple-system,BlinkMacSystemFont,Segoe UI,Noto Sans,Helvetica,Arial,sans-serif",fontweight="bold"]{builds}`$ $`\color[RGB]{184,170,156}\textsf{no PNG anywhere, all data in}`$ $`\color[RGB]{184,170,156}\textsf{the shader, one bundle; the}`$ $`\color[RGB]{184,170,156}\textsf{whole song plays, the GUI stops}`$ $`\color[RGB]{184,170,156}\textsf{on the last row}`$<br>
$\color{orange}{\LARGE\bullet}$ &nbsp; **`ivec4`** $`\color{lightgray}\mmlToken{mtext}[fontfamily="-apple-system,BlinkMacSystemFont,Segoe UI,Noto Sans,Helvetica,Arial,sans-serif",fontweight="bold"]{data tabs}`$ `--ivec4-tables` $`\color[RGB]{184,170,156}\textsf{big tables split across}`$ $`\color[RGB]{184,170,156}\textsf{Buffers A/B/C with per-tab}`$ $`\color[RGB]{184,170,156}\textsf{macro readers, under Firefox's}`$ $`\color[RGB]{184,170,156}\textsf{private-variable limit}`$<br>
$\color{orange}{\LARGE\bullet}$ &nbsp; $`\color{lightgray}\mmlToken{mtext}[fontfamily="-apple-system,BlinkMacSystemFont,Segoe UI,Noto Sans,Helvetica,Arial,sans-serif",fontweight="bold"]{Compact}`$ **`_small.json`** $`\color[RGB]{184,170,156}\textsf{written by every ShaderToy}`$ $`\color[RGB]{184,170,156}\textsf{build: the same code without}`$ $`\color[RGB]{184,170,156}\textsf{comments and indentation}`$ $`\color[RGB]{184,170,156}\textsf{(skyscraper 892 → 672 KB)}`$<br>
$\color{orange}{\LARGE\bullet}$ &nbsp; $`\color{lightgray}\mmlToken{mtext}[fontfamily="-apple-system,BlinkMacSystemFont,Segoe UI,Noto Sans,Helvetica,Arial,sans-serif",fontweight="bold"]{Adaptive RVQ bitrate}`$ `--bitrate-adaptive` $`\color[RGB]{184,170,156}\textsf{each sample's tier set by its}`$ $`\color[RGB]{184,170,156}\textsf{HF share, cymbals and hi-hats}`$ $`\color[RGB]{184,170,156}\textsf{get ultra}`$<br>
$\color{orange}{\LARGE\bullet}$ &nbsp; $`\color{lightgray}\mmlToken{mtext}[fontfamily="-apple-system,BlinkMacSystemFont,Segoe UI,Noto Sans,Helvetica,Arial,sans-serif",fontweight="bold"]{Voice codec}`$ `--vc` $`\color[RGB]{184,170,156}\textsf{long vocal samples as a}`$ $`\color[RGB]{184,170,156}\textsf{harmonic + noise model, bits}`$ $`\color[RGB]{184,170,156}\textsf{set by a masking model}`$ $`\color[RGB]{184,170,156}\textsf{(cotton.xm 3.20 → 2.34 MB)}`$<br>
$\color{orange}{\LARGE\bullet}$ &nbsp; $`\color{lightgray}\mmlToken{mtext}[fontfamily="-apple-system,BlinkMacSystemFont,Segoe UI,Noto Sans,Helvetica,Arial,sans-serif",fontweight="bold"]{SYNTHGRI-LA v2.0}`$ `--modal` $`\color[RGB]{184,170,156}\textsf{harmonic samples as synth}`$ $`\color[RGB]{184,170,156}\textsf{models, partial envelopes}`$ $`\color[RGB]{184,170,156}\textsf{20–70× smaller than PCM, or}`$ $`\color[RGB]{184,170,156}\textsf{source-filter / FM patches}`$<br>
$\color{orange}{\LARGE\bullet}$ &nbsp; $`\color{lightgray}\mmlToken{mtext}[fontfamily="-apple-system,BlinkMacSystemFont,Segoe UI,Noto Sans,Helvetica,Arial,sans-serif",fontweight="bold"]{Per-channel gain}`$ $`\color[RGB]{184,170,156}\textsf{one constant per channel from}`$ $`\color[RGB]{184,170,156}\textsf{its loudest note (instrument}`$ $`\color[RGB]{184,170,156}\textsf{peak × note volume, every order)}`$<br>
$\color{orange}{\LARGE\bullet}$ &nbsp; $`\color{lightgray}\mmlToken{mtext}[fontfamily="-apple-system,BlinkMacSystemFont,Segoe UI,Noto Sans,Helvetica,Arial,sans-serif",fontweight="bold"]{ShaderToy level}`$ $`\color[RGB]{184,170,156}\textsf{FAT knee stops at 0.90, then}`$ $`\color[RGB]{184,170,156}\textsf{a fixed ×1.446 make-up gain,}`$ $`\color[RGB]{184,170,156}\textsf{no limiter}`$<br>
$\color{orange}{\LARGE\bullet}$ &nbsp; $`\color{lightgray}\mmlToken{mtext}[fontfamily="-apple-system,BlinkMacSystemFont,Segoe UI,Noto Sans,Helvetica,Arial,sans-serif",fontweight="bold"]{NNA engine for IT}`$ $`\color[RGB]{184,170,156}\textsf{New Note Actions, envelopes}`$ $`\color[RGB]{184,170,156}\textsf{and fadeout, checked against}`$ $`\color[RGB]{184,170,156}\textsf{MikIT at 44.1 and 48 kHz}`$<br>
$\color{orange}{\LARGE\bullet}$ &nbsp; $`\color{lightgray}\mmlToken{mtext}[fontfamily="-apple-system,BlinkMacSystemFont,Segoe UI,Noto Sans,Helvetica,Arial,sans-serif",fontweight="bold"]{One data PNG per}`$ **`--png`** $`\color{lightgray}\mmlToken{mtext}[fontfamily="-apple-system,BlinkMacSystemFont,Segoe UI,Noto Sans,Helvetica,Arial,sans-serif",fontweight="bold"]{json}`$ $`\color[RGB]{184,170,156}\textsf{Sound + a 13.5 KB Buffer A}`$ $`\color[RGB]{184,170,156}\textsf{copy (cotton.xm 2.34 → 1.36 MB)}`$<br>
$\color{orange}{\LARGE\bullet}$ &nbsp; $`\color{lightgray}\mmlToken{mtext}[fontfamily="-apple-system,BlinkMacSystemFont,Segoe UI,Noto Sans,Helvetica,Arial,sans-serif",fontweight="bold"]{View modes}`$ `START_VIEW` $`\color[RGB]{184,170,156}\textsf{click the bottom area:}`$ $`\color[RGB]{184,170,156}\textsf{oscilloscope, spectrum, collapsed}`$ $`\color[RGB]{184,170,156}\textsf{scope, no tracker grid, visualizer}`$ $`\color[RGB]{184,170,156}\textsf{only; the define in Common picks}`$ $`\color[RGB]{184,170,156}\textsf{the first}`$<br>
$\color{orange}{\LARGE\bullet}$ &nbsp; $`\color{lightgray}\mmlToken{mtext}[fontfamily="-apple-system,BlinkMacSystemFont,Segoe UI,Noto Sans,Helvetica,Arial,sans-serif",fontweight="bold"]{REC to MP4}`$ $`\color[RGB]{184,170,156}\textsf{the player records what it}`$ $`\color[RGB]{184,170,156}\textsf{shows, with AAC 320 / ALAC}`$ $`\color[RGB]{184,170,156}\textsf{stereo, AAC 7.1 / 5.1 or AAC}`$ $`\color[RGB]{184,170,156}\textsf{binaural audio}`$<br>
$\color{orange}{\LARGE\bullet}$ &nbsp; $`\color{lightgray}\mmlToken{mtext}[fontfamily="-apple-system,BlinkMacSystemFont,Segoe UI,Noto Sans,Helvetica,Arial,sans-serif",fontweight="bold"]{Headphone FX}`$ $`\color[RGB]{184,170,156}\textsf{off / maxi / soundfield /}`$ $`\color[RGB]{184,170,156}\textsf{binaural (3rd-order ambisonics,}`$ $`\color[RGB]{184,170,156}\textsf{SADIE KU100 filters)}`$<br>
$\color{orange}{\LARGE\bullet}$ &nbsp; $`\color{lightgray}\mmlToken{mtext}[fontfamily="-apple-system,BlinkMacSystemFont,Segoe UI,Noto Sans,Helvetica,Arial,sans-serif",fontweight="bold"]{FSR 1.0 upscaling}`$ $`\color[RGB]{184,170,156}\textsf{sharp full screen; the render}`$ $`\color[RGB]{184,170,156}\textsf{scale steps down when frames}`$ $`\color[RGB]{184,170,156}\textsf{drop under 50 fps}`$<br>
$\color{orange}{\LARGE\bullet}$ &nbsp; $`\color{lightgray}\mmlToken{mtext}[fontfamily="-apple-system,BlinkMacSystemFont,Segoe UI,Noto Sans,Helvetica,Arial,sans-serif",fontweight="bold"]{New visualizers}`$ `--twister` `--nullpunkt` `--melee` `--crystal` $`\color[RGB]{184,170,156}\textsf{every visualizer also has a}`$ $`\color[RGB]{184,170,156}\textsf{one-word flag: skyscraper = viz 18}`$<br>
$\color{orange}{\LARGE\bullet}$ &nbsp; $`\color{lightgray}\mmlToken{mtext}[fontfamily="-apple-system,BlinkMacSystemFont,Segoe UI,Noto Sans,Helvetica,Arial,sans-serif",fontweight="bold"]{CPU renders}`$ `--mp3` `--mp3s51` `--wav` $`\color[RGB]{184,170,156}\textsf{the Sound tab's real output;}`$ $`\color[RGB]{184,170,156}\textsf{mp3s51 adds 7.1 / 5.1 WAVs +}`$ $`\color[RGB]{184,170,156}\textsf{MP3 Surround}`$<br>

Convert any MOD, S3M, XM, IT, SymMOD, MED, STM, or MTM into a ShaderToy shader, complete with visualization and a note/effect overlay view,
together with oscilloscope and spectrum rendering, fully customizable however you like!

Examples: <br>
&nbsp; % ./mod_player.sh beyond.mod --png --viz 6<br>
&nbsp; % ./mod_player.sh Firestorm.it --no-rvq2 --bitrate hi --viz 3<br>

---

## $${\color{deepskyblue}\textsf{🚀 What's new in v2.0}}$$

$\color{deepskyblue}{\tiny\blacksquare}$ &nbsp; Optimized load time for png and non-png ShaderToy modes  <br>
$\color{deepskyblue}{\tiny\blacksquare}$ &nbsp; $`\color{lightgray}\textsf{Improved GUI, fixed crappy gfx card and}`$ $`\color{lightgray}\textsf{driver crashes}`$  <br>
$\color{deepskyblue}{\tiny\blacksquare}$ &nbsp; Improved synchronization of visuals to sound  <br>
$\color{deepskyblue}{\tiny\blacksquare}$ &nbsp; $`\color{lightgray}\textsf{Symphonie (SymMOD) with soft-synths and}`$ $`\color{lightgray}\textsf{dsp fully supported}`$  <br>
$\color{deepskyblue}{\tiny\blacksquare}$ &nbsp; Impulse Tracker (IT) w/ NNA support  <br>
$\color{deepskyblue}{\tiny\blacksquare}$ &nbsp; $`\color{lightgray}\textsf{Fast Tracker II (XM) support is working}`$ $`\color{lightgray}\textsf{solid!}`$  <br>
$\color{deepskyblue}{\tiny\blacksquare}$ &nbsp; Scream Tracker 3.xx (S3M and STM) support<br>
$\color{deepskyblue}{\tiny\blacksquare}$ &nbsp; $`\color{lightgray}\textsf{OctaMED (MED) support}`$<br>
$\color{deepskyblue}{\tiny\blacksquare}$ &nbsp; MultiTracker (MTM) support<br>
$\color{deepskyblue}{\tiny\blacksquare}$ &nbsp; $`\color{lightgray}\textsf{ProTracker (MOD and M15) support}`$<br>
$\color{deepskyblue}{\tiny\blacksquare}$ &nbsp; Rewritten from scratch with individual format loaders to avoid a big mess<br>
$\color{deepskyblue}{\tiny\blacksquare}$ &nbsp; $`\color{lightgray}\textsf{Advanced micro-click removal}`$  <br>
$\color{deepskyblue}{\tiny\blacksquare}$ &nbsp; 3D Surround, Velvet Reverb, Phat Bass, Soft Limiter, FAT4X<br>
$\color{deepskyblue}{\tiny\blacksquare}$ &nbsp; $`\color{lightgray}\textsf{PNG loader is working, and tested!}`$ `--png` $`\color{lightgray}\textsf{loads from JSON too!}`$<br>
$\color{deepskyblue}{\tiny\blacksquare}$ &nbsp; RVQ sample compression — 27.7 dB<br>
$\color{deepskyblue}{\tiny\blacksquare}$ &nbsp; $`\color{lightgray}\textsf{Mouse control to horizontal scroll}`$ $`\color{lightgray}\textsf{tracks with rubber banding}`$  <br>
$\color{deepskyblue}{\tiny\blacksquare}$ &nbsp; Downsampling integrated with RVQ (`--downsample 1`, `2` or `4`)<br>
$\color{deepskyblue}{\tiny\blacksquare}$ &nbsp; $`\color{lightgray}\textsf{Firefox ShaderToy Unofficial plugin now}`$ $`\color{lightgray}\textsf{imports .json tab structure}`$  <br>
$\color{deepskyblue}{\tiny\blacksquare}$ &nbsp; Linear, B-Spline, and Lanczos3 resamplers<br>
$\color{deepskyblue}{\tiny\blacksquare}$ &nbsp; $`\color{lightgray}\textsf{Up to 32 tracks supported}`$  <br>
$\color{deepskyblue}{\tiny\blacksquare}$ &nbsp; Data packing optimizations  <br>
$\color{deepskyblue}{\tiny\blacksquare}$ &nbsp; $`\color{lightgray}\textsf{Loader optimizations}`$  <br>
$\color{deepskyblue}{\tiny\blacksquare}$ &nbsp; 8 Visualizers backdrop for ShaderToy builds <br>
$\color{deepskyblue}{\tiny\blacksquare}$ &nbsp; `--shadertoy` $`\color{lightgray}\textsf{mode: no PNG, the whole song plays;}`$ `--ivec4-tables` $`\color{lightgray}\textsf{puts the tables in data tabs (Buffers}`$ $`\color{lightgray}\textsf{A/B/C)}`$  <br>
$\color{deepskyblue}{\tiny\blacksquare}$ &nbsp; Compact `_small.json` from every `--shadertoy` build  <br>
$\color{deepskyblue}{\tiny\blacksquare}$ &nbsp; $`\color{lightgray}\textsf{Adaptive RVQ bitrate by HF content:}`$ $`\color{lightgray}\textsf{cymbals and hi-hats stay crisp}`$  <br>
$\color{deepskyblue}{\tiny\blacksquare}$ &nbsp; Voice codec for long vocal samples  <br>
$\color{deepskyblue}{\tiny\blacksquare}$ &nbsp; $`\color{lightgray}\textsf{SYNTHGRI-LA v2.0 sample modelling:}`$ $`\color{lightgray}\textsf{partials, source-filter and FM patches}`$  <br>
$\color{deepskyblue}{\tiny\blacksquare}$ &nbsp; Per-channel gain baked from each channel's loudest note  <br>
$\color{deepskyblue}{\tiny\blacksquare}$ &nbsp; $`\color{lightgray}\textsf{Louder ShaderToy Sound: FAT knee at 0.90}`$ $`\color{lightgray}\textsf{+ fixed make-up gain}`$  <br>
$\color{deepskyblue}{\tiny\blacksquare}$ &nbsp; One data PNG per `--png` json: much smaller files  <br>
$\color{deepskyblue}{\tiny\blacksquare}$ &nbsp; $`\color{lightgray}\textsf{Click the bottom area to hide the scope,}`$ $`\color{lightgray}\textsf{the tracker or the whole GUI;}`$ `START_VIEW` $`\color{lightgray}\textsf{in Common}`$  <br>
$\color{deepskyblue}{\tiny\blacksquare}$ &nbsp; REC to MP4 with stereo, 7.1, 5.1 or binaural audio  <br>
$\color{deepskyblue}{\tiny\blacksquare}$ &nbsp; $`\color{lightgray}\textsf{Binaural headphone mode (SADIE KU100,}`$ $`\color{lightgray}\textsf{3rd-order ambisonics)}`$  <br>
$\color{deepskyblue}{\tiny\blacksquare}$ &nbsp; FSR 1.0 upscaling and adaptive render scale in the HTML player  <br>
$\color{deepskyblue}{\tiny\blacksquare}$ &nbsp; $`\color{lightgray}\textsf{New visualizers: Twister, Nullpunkt,}`$ $`\color{lightgray}\textsf{Melee Island, Crystal}`$  <br>
$\color{deepskyblue}{\tiny\blacksquare}$ &nbsp; Added `--help`   <br>
$\color{deepskyblue}{\tiny\blacksquare}$ &nbsp; $`\color{lightgray}\textsf{Added}`$ `--png` $`\color{lightgray}\textsf{roll MOD into a PNG for a much faster}`$ $`\color{lightgray}\textsf{load (not supported by ShaderToy yet)}`$<br>
$\color{deepskyblue}{\tiny\blacksquare}$ &nbsp; Added `--viz 0` (low cost backdrop) plus visualizers `1`–`40`  <br>
$\color{deepskyblue}{\tiny\blacksquare}$ &nbsp; $`\color{lightgray}\textsf{Added}`$ `--vec-dim 8` $`\color{lightgray}\textsf{better results than}`$ `--downsample 2`  <br>
$\color{deepskyblue}{\tiny\blacksquare}$ &nbsp; Added `--no-rvq2` faster compile, ~4 dB SNR cost<br>
$\color{deepskyblue}{\tiny\blacksquare}$ &nbsp; $`\color{lightgray}\textsf{Added}`$ `--shadertoy` $`\color{lightgray}\textsf{a shadertoy.com build with no PNG}`$ $`\color{lightgray}\textsf{anywhere}`$<br>
$\color{deepskyblue}{\tiny\blacksquare}$ &nbsp; Added `--ivec4-tables` every data table a plain `const ivec4` array (with `--shadertoy`: in data tabs)<br>
$\color{deepskyblue}{\tiny\blacksquare}$ &nbsp; $`\color{lightgray}\textsf{Added}`$ `--bitrate-adaptive FLOOR` $`\color{lightgray}\textsf{per-sample bitrate from FLOOR up to}`$ $`\color{lightgray}\textsf{ultra; default ultra, hi with}`$ `--shadertoy`<br>
$\color{deepskyblue}{\tiny\blacksquare}$ &nbsp; Added `--vc` and `--vc-nmr` the voice codec and its quality target<br>
$\color{deepskyblue}{\tiny\blacksquare}$ &nbsp; $`\color{lightgray}\textsf{Added}`$ `--modal` $`\color{lightgray}\textsf{SYNTHGRI-LA synth models,}`$ `--only-model` $`\color{lightgray}\textsf{models all it can}`$<br>
$\color{deepskyblue}{\tiny\blacksquare}$ &nbsp; Added `--no-ch-gain` per-channel gain off<br>
$\color{deepskyblue}{\tiny\blacksquare}$ &nbsp; $`\color{lightgray}\textsf{Added}`$ `--cut SEC` $`\color{lightgray}\textsf{end the song at the last pattern}`$ $`\color{lightgray}\textsf{boundary by SEC;}`$ `--cap-180` $`\color{lightgray}\textsf{keeps the old 180 s cap}`$<br>
$\color{deepskyblue}{\tiny\blacksquare}$ &nbsp; Added `--wav` render the Sound shader straight to a WAV<br>
$\color{deepskyblue}{\tiny\blacksquare}$ &nbsp; $`\color{lightgray}\textsf{Added}`$ `--mp3s51` $`\color{lightgray}\textsf{7.1 / 5.1 WAVs and MP3 Surround}`$<br>
$\color{deepskyblue}{\tiny\blacksquare}$ &nbsp; Added `--export-midi` the notes as a MIDI file<br>
$\color{deepskyblue}{\tiny\blacksquare}$ &nbsp; $`\color{lightgray}\textsf{Added}`$ `--verysimplegui` $`\color{lightgray}\textsf{and}`$ `--no-scope` $`\color{lightgray}\textsf{lighter GUIs}`$<br>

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
\color[RGB]{184,170,156}\small
\begin{array}{l}
\strut\verb!mod2glsl_package % ./mod_player.sh --help!\\
\strut\verb!⚙️  defaults: --view 0 --upsample 2 --declip-ai --wide --dealias --beats --vlc-mix --bwe!\\
\strut\verb!              --mids 0.8 --auto-center --fx binaural --binaural!\\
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
\strut\verb!SYMMOD/IT/XM/S3M/MED/STM/MTM/MOD → HTML player + ShaderToy GLSL (+ optional PNG samples).!\\
\strut\verb!!\\
\strut\verb!positional arguments:!\\
\strut\verb!  modfile               .symmod / .med / .stm / .mtm / .it / .xm / .s3m / .mod file to play!
\end{array}
```

---

## $${\color{plum}\textsf{👋 About the author}}$$

> [!TIP]
> ☕ Like the project? **Donate via PayPal** to <subband@protonmail.com>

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

Built on macOS (Apple silicon).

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
% ./mod_player.sh --shadertoy skyscraper.s3m
```

No PNG at all: every table is in the shader (44.1 kHz, ShaderToy's Sound rate). Import
`output/skyscraper/skyscraper-glsl_shadertoy_small.json` with the plug-in. The site plays the whole song and the
GUI stops on its last row (`--cap-180` keeps the old 180 s). Add `--ivec4-tables` to keep every table a plain
`ivec4` array in data tabs (Buffers A/B/C). The demo songs are in `mods/` (`skyscraper.s3m`, `intro6.s3m`,
`11thhour.med`).

> [!NOTE]
> Smaller mods load faster: shadertoy.com compiles the whole shader when it loads the JSON (SKYSCRAPER.S3M with
> `--modal --vc`: about 6.5 s in Firefox). For a big song, `--modal`, `--vc`, `--cut` or a lower
> `--bitrate-adaptive` floor make it smaller and faster to load (below).

### Other formats

```bash
% ./mod_player.sh mods/11thhour.med        # also .stm and .mtm
```

MED / OctaMED, STM and MTM songs are first converted to an `.it` next to the song (here `mods/11thhour.it`;
`mod2glsl/fmt2it.py`, a port of the Surrealizer app's loaders); the build then plays that.

### Smaller and faster

```bash
% ./mod_player.sh --shadertoy song.xm --modal      # SYNTHGRI-LA: harmonic samples as synth models
% ./mod_player.sh --shadertoy song.xm --vc         # voice codec for long vocal samples
% ./mod_player.sh --shadertoy song.xm --cut 3:00   # end at the last pattern boundary by 3:00
% ./mod_player.sh song.xm --no-rec-surround        # skip the REC 7.1 / 5.1 render (faster build)
```

### Generated files

For `skyscraper.s3m`, the ShaderToy build above writes to `output/skyscraper/`:

| File | Purpose |
|---|---|
| 🌐 `skyscraper-glsl_player.html` | The player page: self-contained, plays anywhere |
| 📦 `skyscraper-glsl_shadertoy_small.json` | ShaderToy import: the one to load with the plug-in |
| 📦 `skyscraper-glsl_shadertoy.json` | The same, with comments and indentation |
| 🟦 `skyscraper-glsl_shadertoy_common.glsl` | Common tab |
| 🟨 `skyscraper-glsl_shadertoy_bufferA.glsl` | Buffer A tab |
| 🟧 `skyscraper-glsl_shadertoy_image.glsl` | Image tab |
| 🟩 `skyscraper-glsl_shadertoy_sound.glsl` | Sound tab |
| 🎞️ `skyscraper-glsl_player_rec71.js`, `_rec51.js`, `_recbin.js` | REC's 7.1 / 5.1 / binaural tracks: keep them beside the `.html` |

The default build (`./mod_player.sh skyscraper.s3m`) names its files `skyscraper-png_…` and adds the data PNG
(`skyscraper-png_player_data.png`, also inside the `.html`); it writes the JSON and the tabs only with `--glsl`.

### Setup on shadertoy.com

1. Install the ShaderToy plug-in in Firefox: https://github.com/mewza/shadertoy_plugin
2. Import `skyscraper-glsl_shadertoy_small.json` with the plug-in: it sets up every tab and its channels.
3. The `.glsl` files are the same tabs, for reading or diffing.

### In the player

- Click the bottom area of the picture to cycle the views: oscilloscope → spectrum → collapsed scope → no tracker
  grid → visualizer only. `#define START_VIEW` at the top of the Common tab picks the opening view (0–4).
- Drag the tracker sideways to scroll the tracks, with rubber banding.
- 🎧 menu (bottom right): off / maxi / soundfield / binaural; the **A** key cycles them.
- **REC** records an MP4 of the page; the codec button beside it picks AAC 320 / ALAC stereo, AAC 7.1, AAC 5.1 or
  AAC binaural.
- Hold **SHIFT** and move the mouse up / down over the picture to zoom; double-click resets.
- Page options: `PAGE.html?bin=0` starts on soundfield, `?bindb=-5` plays binaural 5 dB quieter, `?fsr=0` turns
  FSR off.

---

## $${\color{mediumseagreen}\textsf{⚙️ How it works}}$$

### 1. Loading

Each format has its own loader. MOD, S3M, XM and IT are read directly; SymMOD goes through `symmod2it.py` and
MED / STM / MTM through `fmt2it.py`, both into IT.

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
- The Image tab draws the tracker grid, the oscilloscope / spectrum and the visualizer behind them.
- The HTML player runs the same shaders in WebGL and adds the headphone FX, REC and FSR upscaling.

---

## $${\color{tomato}\textsf{🔬 Technical details}}$$

### MOD format

ProTracker MOD files contain:

- 31 sample slots (8-bit signed PCM)
- 4-channel pattern data
- Up to 128 pattern positions
- 64 rows per pattern
- Effects: arpeggio, portamento, vibrato, etc.

### Sample-rate conversion

Amiga uses period-based timing:

$$\text{Playback Rate} = \frac{7\,093\,789.2}{\text{period} \times 2}$$

Middle C (period 428) ≈ **8287 Hz**.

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
> - No support for extended MOD formats (8-channel, etc.)
> - MED: synth / hybrid instruments play without their synth sequences; MTM: MultiTracker's speed/tempo reset rule is not carried
> - `--modal-it` (SYNTHGRI-LA on IT and SymMOD) is experimental

---

## $${\color{orchid}\textsf{💻 Example: playing your MOD}}$$

The Sound tab of an IT song in a `--png` build (the NNA engine), shortened: the fade-in ramp and the filter fields
are left out.

```glsl
vec2 mainSound(int samp, float time){
    if (samp < 0) return vec2(0.0);
    if (getU32(0) != NNA_MAGIC) return vec2(0.0);          // PNG not ready / bad blob
    int T = samp / NNA_TICK_SAMP;                           // the tick this sample is in
    if (T >= NNA_N_TICKS) return vec2(0.0);                 // the song is over
    int rel = samp - T * NNA_TICK_SAMP;                     // offset inside the tick
    int r0 = getU32(NNA_IDX + T*4);                         // this tick's voices: records r0 .. r1-1
    int r1 = getU32(NNA_IDX + (T+1)*4);
    float L = 0.0, R = 0.0;
    for (int r = r0; r < r1; r++){
        int rb  = NNA_REC + r*12;                           // 12 bytes per voice record
        int cur = getU32(rb);                               // sample position at the tick start
        int hf  = getU32(rb+4);                             // sample handle | frequency
        int vp  = getU32(rb+8);                             // volume | pan | flags
        int handle = (hf >> 24) & 0xFF;
        int freq   = hf & 0xFFFFFF;
        int vol    = (vp >> 8) & 0xFF;
        int pan    = vp & 0xFF;
        int sb      = NNA_SMPTAB + handle*16;               // the sample's table entry
        int po      = getU32(sb);
        int length  = getU32(sb+4);
        int rep_pt  = getU32(sb+8);
        int rlf     = getU32(sb+12);
        int rep_len = rlf & 0xFFFFFF;
        bool bidi   = (rlf & 0x1000000) != 0;
        if (length <= 0) continue;
        int step  = (freq * 4096) / NNA_SR + ((vp >> 31) & 1);
        float s  = nnaFetch(po, length, rep_pt, rep_len, bidi, cur + rel * step);
        float g  = float(vol) * (1.0/4096.0);
        float pr = float(pan) * (1.0/256.0);
        L += s * g * (1.0 - pr);
        R += s * g * pr;
    }
    return vec2(L, R) * 8.0;
}
```

---

## $${\color{coral}\textsf{🎛️ MOD effects reference}}$$

| Code  | Effect |
|-------|---|
| `0xy` | Arpeggio |
| `1xx` | Portamento up |
| `2xx` | Portamento down |
| `3xx` | Tone portamento |
| `4xy` | Vibrato |
| `5xy` | Tone portamento + volume slide |
| `6xy` | Vibrato + volume slide |
| `7xy` | Tremolo |
| `8xx` | Set panning |
| `9xx` | Set sample offset |
| `Axy` | Volume slide |
| `Bxx` | Position jump |
| `Cxx` | Set volume |
| `Dxx` | Pattern break |
| `E1x` / `E2x` | Fine portamento up / down |
| `E3x` / `E4x` / `E7x` | Glissando / vibrato waveform / tremolo waveform |
| `E5x` | Set finetune |
| `E6x` | Pattern loop |
| `E9x` | Retrigger |
| `EAx` / `EBx` | Fine volume slide up / down |
| `ECx` / `EDx` | Note cut / note delay |
| `EEx` | Pattern delay |
| `Fxx` | Set speed/tempo |

---

## $${\color{dodgerblue}\textsf{🛠️ Advanced usage}}$$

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
% ./mod_player.sh song.mod --fx soundfield   # the page starts on soundfield
```

### Testing

Try the demo songs in `mods/`:

```bash
% ./mod_player.sh mods/intro6.s3m
% ./mod_player.sh --shadertoy mods/skyscraper.s3m
% ./mod_player.sh mods/11thhour.med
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

Created for converting tracker modules (MOD, S3M, XM, IT, SymMOD, MED, STM, MTM) to ShaderToy and standalone HTML.
Based on the ProTracker specification and the ShaderToy audio API. The bundled third-party parts and their licenses
are in the package's `LICENSES/` folder.

**License:** Free for non-commercial use. Contact the author for any other use.

### Contact

👤 **Orblivius** &nbsp;&nbsp; <subband@gmail.com><br>
💸 **Donate (PayPal)** &nbsp;&nbsp; <subband@protonmail.com>

### Links

- 🎨 [ShaderToy](https://www.shadertoy.com/)
- 🧩 [ShaderToy plug-in for Firefox](https://github.com/mewza/shadertoy_plugin)
- 📦 [The Mod Archive](https://modarchive.org/)
- 📘 [ProTracker Spec](http://16-bits.org/mod/)

<div align="center">

---

$${\small\color{gray}\textsf{Made with ♥ and questionable amounts of caffeine}}$$

</div>
