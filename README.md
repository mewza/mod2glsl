<div align="center">

# $${\Huge\color{cyan}\textsf{🎵 MOD2GLSL v2.0 🎵}}$$
![Version](https://img.shields.io/badge/version-1.75-orange?style=flat-square)
![Python](https://img.shields.io/badge/python-3.x-blue?style=flat-square&logo=python&logoColor=white)
![Platform](https://img.shields.io/badge/platform-ShaderToy-7e57c2?style=flat-square)
![License](https://img.shields.io/badge/license-non--commercial-green?style=flat-square)
![MOD](https://img.shields.io/badge/MOD-ProTracker-ff69b4?style=flat-square)
![IT](https://img.shields.io/badge/IT-ImpulseTracker-blueviolet?style=flat-square)
![XM](https://img.shields.io/badge/XM-FastTracker2-orange?style=flat-square)
![S3M](https://img.shields.io/badge/S3M-ScreamTracker3-1ca7c0?style=flat-square)

$${\Large\color{orange}\textsf{SymMOD, IT, XM, S3M, MTM, MED, and MOD player engine - now with Synthgri-la AI that replaces samples with soft-synth models that mimic samples in the mod and renders into standalone HTML page and ShaderToy shader}}$$
$${\Large\color{lightgray}\textsf{© 2026 Orblivius — All rights reserved}}$$

## $${\color{deepskyblue}\textsf{🎬 Live demo}}$$
<p align="center">
<img width="60%" alt="image" src="https://github.com/user-attachments/assets/bc2a0055-61f6-4b4a-8a01-4ef181a91fe1" />
</p>
<p align="center">
<samp>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;<b>SKYSCRAPER.S3M</b> • <a href="https://www.shadertoy.com/view/NfXfRS">shadertoy.com/view/NfXfRS</a></samp><br>
</p>
</div>

## $${\color{cyan}\textsf{📖 Overview}}$$

`mod_player.sh` converts mod files into standalone self-containing HTML page and ShaderToy JSON exported presentations that you can load with ShaderToy plug-in. It supports two modes --png embedding a mod into PNG encapsulation or embedding into the code for shadertoy.com builds use --shadertoy CLI parameter to build most efficient builds which will produce json files that you can import with ShaderToy plug-in, I made a compatible build for current shadertoy website which works today but it may stop working if they change website, here's FireFox build for you which works as fo today Dec 19, 2026 https://github.com/mewza/shadertoy_plugin

## $${\color{yellow}\textsf{✨ Features}}$$

$\color{orange}\blacklozenge$ &nbsp; **2-stage Residual VQ** — K-means sample compression, ~14.7 dB SNR at ~2.1 bits/sample<br>
$\color{orange}\blacklozenge$ &nbsp; **Per-sample FFT bandwidth analysis** — auto-decimates low-bandwidth samples, preserves HF shimmer<br>
$\color{orange}\blacklozenge$ &nbsp; **Loop-seam smoothing** — patches post-loop guard so VQ doesn't break loop boundaries<br>
$\color{orange}\blacklozenge$ &nbsp; **Configurable resampler** — linear, B-spline, or Lanczos-3<br>
$\color{orange}\blacklozenge$ &nbsp; **3D Surround, PhatBass, Comb Reverb, FAT** — Hilbert bass enhance + channel-pair widening<br>
$\color{orange}\blacklozenge$ &nbsp; **RLE pattern compression** — bitmap + dictionary + O(1) row seek<br>
$\color{orange}\blacklozenge$ &nbsp; **`ivec4` chunked data loader** — 4 bytes per int32, beats GLSL array limits<br>
$\color{orange}\blacklozenge$ &nbsp; **21 built-in visualizers** — `--viz 0..5`<br>
$\color{orange}\blacklozenge$ &nbsp; **Tracker style UI** — pattern grid, oscilloscope/FFT toggle, BPM/Speed/Position<br>
$\color{orange}\blacklozenge$ &nbsp; **Full output bundle** — HTML player + JSON import w/ ShaderToy plugin or 4 ShaderToy tabs + PNG + paste instructions<br>
$\color{orange}\blacklozenge$ &nbsp; **`--use-png`** — fast-compile alternative, raw 8-bit samples via texelFetch<br>
$\color{orange}\blacklozenge$ &nbsp; **`--no-rvq2`** — single-stage RVQ, ~33% smaller Sound, ~4 dB SNR cost<br>

Convert any MOD, S3M, XM, or IT into a ShaderToy shader, complete with visualization and a note/effect overlay view,
together with oscilloscope and spectrum rendering, fully customizable however you like!

Examples: <br>
&nbsp; % python3 mod_player.py beyond.mod --png --viz 6<br>
&nbsp; % python3 mod_player.py Firestorm.it --no-rvq2 --bitrate hi --viz 3<br>
    
---

## $${\color{limegreen}\textsf{✨ What's new in v2.0}}$$

$\color{limegreen}\textsf{+}$ &nbsp; **Optimized load time for png and non-png ShaderToy modes**  <br>
$\color{limegreen}\textsf{+}$ &nbsp; **Improved GUI, fixed crappy gfx card and driver crashes**  <br>
$\color{limegreen}\textsf{+}$ &nbsp; **Improved synchronization of visuals to sound**  <br>
$\color{limegreen}\textsf{+}$ &nbsp; **Symphonie (SymMOD) with soft-synths and dsp fully supported**  <br>
$\color{limegreen}\textsf{+}$ &nbsp; **Impulse Tracker (IT) w/ NNA support**  <br>
$\color{limegreen}\textsf{+}$ &nbsp; **Fast Tracker II (XM) support is working solid!**  <br>
$\color{limegreen}\textsf{+}$ &nbsp; **Scream Tracker 3.xx (S3M and STM) support**<br>
$\color{limegreen}\textsf{+}$ &nbsp; **OktaMED (MED) support**<br>
$\color{limegreen}\textsf{+}$ &nbsp; **MultiTracker (MTM) support**<br>
$\color{limegreen}\textsf{+}$ &nbsp; **ProTracker (MOD and M15) support**<br>
$\color{limegreen}\textsf{+}$ &nbsp; **Rewritten from scratch with individual format loaders to avoid a big mess**<br>
$\color{limegreen}\textsf{+}$ &nbsp; **Avanced micro-click removal**  <br>
$\color{limegreen}\textsf{+}$ &nbsp; **3D Surround, Velvet Reverb, Phat Bass, Soft Limiter, FAT4X**<br>
$\color{limegreen}\textsf{+}$ &nbsp; **PNG loader is wokring, and tested! (--png) loads from JSON too!**<br>
$\color{limegreen}\textsf{+}$ &nbsp; **RVQ sample compression** — 27.7 dB<br>
$\color{limegreen}\textsf{+}$ &nbsp; **Mouse control to horizontal scroll tracks with rubber banding**  <br>
$\color{limegreen}\textsf{+}$ &nbsp; **Downsampling integrated with RVQ (--downsample 1, 2 or 4)**<br>
$\color{limegreen}\textsf{+}$ &nbsp; **Firefox ShaderToy Unofficial plugin now imports .json tab structure**  <br>
$\color{limegreen}\textsf{+}$ &nbsp; **Linear, B-Spline, and Lanczos3 resamplers**<br>
$\color{limegreen}\textsf{+}$ &nbsp; **Up to 32 tracks supported**  <br>
$\color{limegreen}\textsf{+}$ &nbsp; **Data packing optimizations**  <br>
$\color{limegreen}\textsf{+}$ &nbsp; **Loader optimizations**  <br>
$\color{limegreen}\textsf{+}$ &nbsp; **8 Visualizers backdrop for ShaderToy builds** <br>
$\color{limegreen}\textsf{+}$ &nbsp; Added `--help`   <br>
$\color{limegreen}\textsf{+}$ &nbsp; Added `--png` — roll MOD into a PNG for a much faster load (not supported by ShaderToy yet)<br>
$\color{limegreen}\textsf{+}$ &nbsp; Added `--viz 0` (low cost backdrop) plus visualizers `1`–`20`  <br>
$\color{limegreen}\textsf{+}$ &nbsp; Added `--vec-dim 8` — better results than `--downsample 2`  <br>
$\color{limegreen}\textsf{+}$ &nbsp; Added `--no-rvq2` — faster compile, ~4 dB SNR cost<br>
---
<div align="center">

### 🎬 Video capture of resulted shader

https://github.com/user-attachments/assets/14213d1d-1a07-40e6-b30e-4db7a50b8cd8

*SKYSCRAPER.S3M rendered through MOD2GLSL v2.0*

</div>
---

> [!WARNING]
> **Don't release large MOD shaders publicly on ShaderToy.com.**
> I recently got banned for posting all my fancy MODs — proud that I'd squeezed them into the 64K stack — but the admin didn't take it lightly. If you want to use this:
> - Clone your shader as **Private** or **Unlisted**, **or**
> - Build your own with small MOD files.
>
> Large MODs take forever to load in embedded mode and crash Linux 3D graphics drivers. Users complain → you get banned. You've been warned.

> [!IMPORTANT]
> **Help us get custom textures on ShaderToy** 🙏
>
> There *is* a way to embed a MOD into a PNG and load it instantly — but ShaderToy.com doesn't allow custom-texture uploads. I've proposed a simple fix: let established contributors upload textures behind an automated content check.
>
> If you'd like to support the proposal, please [📧 email the ShaderToy admin](mailto:info@shadertoy.com?subject=PNG%20texture%20upload%20feature%20request&body=Hi%2C%0A%0AI%27d%20like%20to%20support%20the%20proposal%20to%20allow%20custom%20texture%20uploads.) and copy-paste the paragraph above. The more voices, the better.

<details>
<summary>🔧 <b>Why does it crash, technically?</b></summary>

The 64K stack-space limit. As shader local-variable usage approaches that ceiling, some Linux 3D drivers spill internal variables into that space when they shouldn't, and the driver crashes. The WebGL/ANGLE standard requires the 64K local-variable stack to be respected — apparently Linux 3D driver developers don't know this, or ignore it.

</details>
---
### Command-line reference

```text
mod2glsl_package % ./mod_player.sh --help
⚙️  defaults: --view 0 --upsample 2 --declip-ai --wide --dealias --beats --vlc-mix --bwe --mids 0.8 --auto-center --fx binaural --binaural
usage: mod_player.py [-h] [--bamboo-verb] [--aura] [--wide] [--declip] [--declip-ai] [--no-declip] [--bwe [AMT]]
                     [--upsample N] [--16bit] [--inst-pan INST:PAN[,INST:PAN...]] [--pan CH PAN] [--sep [AMT]]
                     [--xbass [AMT]] [--xbass-post] [--glsl] [--mixrate {44,48}] [--shadertoy] [--auto-center]
                     [--lpf] [--dealias] [--modal-it] [--ivec4-tables] [--gain DB] [--no-modal-pseudo]
                     [--no-dc-remove] [--auto-decimate] [--decimate-max-trig N] [--decimate IDX:F,...]
                     [--drop-unused] [--modal-legato] [--only-model] [--sf-snr DB] [--no-synth] [--no-fm]
                     [--fm-snr DB] [--no-ddsp] [--modal-spread W] [--modal-snr DB] [--modal [THRESH]]
                     [--vc [auto|LIST]] [--vc-nmr DB] [--pseudo [N]] [--dolby [WET]] [--quad [WET]]
                     [--dts [WET]] [--razor [WET]] [--beats [WET]] [--no-beats] [--no-wide] [--no-dealias]
                     [--no-vlc-mix] [--no-auto-center] [--no-verysimplegui] [--no-bwe] [--no-mids] [--no-png]
                     [--no-xbass] [--mids [MIDS_DB]] [--fx {off,maxi,soundfield,binaural}] [--seg]
                     [--dolby-verb [WET]] [--helix [WET]] [--helix-cycle QUADS] [--no-reverb] [--no-simplegui]
                     [--downsample DOWNSAMPLE] [--bitrate {lo,med,hi,ultra}] [--bitrate-adaptive FLOOR]
                     [--no-bitrate-adaptive] [--vec-dim {2,4,8}] [--resampler {linear,bspline,lanczos3}] [--aa]
                     [--vlc-mix] [--vlc-nr] [--no-json] [--viz [0..40]] [--simplegui] [--cube-grid]
                     [--verysimplegui] [--no-scope] [--rechunk N] [--no-noskip] [--noskip-div N]
                     [--noskip-bands N] [--noskip-maxw PX] [--render-max-width PX] [--rechunk-html N]
                     [--samples] [--samples-dir SAMPLES_DIR] [--solo CH] [--positions A-B] [--intro-silence SEC]
                     [--mp3] [--mp3-secs SEC] [--xfade SAMPLES] [--start POS] [--compat] [--view N]
                     [--part N[-M]] [--verbose] [--effects] [--wfir-cutoff C] [--suppress LIST] [--wav [FILE]]
                     [--wav-secs S] [--mp3s51] [--s51-mix {lanes,ring}] [--s51-level {stereo,unit}]
                     [--s51-hard {60,90}] [--s51-lfe {off,surrendo}] [--s51-depth {on,off}] [--s51-kit {on,off}]
                     [--s51-lfloor {on,off}] [--s51-kbps KBPS] [--no-rec-surround] [--binaural] [--no-binaural]
                     [--mute-effect LIST] [--cap-180] [--cut SECONDS] [--size-budget-kb KB] [--no-rvq2]
                     [--background] [--sf] [--no-sf] [--preserve PRESERVE] [--raw-perc] [--no-raw-perc]
                     [--raw-perc-budget BYTES] [--png] [--export-midi [OUT.mid]] [--lut]
                     [--reverb-size {full,small}] [--reverb] [--no-reverb-3d] [--surround | --no-surround]
                     [--megabass | --no-megabass] [--xbass-bake | --no-xbass-bake]
                     [--xbass-bake-gain XBASS_BAKE_GAIN] [--ch-gain | --no-ch-gain] [--megabass-inst N,N]
                     [--megabass-depth MEGABASS_DEPTH] [--megabass-cutoff MEGABASS_CUTOFF]
                     [--phatbass | --no-phatbass] [--phatbass-mode {auto,sample,mix}] [--fat4x | --no-fat4x]
                     [--no-filters] [--no-dsp] [--fft-n {64,128,256,512,1024,2048}] [--max-compat]
                     modfile

SYMMOD/IT/XM/S3M/MOD → HTML player + ShaderToy GLSL (+ optional PNG samples).

positional arguments:
  modfile               .symmod / .it / .xm / .s3m / .mod file to play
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
pip install numpy pillow
```

---

## $${\color{gold}\textsf{🚀 Usage}}$$

### Basic conversion

```bash
bash % python3 mod_player.py yourfavorite.mod
```

> [!NOTE]
> Pick MODs under **150 KB** — otherwise you'll need external storage in a PNG. I'll write up an explanation of how to play back any-size MOD inside ShaderToy using a special Firefox plugin I wrote that lets you drop a custom texture and resets the `iTime` clock so the engine picks it up.

### With downsampling

```bash
python mod_player.py yourfavorite.mod --downsample 2
```

> [!NOTE]
> Valid values are `2`, `4`, and `8`. Beyond that, sample degradation is unbearable.

### Generated files

For an input named `ars.mod`, the script generates:

| File | Purpose |
|---|---|
| 🌐 `ars_player.html` | HTML page that loads the GLSL outside of ShaderToy |
| 🖼️ `ars_player_data.png` | Pattern data texture (RGBA) |
| 🟦 `ars_shadertoy_common.glsl` | Common tab |
| 🟧 `ars_shadertoy_image.glsl` | Image tab |
| 🟨 `ars_shadertoy_bufferA.glsl` | Buffer A tab |
| 🟩 `ars_shadertoy_sound.glsl` | Sound tab |
| 📄 `ars_shadertoy_instructions.txt` | Setup instructions |

### Setup checklist

1. Insert an alphabet texture into `iChannel0` on the Image tab.
2. Add Buffer A to `iChannel1` on the Image tab.
3. Feed Buffer A back onto itself by setting `iChannel0` of the Buffer A tab to itself.

---

## $${\color{mediumseagreen}\textsf{⚙️ How it works}}$$

### 1. Sample packing

All samples are converted to floating-point and packed into an RGBA texture:

- Each pixel stores 4 sample values (R, G, B, A)
- 8-bit samples are mapped to `[0, 255]`
- Samples are stored sequentially with an index table

### 2. Sample index table

The GLSL code contains a sample table with **6 values per sample**:

| Field | Description |
|---|---|
| `start` | Start position in texture |
| `length` | Length in samples |
| `loop_start` | Loop start position |
| `loop_length` | Loop length |
| `volume` | Volume (0–64) |
| `finetune` | Finetune value |

### 3. Pattern data

Pattern information is encoded as:

| Bits | Field |
|---|---|
| 5 | Sample number |
| 12 | Period (determines pitch) |
| 4 | Effect type |
| 8 | Effect parameter |

For large MODs, patterns are packed into a second texture.

### 4. GLSL playback

The shader:

- Reads sample data from the texture via UV coordinates
- Handles sample looping
- Converts ProTracker periods to playback rates
- Mixes 4 channels
- Has a framework for processing effects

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

### Texture format

**Sample texture**

- Width: 1024 px (configurable)
- Height: auto-calculated from total samples
- Format: `RGBA8`
- Data: `[-1.0, 1.0]` mapped to `[0, 255]`

**Pattern texture**

- Width: 1024 px
- Format: `RGBA8`
- Each note: 4 bytes — `(sample, period_hi, period_lo|effect, param)`

### Limitations

> [!CAUTION]
> - ShaderToy has a shader size limit, but you gain headroom from RLE pattern compression and `ivec4` packing for **8× byte storage** — effectively ~64 KB × 8 or more
> - Large MODs may need pattern data in a texture rather than inline
> - Effects need manual implementation
> - No support for extended MOD formats (8-channel, etc.)

---

## $${\color{orchid}\textsf{💻 Example: playing your MOD}}$$

```glsl
void mainSound(out vec2 sound, int sampleIndex, float time) {
    // Calculate song position
    float samplesPerRow = SAMPLE_RATE * 2.5 / BPM * SPEED;
    int row = int(float(sampleIndex) / samplesPerRow);

    // Get pattern and row
    int patternIdx = row / 64;
    int patternRow = row % 64;

    // Read notes from pattern data
    // Mix 4 channels
    // Apply effects
    // Output audio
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
| `9xx` | Set sample offset |
| `Axy` | Volume slide |
| `Bxx` | Position jump |
| `Cxx` | Set volume |
| `Dxx` | Pattern break |
| `Fxx` | Set speed/tempo |

---

## $${\color{dodgerblue}\textsf{🛠️ Advanced usage}}$$

### Custom texture size

```python
texture, info, total = pack_samples_to_texture(mod, texture_width=2048)
```

### Sample rate

```python
texture, info, total = pack_samples_to_texture(mod, target_rate=44100)
```

### Testing

Try with the classic *12th Warrior* MOD:

```bash
python mod_to_shadertoy_complete.py 12th_warrior.mod
```

---

## $${\color{salmon}\textsf{🚨 Troubleshooting}}$$

| Problem | Solution |
|---|---|
| 🟥 Texture too large | Increase texture width, or split samples |
| 🟧 Shader won't compile | Pattern data may be too big — use texture encoding |
| 🟨 Audio sounds wrong | Check sample-rate conversion and period calculations |
| 🟦 No sound output | Verify `iChannel0` is set to the sample texture |

---

## $${\color{mediumpurple}\textsf{🗺️ Roadmap}}$$

- [ ] Full effect implementation
- [ ] Multi-pattern texture optimization
- [ ] Support for 8-channel MODs
- [ ] XM/IT format support
- [ ] Real-time pattern editor
- [ ] Visualization support

---

## $${\color{lightgray}\textsf{📜 Credits \\& License}}$$

Created for converting Amiga ProTracker MOD files to ShaderToy format. Based on the ProTracker specification and the ShaderToy audio API.

**License:** Free for non-commercial use. Contact the author for any other use.

### Contact

| | |
|---|---|
| 👤 **Orblivius** | <subband@gmail.com> |
| 💸 **Donate (PayPal)** | <subband@protonmail.com> |

### Links

- 🎨 [ShaderToy](https://www.shadertoy.com/)
- 📦 [The Mod Archive](https://modarchive.org/)
- 📘 [ProTracker Spec](http://16-bits.org/mod/)

<div align="center">

---

$${\small\color{gray}\textsf{Made with ♥ and questionable amounts of caffeine}}$$

</div>
