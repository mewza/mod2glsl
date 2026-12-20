# Third-party parts in this package

| Part | Where | License |
|---|---|---|
| glslangValidator (Khronos glslang), arm64 build | `mod2glsl/glslang/src/StandAlone/` | `LICENSES/glslang-LICENSE.txt` |
| spirv-cross (Khronos SPIRV-Cross), arm64 build, and its interface headers | `mod2glsl/spirv-cross/src/` | `LICENSES/SPIRV-Cross-LICENSE` (Apache 2.0) |
| GLM (OpenGL Mathematics) headers | `mod2glsl/glm_lib/glm/` | `LICENSES/GLM-copying.txt` |
| mp4-muxer 5.2.2 (jsDelivr bundle) | `mod2glsl/mp4muxer_5.2.2.mjs` | MIT, https://github.com/Vanilagy/mp4-muxer |
| AMD FidelityFX Super Resolution 1.0 (EASU + RCAS), as Surrealizer's web player ports it to GLSL ES 3.00: the player pages' FSR upscaling (every player page carries it) | `mod2glsl/mod_player.py` (the player page template) | MIT, `LICENSES/AMD-FidelityFX-FSR1-LICENSE.txt`, https://github.com/GPUOpen-Effects/FidelityFX-FSR |
| Fraunhofer FDK AAC encoder (unmodified fdk-aac 2.0.3, compiled to WebAssembly), used by the player pages' AAC recording; every player page carries it | `mod2glsl/fdkaacenc.wasm`, `mod2glsl/fdkaac_enc.js` | `LICENSES/FDK-AAC-NOTICE.txt` (Software License for The Fraunhofer FDK AAC Codec Library for Android; grants no patent licence), source https://github.com/mstorsjo/fdk-aac (v2.0.3) |
| SADIE binaural filters (KU100 dummy head, SADIE project, University of York) in the order-3 spherical-harmonic domain, as embedded in Google Omnitone 2.0.0 (samples unchanged); `--binaural` | `mod2glsl/sadie_toa_hrir.npz` | `LICENSES/SADIE-Omnitone-LICENSE.txt` (Apache 2.0) |
| webaudio-tinysynth GM timbres (g200kg), as SYNTHGRI-LA's FM-tier table | `mod2glsl/tools/synthgrila/tinysynth_gm.json` | Apache-2.0, https://github.com/g200kg/webaudio-tinysynth |
| ShaderToy's stock channel textures, which the players inline so exported shaders look the same offline | `mod2glsl/textures/` (`README.txt` there maps each file to its shadertoy.com/media path) | ShaderToy's terms |
| "Nullpunkt" by PCrush, with Dathor and Gargamel (shadertoy.com/view/7fjcWc), as the Surrealizer SDK carries it (scene SDF optimized); `--nullpunkt` | `mod2glsl/visualizers/nullpunkt.json` | ShaderToy's default, CC BY-NC-SA 3.0, unless its authors say otherwise |
| Small routines inside the Twister visualizer (`--twister`): Hash without Sine (Dave Hoskins), the ACES filmic fit (Krzysztof Narkowicz, 2016), lowbias32 (Chris Wellons), Oklab (Björn Ottosson) | `mod2glsl/visualizers/twister.json` | MIT; public domain; public domain; public domain / MIT |

The demo songs in `mods/` belong to their composers (each file names its title and author inside): `intro6.s3m`
("Introspection", Necros) and `skyscraper.s3m` ("skyscraper (remix)").

Twister and Melee Island Tours (`--melee`, with its splat texture `textures/monkey_gs.png`) are Surrealizer's own visualizers.

Python packages (numpy, scipy, Pillow, scikit-learn, optional torch) are installed from PyPI by `install.sh` and are
not bundled.
