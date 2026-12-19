# Air Harp 🪕✨

![Python](https://img.shields.io/badge/python-3.10%E2%80%933.12-blue)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10-orange)
![OpenCV](https://img.shields.io/badge/OpenCV-4.10%2B-green)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

Stretch **strings of light** in the air with your fingertips and play them like a harp. Pinch, pull, release: the string stays hanging in front of you. Flick or touch it with your fingertip and it rings. Longer strings play lower notes, like a real string. 13 instruments, 8 scales, drum beats, loop layers and recording **with sound**. Python, MediaPipe and OpenCV, live on a laptop webcam.

<p align="center"><img src="assets/demo.gif" width="480" alt="Pinch both hands, pull a string of light between them and pluck it."></p>

Made for a reel on [@thefatihonkol](https://www.instagram.com/thefatihonkol/). Inspired by [@sonicdeadhorse](https://www.instagram.com/sonicdeadhorse/)'s TouchDesigner air harp and [Hashem Al-Ghaili's Music Maker](https://github.com/Hashem-Al-Ghaili/music-maker); this is my own Python version.

## Quick start

```bash
git clone https://github.com/mehmetfatihonkol/air-harp.git
cd air-harp
pip install -r requirements.txt
python run.py
```

On Windows you can also double-click **`run.bat`**: it creates a virtual environment, installs the packages and starts the app. The first start downloads the MediaPipe hand model (~8 MB) into `models/`. Python 3.10–3.12.

Want a quick try without making strings first? Press **P** for a ready-made harp, then flick your index finger across the strings.

## Gestures

| Gesture | How | Result |
|---|---|---|
| **Two-hand string** | Pinch thumb + index on **both** hands, pull your hands apart, open the pinches | A string between your fingertips. Making it is silent: only touching a string makes sound |
| **One-hand string** | Pinch with one hand, drag, open the pinch | A string along your drag |
| **Pluck** | **Flick** your index fingertip across a string, or quickly touch it anywhere, ends included | It lights up in its note's colour, vibrates and throws sparks. Faster flick = louder. Slow hand moves don't play, so you can reposition freely |
| **Strum** | Flick across several strings in one move | A harp glissando |
| **Resize** | Pinch **on an end point** of a string, hold a moment, then move it (or both ends with both hands) | Longer = lower, shorter = higher; it re-tunes as you go |
| **Move** | Pinch the middle of a string, hold a moment, then move it | Same note, new place |
| **Swing** | Drag a held string fast (or shake it) | It swings and rings its current note. Slow resizing stays silent. `G` turns this off |
| **Delete** | Squash a string very short and let go | It's gone |
| **Instrument wheel** | Hold your index fingertip on the pill at the top (or press `Tab`) | A GTA-style weapon wheel with instrument icons opens and the picture goes dark and blurry. Point at an instrument (or carry the knob onto it with a pinch) and rest there: you hear it, a ring fills up, and after 1 s it's chosen. Passing over slices changes nothing |

**Longer string = lower note.** Halving the length raises the pitch one octave, like a real string; the note snaps to the current scale.

## Instruments, scales, beats

- **Instruments** (`Tab` wheel, keys `1`–`0`): **Air harp** (default), harp, guitar, piano, marimba, kalimba, bell, bağlama (Anatolian long-neck lute), synth lead, pad, bass, 8-bit and flute. Everything is synthesised with numpy (Karplus-Strong plucked strings, additive and filtered-saw synthesis), no sample files. Each string keeps the instrument it was made with, so you can mix them.
- **Air harp** was rebuilt from the audio of the reference reel: a plucked string with an instant attack, plucked about a fifth of the way along (so the 2nd and 3rd harmonics are louder than the 1st), ringing for ~4.7 s, and **one note at a time**: a new note cuts the previous one.
- **Scales** (`S`): **Tizita** (default: C D E♭ G A♭, the Ethiopian tizita minor mode the reference reel plays in), major pentatonic, major, minor, blues, dorian, hijaz and chromatic. `T` moves the key up a semitone.
- **Beats** (`B`): lo-fi → trap → house → Anatolian drum → off.
- **Loop layers** (`L`): press `L`, play, press `L` again. What you played loops underneath you (rounded to whole bars when a beat is on). Up to 6 layers; `X` clears them.
- **Ready-made layouts** (`P`): the reference reel's harp (8 strings in tizita), *Amazing Grace* (6 strings in pentatonic, strings numbered from the bottom: 1 3 5 3 5 4 3 2 1 · 1 3 5 3 5 4 6), and an 8-string harp in your current scale.

## Recording

Press `R` to start and stop. You get `recordings/muzik_<time>.mp4` **with sound** (H.264 + AAC, ready for Instagram) and a separate clean `..._ses.wav`. The sound isn't from a microphone: every note is logged and mixed afterwards, so it's studio-clean and exactly in sync. Press `H` to hide the panel for filming.

## Keys

| Key | Action | Key | Action |
|---|---|---|---|
| `Tab` / `1`–`0` | instrument wheel / pick directly | `Z` / `C` | undo last string / clear all |
| `S` / `T` | next scale / key up | `A` | all strings to the current instrument |
| `B` | beat style | `P` | ready-made layouts |
| `L` / `X` | record a loop layer / clear layers | `N` / `E` | note labels / hand skeleton |
| `R` | record video with sound | `H` | panel: full / instrument pill only (default) / clean |
| `M` | sound on/off | `D` | details (FPS, model time) |
| `G` | ring when a held string is dragged fast (on/off) | `K` | camera driver settings |
| `Q`, `Esc` | quit | | |

**Mouse:** left-drag on empty space = stretch a string, left-drag on a string end = resize it, right-drag = pluck, click the pill = instrument wheel.

The on-screen labels are in Turkish.

## Options

```bash
python run.py --instrument piyano --scale hicaz --root D --labels
```

| Option | Default | What it does |
|---|---|---|
| `--instrument` | `hava` | instrument for new strings: `hava` (air harp), `arp` (harp), `gitar`, `piyano`, `marimba`, `kalimba`, `can` (bell), `baglama`, `synth`, `pad`, `bas` (bass), `8bit`, `flut` (flute) |
| `--scale` | `tizita` | `tizita`, `pentatonik`, `majör`, `minör`, `blues`, `dorian`, `hicaz` (hijaz), `kromatik` (chromatic) |
| `--root` | `C` | key (lowest note), `C` … `B` |
| `--octaves` | 3 | pitch range from the longest to the shortest string |
| `--notes` | `solfej` | note labels as `solfej` (Do Re Mi) or `harf` (C D E) |
| `--pinch` | 0.30 | pinch sensitivity; raise it (e.g. 0.4) if pinches don't register |
| `--pluck-speed` | 0.4 | how fast a flick must be to play (frame widths/s); raise it if strings play by accident, lower it if they don't play |
| `--no-drag-sound` | | dragging a held string fast doesn't make it ring |
| `--debug-plucks` | | prints in the terminal why a string you touched didn't play |
| `--hud` | `sade` | `tam` (full panel), `sade` (instrument pill only), `temiz` (nothing) |
| `--labels` | | show note names on the strings (`N` toggles) |
| `--dim` | 0.85 | darken the camera picture a little so the light pops (1 = off) |
| `--max-strings` | 18 | the oldest string goes when you make more |
| `--camera`, `--exposure`, `--probe-camera`, `--no-mirror`, `--mute`, `--verbose` | | camera index, manual exposure for dim rooms, re-test camera modes, no mirroring, start muted, library logs |

## How it works

1. **Camera** frames are read on their own thread; the fastest camera mode is tested once and saved to `models/camera.json`.
2. **Hands:** MediaPipe Hand Landmarker (21 points per hand) runs on a second thread. `HandSet` keeps each hand's id between frames and detects pinches with hysteresis (thumb–index gap in palm sizes).
3. **Pinches that mean it:** a pinch only grabs or stretches after it's held for a moment, and a held string is only let go once the pinch stays open, so a thumb brushing the index during a flick, or a tracking flicker, never grabs, drags or drops anything.
4. **Strings** (`strings.py`): a pinch starts a stretch; opening it commits the string. Plucks are found by testing whether a fingertip's move since the last frame **crosses** a string or lands **on** it (ends included), so even fast flicks are caught. Accidental plucks are filtered out: only the index fingertip plays, it has to be a flick (speed threshold), and a hand can't play right after letting go of a pinch or while its thumb is closing in for one.
5. **Sound** (`synth.py`, `audio.py`): notes are synthesised once and cached, played through pygame with low latency and panned by where the string is.
6. **Drawing** (`render.py`), matched frame by frame to the reference reel: thin near-white strings with ruler ticks and end caps, a dotted line between orange pinch rings while stretching, and after a pluck a small physics simulation of the string (1-D wave equation, fixed ends, damping). It bends where your finger hit it, towards where the finger was going, springs back through and rings out, drawn with two fading trails and an electric crackle for the first moment, in the note's colour, with sparks and falling streaks. Glows are drawn on a quarter-size layer, blurred and added.
7. **Instrument wheel** (`wheel.py`, `icons.py`): a ring of slices with line-drawn icons; only the slice under your fingertip counts, and it's chosen after you rest on it.

Run the tests with `pytest`.

## License

MIT
