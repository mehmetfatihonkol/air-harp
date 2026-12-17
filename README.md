# Music Maker With Hand 🪕✨

![Python](https://img.shields.io/badge/python-3.10%E2%80%933.12-blue)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10-orange)
![OpenCV](https://img.shields.io/badge/OpenCV-4.10%2B-green)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

Stretch **strings of light** in the air with your fingertips and play them like a harp. Pinch, pull, release: the string stays hanging in front of you. Sweep a finger across it and it rings. Longer strings play lower notes, like a real string. 12 instruments, 7 scales, drum beats, loop layers and recording **with sound**. Python, MediaPipe and OpenCV, live on a laptop webcam.

Inspired by [@sonicdeadhorse](https://www.instagram.com/sonicdeadhorse/)'s TouchDesigner air harp and [Hashem Al-Ghaili's Music Maker](https://github.com/Hashem-Al-Ghaili/music-maker); this is my own Python version.

> 🇹🇷 Türkçe açıklama aşağıda. Bu repo, [@thefatihonkol](https://www.instagram.com/thefatihonkol/) Instagram videosundaki "havada arp"ın kodu.

## Quick start

```bash
git clone https://github.com/mehmetfatihonkol/music-maker-with-hand.git
cd music-maker-with-hand
pip install -r requirements.txt
python run.py
```

On Windows you can also double-click **`run.bat`**: it creates a virtual environment, installs the packages and starts the app. The first start downloads the MediaPipe hand model (~8 MB) into `models/`.

## Gestures

| Gesture | How | Result |
|---|---|---|
| **Two-hand string** | Pinch thumb + index on **both** hands, pull your hands apart, open the pinches | A string between your fingertips. While you stretch, it shows the note it will play |
| **One-hand string** | Pinch with one hand, drag, open the pinch | A string along your drag |
| **Pluck** | Sweep your index or middle fingertip across a string | The note rings, the string vibrates, sparks fly along it. Faster sweep = louder |
| **Strum** | Sweep across several strings in one move | A harp glissando |
| **Pick an instrument** | Hold a fingertip on a button in the top row for half a second | New strings use that instrument |

**Longer string = lower note.** Halving the length raises the pitch one octave (like a real string); the note snaps to the current scale.

## Instruments, scales, beats

- **Instruments (keys 1–0, Tab):** Arp (harp), Gitar, Piyano, Marimba, Kalimba, Çan (bell), Bağlama, Synth, Pad, Bas, 8-bit, Flüt. All synthesised with numpy (Karplus-Strong plucked strings, additive and filtered-saw synthesis), no sample files. Each string keeps the instrument it was made with, so you can mix them.
- **Scales (S):** Pentatonik, Majör, Minör, Blues, Dorian, Hicaz, Kromatik. **T** moves the key up a semitone.
- **Beat (B):** Lo-fi → Trap → House → Davul → off.
- **Layers (L):** press L, play, press L again. What you played loops underneath you (rounded to whole bars when a beat is on). Up to 6 layers, X clears them.

## Recording

Press **R** to start and stop. You get `recordings/muzik_<time>.mp4` **with sound** (H.264 + AAC, ready for Instagram) and a separate clean `..._ses.wav`. The sound isn't from a microphone: every note is logged and mixed afterwards, so it's studio-clean and exactly in sync. Press **H** to switch the panel to *sade* (instrument row only) or *temiz* (nothing) for filming.

## Keys

| Key | Action | Key | Action |
|---|---|---|---|
| `1`–`0`, `Tab` | instrument | `Z` / `C` | undo last string / clear all |
| `S` / `T` | next scale / key up | `A` | all strings to the current instrument |
| `B` | beat style | `P` | add a ready-made harp |
| `L` / `X` | record a loop layer / clear layers | `N` / `E` | note labels / hand skeleton |
| `R` | record video with sound | `H` | panel: full / instruments only / clean |
| `M` | sound on/off | `D` | details (FPS, model time) |
| `K` | camera driver settings | `Q`, `Esc` | quit |

**Mouse:** left-drag = stretch a string, right-drag = pluck, click a button in the top row = pick an instrument.

## Options

```bash
python run.py --instrument piyano --scale hicaz --root D --hud sade
```

| Option | Default | What it does |
|---|---|---|
| `--instrument` | arp | arp, gitar, piyano, marimba, kalimba, can, baglama, synth, pad, bas, 8bit, flut |
| `--scale` | pentatonik | pentatonik, majör, minör, blues, dorian, hicaz, kromatik |
| `--root` | C | key (lowest note), C … B |
| `--octaves` | 3 | pitch range from the longest to the shortest string |
| `--notes` | solfej | `solfej` (Do Re Mi) or `harf` (C D E) labels |
| `--pinch` | 0.30 | pinch sensitivity; raise it (e.g. 0.4) if pinches don't register |
| `--hud` | tam | tam / sade / temiz |
| `--max-strings` | 18 | the oldest string goes when you make more |
| `--camera`, `--exposure`, `--probe-camera`, `--no-mirror`, `--mute`, `--verbose` | | as in Huss Tracker |

## How it works

1. **Camera** frames are read on their own thread; the fastest camera mode is tested once and saved to `models/camera.json`.
2. **Hands:** MediaPipe Hand Landmarker (21 points per hand) runs on a second thread. `HandSet` keeps each hand's id between frames and detects pinches with hysteresis (thumb–index gap in palm sizes), so a held pinch doesn't flicker.
3. **Strings** (`strings.py`): a pinch starts a stretch; opening it commits the string. Plucks are found by testing whether a fingertip's move since the last frame **crosses** a string segment, so even fast sweeps are caught. A short cooldown stops one sweep from counting twice.
4. **Sound** (`synth.py`, `audio.py`): notes are synthesised once and cached, played through pygame with low latency and panned by where the string is.
5. **Drawing** (`render.py`): glows on a quarter-size layer (blurred and added), sharp anti-aliased cores, a standing-wave vibration after a pluck, sparks.

Run the tests with `pytest`.

---

## 🇹🇷 Türkçe

Parmak uçlarınla havaya **ışıktan teller** ger, arp gibi çal. Baş ve işaret parmağını birleştir (pinch), çek, bırak: tel önünde havada asılı kalır. Parmağını üzerinden geçirince çalar. Gerçek telde olduğu gibi **uzun tel kalın, kısa tel ince ses** verir.

**Çalıştırma:** `run.bat`'a çift tıkla ya da `pip install -r requirements.txt` → `python run.py`.

**Jestler:**
- **İki elle tel:** iki elde de pinch yap, ellerini ayır, parmaklarını aç. Gerdikçe hangi notayı çalacağı yazar.
- **Tek elle tel:** bir elle pinch yap, sürükle, bırak.
- **Çalma:** işaret ya da orta parmağının ucunu telin üzerinden geçir. Ne kadar hızlı, o kadar yüksek ses.
- **Enstrüman seçme:** üstteki butonlardan birinin üzerinde parmağını yarım saniye tut.

**Tuşlar:** `1–0` enstrüman, `S` ölçek, `T` ton, `B` ritim, `L` katman kaydet (tekrar `L` ile döngüye girer), `X` katmanları sil, `Z` son teli sil, `C` hepsini sil, `A` tüm teller bu enstrüman, `P` hazır arp, `R` sesli video kaydı, `H` panel (tam / sade / temiz), `M` ses, `Q` çıkış.

**Kayıt:** `R` ile `recordings/` klasörüne **sesli** `.mp4` (Instagram'a hazır) ve ayrıca temiz `.wav` kaydedilir. Ses mikrofondan değil, çalınan her nota sonradan temiz şekilde miksleniyor; görüntüyle birebir senkron.

## License

MIT
