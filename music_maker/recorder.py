"""Records the window to an .mp4 WITH sound.

Video frames are written at a steady 30 FPS by wall clock (a frame is repeated or skipped when
the app runs faster/slower), so picture and sound stay in sync. The sound is not taken from a
microphone: every note, beat and layer that was played is logged and mixed afterwards into a
clean track (also saved as a separate .wav, handy for editing). ffmpeg (from the imageio-ffmpeg
package) joins them into one H.264/AAC file that Instagram accepts.
"""
from datetime import datetime
import subprocess
import threading
import wave

import cv2
import numpy as np

from .audio import mix_log
from .camera import ROOT
from .synth import SR


def find_ffmpeg():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        import shutil
        return shutil.which("ffmpeg")


def write_wav(path, stereo):
    pcm = (np.clip(stereo, -1, 1) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as out:
        out.setnchannels(2)
        out.setsampwidth(2)
        out.setframerate(SR)
        out.writeframes(pcm.tobytes())


class Recorder:
    def __init__(self, engine, fps=30.0, folder=None):
        self.engine = engine
        self.fps = fps
        self.folder = folder or ROOT / "recordings"
        self.writer = None
        self.t0 = None
        self.frames = 0
        self.base = None
        self._jobs = []

    @property
    def on(self):
        return self.writer is not None

    def start(self, frame, now):
        self.folder.mkdir(exist_ok=True)
        self.base = self.folder / datetime.now().strftime("muzik_%Y%m%d_%H%M%S")
        h, w = frame.shape[:2]
        self.writer = cv2.VideoWriter(str(self.base) + "_video.avi", cv2.VideoWriter_fourcc(*"MJPG"),
                                      self.fps, (w, h))
        if not self.writer.isOpened():
            self.writer = None
            print("Can't start the video writer.")
            return
        self.t0, self.frames = now, 0
        self.engine.start_log(now)
        print(f"Recording... (press R again to stop) -> {self.base.name}.mp4")

    def write(self, frame, now):
        if self.writer is None:
            return
        target = int((now - self.t0) * self.fps) + 1
        while self.frames < target:
            self.writer.write(frame)
            self.frames += 1

    def stop(self, now):
        if self.writer is None:
            return
        self.writer.release()
        self.writer = None
        log = self.engine.stop_log()
        end = self.t0 + self.frames / self.fps
        base, t0 = self.base, self.t0
        job = threading.Thread(target=self._finish, args=(base, log, t0, end), daemon=True)
        job.start()
        self._jobs.append(job)

    @staticmethod
    def _finish(base, log, t0, end):
        """Mix the sound, then join it with the video (in the background so the app keeps running)."""
        try:
            wav = base.parent / (base.name + "_ses.wav")
            write_wav(wav, mix_log(log, t0, end))
            video = base.parent / (base.name + "_video.avi")
            out = base.parent / (base.name + ".mp4")
            ffmpeg = find_ffmpeg()
            if not ffmpeg:
                print(f"Saved {video.name} and {wav.name} (install imageio-ffmpeg to get one .mp4).")
                return
            cmd = [ffmpeg, "-y", "-loglevel", "error", "-i", str(video), "-i", str(wav),
                   "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
                   "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", str(out)]
            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode == 0 and out.is_file():
                try:
                    video.unlink()
                except OSError:
                    pass
                print(f"Saved recording: {out}  (+ clean sound: {wav.name})")
            else:
                print(f"ffmpeg failed ({result.stderr.strip()[:200]}). Kept {video.name} + {wav.name}.")
        except Exception as error:
            print(f"Recording error: {error}")

    def close(self, now):
        """Stop and wait until the .mp4 is written (called when the app quits)."""
        self.stop(now)
        if any(job.is_alive() for job in self._jobs):
            print("Finishing the recording ...", flush=True)
        for job in self._jobs:
            job.join(timeout=300)
