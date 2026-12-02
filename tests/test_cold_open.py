"""Cold open: the reel opens on the peak, flashes, then plays the clip from its start."""
import shutil
import subprocess

import pytest

from clipfarm import engine
from clipfarm.config import channel_settings, load_settings
from clipfarm.craft.captions import Word
from clipfarm.craft.reel import cold_open_source, probe_duration
from clipfarm.queue import ClipQueue

needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")


def make_video(path, seconds=8):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i",
                    f"testsrc=size=320x240:rate=30:duration={seconds}", "-f", "lavfi", "-i",
                    f"sine=frequency=440:duration={seconds}", "-c:v", "libx264", "-c:a", "aac",
                    "-shortest", str(path)], check=True)


@needs_ffmpeg
def test_cold_open_source_puts_the_peak_first(tmp_path):
    raw = tmp_path / "1_raw.mp4"
    make_video(raw)
    out = tmp_path / "1_cold.mp4"
    tease = cold_open_source(raw, out, lead=1.0, length=5.0, t0=3.7, t1=4.7)
    assert tease == 1.0
    assert abs(probe_duration(out) - 6.0) < 0.15


@needs_ffmpeg
def test_craft_with_cold_open_shifts_captions_and_records_the_experiment(tmp_path, monkeypatch):
    cfg = channel_settings(load_settings(), {"name": "x", "platform": "twitch"})
    cfg = {**cfg, "data_dir": None,
           "clip": {**cfg["clip"], "cold_open": {**cfg["clip"]["cold_open"], "enabled": True}},
           "reel": {**cfg["reel"], "transcriber": "none"}}
    raw = tmp_path / "1_raw.mp4"
    make_video(raw, 8)
    seen = {}

    def fake_render(src, reel, rcfg, facecam, words, **k):
        seen.update(src=src, exists=src.exists(), words=words, **k)

    monkeypatch.setattr(engine, "render_reel", fake_render)
    monkeypatch.setattr(engine, "pick_facecam", lambda *a, **k: (None, "none"))
    monkeypatch.setattr(engine, "anchor_cut", lambda *a, **k: {"start": 1.0, "end": 7.0,
                                                               "peak": 4.0, "onset": 3.5})
    q = ClipQueue(tmp_path / "q.db")
    cid = q.add("x", "twitch", 0, 30, 50, {"hook": "h", "clip_agent": {"clip_type": "funny"}},
                raw_path=str(raw))
    engine.craft_clip(q, cid, cfg, None, words=[Word("hey", 1.5, 1.8)],
                      nudity_check=lambda *a, **k: {"decision": "clean", "ranges": [], "why": "ok"})
    c = q.get(cid)
    assert c.status == "crafted"
    assert seen["src"].name == "1_cold.mp4" and seen["exists"] and not seen["src"].exists()
    assert seen["lead"] == 0.0 and seen["length"] == 7.0          # 6 s clip + 1 s teaser
    assert [round(w.start, 2) for w in seen["words"]] == [1.5]    # 0.5 s into the clip + 1 s
    exp = c.receipt["experiment"]
    assert exp["cold_open_s"] == 1.0 and exp["peak_s"] == 3.0 and exp["onset_s"] == 2.5
    assert c.receipt["anchor"]["min_length_s"] == 15               # funny: shorter minimum
