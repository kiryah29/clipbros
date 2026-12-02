import json

import pytest

from clipfarm.control import failure_reason, stream_state
from clipfarm.recorder import explain_failure


@pytest.mark.parametrize("msg,code", [
    ("error: No playable streams found on this URL: https://twitch.tv/somebody", "offline"),
    ("error: Unable to open URL: https://usher.ttvnw.net/x (404 Client Error)", "offline"),
    ("error: Unable to open URL: https://x (403 Client Error: Forbidden)", "blocked"),
    ("error: This stream is for subscribers only", "sub_only"),
    ("error: The specified stream(s) 'best' could not be found", "no_quality"),
    ("error: Read timeout while fetching segment", "network"),
    ("[stream.hls][error] Failed to reload playlist: Max retries exceeded", "network"),
    ("[cli][info] Stream ended", "ended"),
])
def test_streamlink_messages_get_a_plain_reason(msg, code):
    got, text = explain_failure(msg)
    assert got == code
    assert text and "streamlink" not in text.lower().replace("streamlink is not installed", "")


def test_channel_name_in_url_does_not_trigger_a_rule():
    # "geo" and "subscriber" in the channel name must not look like a geo-block / sub-only error
    assert explain_failure("error: No playable streams found on this URL: https://twitch.tv/geosubscriber")[0] == "offline"


def test_no_message_cases():
    assert explain_failure("", waited_s=45)[0] == "no_video"
    assert explain_failure("", ffmpeg_exit=1, streamlink_exit=0)[0] == "ffmpeg"
    assert explain_failure("", streamlink_exit=1)[0] == "streamlink"
    assert explain_failure("")[0] == "unknown"


def test_failure_reason_reads_file_then_log(tmp_path):
    assert failure_reason(tmp_path) == ""
    (tmp_path / "run.log").write_text("x\nrecording failed: jason: The channel is offline\n")
    assert failure_reason(tmp_path) == "jason: The channel is offline"
    (tmp_path / "failure.json").write_text(json.dumps([{"channel": "a", "code": "offline", "reason": "Offline."}]))
    assert failure_reason(tmp_path) == "a: Offline."


def test_stream_state_flags_a_failing_recorder():
    log = "[a] monitoring twitch chat\n[a] The channel is offline; retrying in 15 s (try 2 of 3)"
    assert stream_state(log) == "trouble"


def test_engine_gives_up_with_a_reason_and_writes_failure_file(tmp_path, monkeypatch):
    import asyncio

    from clipfarm import engine

    class Rec(engine.LiveRecorder):
        def __init__(self):
            self.attempt, self.started_at, self.last_error = 3, 0, "error: No playable streams found on this URL: x"
            self.sl = self.proc = None

        running = property(lambda self: False)

        def prune(self): ...
        def stop(self): ...

    class W(engine.ChannelWorker):
        def __init__(self):
            self.ch = {"name": "somebody"}
            self.recorder = Rec()
            self.failure, self.failure_code = None, ""
            self.det = type("D", (), {"tick": lambda *a: None, "mean": None, "open": False})()
            self.msg_count = self.late_count = 0
            self.audio = None
            self.cfg = {}

    w = W()
    asyncio.run(asyncio.wait_for(w._ticker(), 5))
    assert w.failure_code == "offline" and "offline" in w.failure

    async def fake_run(self):
        self.failure, self.failure_code = w.failure, w.failure_code
    monkeypatch.setattr(engine, "ClipQueue", lambda p: None)
    monkeypatch.setattr(engine.ChannelWorker, "__init__", lambda self, s, c, q, d: setattr(self, "ch", c))
    monkeypatch.setattr(engine.ChannelWorker, "run", fake_run)
    out = asyncio.run(engine.run_live({}, [{"name": "somebody", "enabled": True}], tmp_path))
    assert out and "somebody" in out[0]
    assert json.loads((tmp_path / engine.FAILURE_FILE).read_text())[0]["code"] == "offline"


def test_failed_run_keeps_its_reason(tmp_path):
    import asyncio
    import sys

    from clipfarm.control import RunManager

    def failing_cmd(run_dir, channel, game, minutes):
        code = ("import sys,json,pathlib;pathlib.Path(sys.argv[1], 'failure.json').write_text(json.dumps("
                "[{'channel':'x','code':'offline','reason':'The channel is offline.'}]));sys.exit(1)")
        return [sys.executable, "-c", code, str(run_dir)]

    async def go():
        rm = RunManager(tmp_path / "runs", cmd=failing_cmd)
        r = rm.start("somebody", "", 1)
        await asyncio.gather(*rm.tasks)
        return r

    r = asyncio.run(go())
    assert r["status"] == "failed" and r["reason"] == "x: The channel is offline."
