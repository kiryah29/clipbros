"""Post queue: approved clips are spaced out and posted to each platform on their own."""
import asyncio
import json

import aiohttp
from aiohttp import web

from clipfarm.control import RunManager, hash_password
from clipfarm.instagram import api as ig
from clipfarm.posting import MAX_TRIES, Poster, PostQueue
from clipfarm.queue import ClipQueue
from clipfarm.tiktok.webapp import build_app

from test_instagram import IG, TT, fake_graph, make_run

H = 3600


def add_clip(run_dir, hook="second"):
    q = ClipQueue(run_dir / "queue.db")
    reel = run_dir / "clips" / f"{hook}.mp4"
    reel.write_bytes(b"x")
    cid = q.add("nickmercs", "twitch", 0, 10, 4.0, {"hook": hook})
    q.update(cid, reel_path=str(reel), status="crafted")
    q.db.close()
    return cid


def test_second_clip_waits_the_gap_after_the_last_post(tmp_path):
    q = PostQueue(tmp_path / "pq.json")
    a = q.add("r", 1, now=1000)
    b = q.add("r", 2, now=1001)
    c = q.add("r", 3, now=1002)
    assert a["slot_at"] == 1002 and b["slot_at"] == 1002 + 4 * H and c["slot_at"] == 1002 + 8 * H
    assert a["platforms"]["tiktok"]["state"] == "manual"      # no TikTok privacy picked yet
    assert a["platforms"]["instagram"]["state"] == "queued"
    a["started_at"] = q.last_post_at = 2000                    # A went out at 2000
    q.reflow(now=2001)
    assert b["slot_at"] == 2000 + 4 * H                        # 4 h after the real post
    assert q.remove("r", 2, now=2001) and c["slot_at"] == 2000 + 4 * H   # C moves up
    q.post_now("r", 3, now=2002)
    assert c["slot_at"] == 2002
    q.update_settings({"gap_hours": "2,5", "auto_tiktok": "on", "tiktok_privacy": "SELF_ONLY"})
    assert q.settings["gap_hours"] == 2.5 and not q.settings["auto"]["instagram"]
    assert c["platforms"]["tiktok"]["state"] == "queued" and c["platforms"]["instagram"]["state"] == "manual"
    again = PostQueue(tmp_path / "pq.json")                    # survives a restart
    assert again.settings["gap_hours"] == 2.5 and again.get("r", 3)["slot_at"] == c["slot_at"]


def test_restart_during_upload_is_not_retried_blindly(tmp_path):
    q = PostQueue(tmp_path / "pq.json")
    it = q.add("r", 1)
    it["started_at"] = 1
    it["platforms"]["youtube"]["state"] = "posting"
    q.save()
    st = PostQueue(tmp_path / "pq.json").get("r", 1)["platforms"]["youtube"]
    assert st["state"] == "failed" and st["tries"] == MAX_TRIES and "stopped" in st["error"]


def test_poster_posts_due_clips_and_retries(tmp_path):
    rid, first, run_dir = make_run(tmp_path)
    second = add_clip(run_dir)
    runs = RunManager(tmp_path / "control")
    q = PostQueue(tmp_path / "pq.json")
    posted, fail = [], {"youtube": 1}

    def fake(p):
        async def post(r, c, settings):
            if fail.get(p):
                fail[p] -= 1
                raise RuntimeError(f"{p} is down")
            posted.append((p, c))
            return f"https://{p}.test/{c}"
        return post

    poster = Poster(q, runs, {p: fake(p) for p in ("instagram", "tiktok", "youtube")})
    runs.update_receipt(rid, second, {"posted_to": {"youtube": "https://youtube.test/by-hand"}})
    q.add(rid, first, now=100)
    q.add(rid, second, now=101, posted_to={"youtube": "https://youtube.test/by-hand"})

    asyncio.run(poster.tick(now=200))
    one = q.get(rid, first)["platforms"]
    assert one["instagram"]["state"] == "posted" and one["youtube"]["state"] == "failed"
    assert one["tiktok"]["state"] == "manual" and runs.clip(rid, first).status == "posted"
    asyncio.run(poster.tick(now=300))                          # second clip: not within the gap
    assert q.get(rid, second)["started_at"] is None
    one["youtube"]["next_try"] = 0
    asyncio.run(poster.tick(now=400))                          # the retry goes first
    assert one["youtube"]["state"] == "posted"
    asyncio.run(poster.tick(now=200 + 4 * H))
    two = q.get(rid, second)["platforms"]
    assert two["instagram"]["state"] == "posted" and two["youtube"]["url"] == "https://youtube.test/by-hand"
    assert ("youtube", second) not in posted                   # never posted twice
    q.settings["paused"] = True
    q.add(rid, add_clip(run_dir, "third"), now=1)
    asyncio.run(poster.tick(now=10 * H))
    assert len(posted) == 3
    assert runs.keep(rid) is False and q.keeps_run(rid)        # third clip still waits: keep its run


def test_approve_on_posts_page_queues_and_posts_to_instagram(tmp_path, monkeypatch):
    calls = {}
    rid, cid, run_dir = make_run(tmp_path)

    async def run():
        g = web.AppRunner(fake_graph(calls))
        await g.setup()
        gs = web.TCPSite(g, "127.0.0.1", 0)
        await gs.start()
        gbase = f"http://127.0.0.1:{gs._server.sockets[0].getsockname()[1]}"
        monkeypatch.setattr(ig, "GRAPH", gbase)
        monkeypatch.setattr(ig, "RUPLOAD", gbase)
        ig.TokenStore(tmp_path / "instagram_token.json").save(
            ig.Token({"access_token": "page-token", "user_id": "1784", "expires_in": 9999}))
        app = build_app(TT, tmp_path / "q.db", tmp_path / "tiktok_token.json",
                        password_hash=hash_password("pw", 1000), allow_posting=True,
                        control_dir=tmp_path / "control", ig_cfg=IG, post_loop=False)
        r = web.AppRunner(app)
        await r.setup()
        s = web.TCPSite(r, "127.0.0.1", 0)
        await s.start()
        base = f"http://127.0.0.1:{s._server.sockets[0].getsockname()[1]}"
        out = {}
        async with aiohttp.ClientSession(cookie_jar=aiohttp.CookieJar(unsafe=True)) as c:
            out["anon"] = (await c.get(base + "/control/posts", allow_redirects=False)).status
            await c.post(base + "/signin", data={"password": "pw"})
            out["before"] = await (await c.get(base + "/control/posts?status=crafted")).text()
            ap = await c.post(f"{base}/runs/{rid}/clip/{cid}/approve",
                              data={"next": "/control/posts?status=crafted"}, allow_redirects=False)
            out["redirect"] = ap.headers["Location"]
            out["evil"] = (await c.post(f"{base}/runs/{rid}/clip/{cid}/approve",
                                        data={"next": "https://evil.test"}, allow_redirects=False)).headers["Location"]
            out["queued"] = await (await c.get(base + "/control/posts")).text()
            poster = app["poster"]
            poster.posters["instagram"].__self__.poll_s = 0
            await poster.tick()
            out["after"] = await (await c.get(base + "/control/posts?status=posted")).text()
            await c.post(base + "/control/posts/settings", data={"gap_hours": "3", "auto_youtube": "on"})
            out["settings"] = json.loads((tmp_path / "post_queue.json").read_text())["settings"]
        await r.cleanup()
        await g.cleanup()
        return out

    out = asyncio.run(run())
    assert out["anon"] == 302
    assert "To review 1" in out["before"] and "Post queue" in out["before"]
    assert out["redirect"] == "/control/posts?status=crafted" and out["evil"] == f"/clips?run={rid}"
    assert "Posts next check" in out["queued"] and "to Instagram, YouTube" in out["queued"]
    assert calls["media"]["media_type"] == "REELS" and calls["publish"]
    assert "Instagram &check;" in out["after"] and "https://www.instagram.com/reel/abc/" in out["after"]
    assert "YouTube: failed" in out["after"]                   # not set up in this test
    assert out["settings"]["gap_hours"] == 3 and out["settings"]["auto"] == {
        "instagram": False, "tiktok": False, "youtube": True}


def test_tiktok_auto_post_uses_saved_choices(tmp_path, monkeypatch):
    from clipfarm.tiktok import api as tt
    from test_tiktok import fake_tiktok

    calls = {}
    rid, cid, _ = make_run(tmp_path)

    async def run():
        f = web.AppRunner(fake_tiktok(calls))
        await f.setup()
        fs = web.TCPSite(f, "127.0.0.1", 0)
        await fs.start()
        monkeypatch.setattr(tt, "API", f"http://127.0.0.1:{fs._server.sockets[0].getsockname()[1]}")
        tt.TokenStore(tmp_path / "tiktok_token.json").save(tt.Token({"access_token": "a", "expires_in": 9999}))
        app = build_app(TT, tmp_path / "q.db", tmp_path / "tiktok_token.json", allow_posting=True,
                        control_dir=tmp_path / "control", post_loop=False)
        r = web.AppRunner(app)
        await r.setup()                      # on_startup makes the http session
        poster = app["poster"]
        state = poster.posters["tiktok"].__self__
        state.poll_s = 0
        bad = None
        try:
            await poster.posters["tiktok"](rid, cid, {"tiktok_privacy": "PUBLIC_TO_EVERYONE"})
        except tt.TikTokError as ex:
            bad = str(ex)
        url = await poster.posters["tiktok"](rid, cid, {"tiktok_privacy": "SELF_ONLY", "tiktok_comments": True,
                                                        "tiktok_duet": True})
        receipt = state.runs.clip(rid, cid).receipt
        await r.cleanup()
        await f.cleanup()
        return bad, url, receipt

    bad, url, receipt = asyncio.run(run())
    assert "not allowed" in bad
    info = calls["init"]["post_info"]
    assert info["privacy_level"] == "SELF_ONLY" and info["disable_comment"] is False
    assert info["disable_duet"] is True and info["disable_stitch"] is True   # duet off on the account
    assert info["title"].startswith('Nick: "DUDE DUDE DUDE"')
    assert url == "https://www.tiktok.com/@bob" and receipt["posted_to"]["tiktok"] == url


def test_connections_page_shows_accounts_and_disconnects(tmp_path, monkeypatch):
    calls = {}

    async def run():
        g = web.AppRunner(fake_graph(calls))
        await g.setup()
        gs = web.TCPSite(g, "127.0.0.1", 0)
        await gs.start()
        gbase = f"http://127.0.0.1:{gs._server.sockets[0].getsockname()[1]}"
        monkeypatch.setattr(ig, "GRAPH", gbase)
        monkeypatch.setattr(ig, "RUPLOAD", gbase)
        store = ig.TokenStore(tmp_path / "instagram_token.json")
        store.save(ig.Token({"access_token": "page-token", "user_id": "1784", "expires_in": 9999}))
        app = build_app(TT, tmp_path / "q.db", tmp_path / "tiktok_token.json",
                        password_hash=hash_password("pw", 1000), allow_posting=True,
                        control_dir=tmp_path / "control", ig_cfg=IG, post_loop=False)
        r = web.AppRunner(app)
        await r.setup()
        s = web.TCPSite(r, "127.0.0.1", 0)
        await s.start()
        base = f"http://127.0.0.1:{s._server.sockets[0].getsockname()[1]}"
        out = {}
        async with aiohttp.ClientSession(cookie_jar=aiohttp.CookieJar(unsafe=True)) as c:
            out["anon"] = (await c.get(base + "/control/connections", allow_redirects=False)).status
            out["privacy"] = (await c.get(base + "/privacy", allow_redirects=False)).status
            await c.post(base + "/signin", data={"password": "pw"})
            out["page"] = await (await c.get(base + "/control/connections")).text()
            lo = await c.post(base + "/instagram/logout", data={"next": "/control/connections"},
                              allow_redirects=False)
            out["back"] = lo.headers["Location"]
            out["evil"] = (await c.post(base + "/youtube/logout", data={"next": "https://evil.test"},
                                        allow_redirects=False)).headers["Location"]
            out["gone"] = store.load() is None
            out["after"] = await (await c.get(base + "/control/connections")).text()
        await r.cleanup()
        await g.cleanup()
        return out

    out = asyncio.run(run())
    assert out["anon"] == 302 and out["privacy"] == 200
    page = out["page"]
    assert "Instagram</b> <span class='badge'>connected" in page and "@" in page
    assert "TikTok</b> <span class='badge'>not connected" in page and "href='/login'" in page
    assert "YouTube</b> <span class='badge'>not set up" in page
    assert out["back"] == "/control/connections" and out["evil"] == "/youtube" and out["gone"]
    assert "Instagram</b> <span class='badge'>not connected" in out["after"]
    assert "Auto posting is on, so queued clips will fail on Instagram" in out["after"]


def test_dashboard_tiles_after_sign_in(tmp_path):
    rid, cid, run_dir = make_run(tmp_path)
    held = add_clip(run_dir, "held one")
    q = ClipQueue(run_dir / "queue.db")
    q.update(held, status="held")
    q.db.close()

    async def run():
        app = build_app(TT, tmp_path / "q.db", tmp_path / "tiktok_token.json",
                        password_hash=hash_password("pw", 1000), allow_posting=True,
                        control_dir=tmp_path / "control", ig_cfg=IG, post_loop=False)
        r = web.AppRunner(app)
        await r.setup()
        s = web.TCPSite(r, "127.0.0.1", 0)
        await s.start()
        base = f"http://127.0.0.1:{s._server.sockets[0].getsockname()[1]}"
        async with aiohttp.ClientSession(cookie_jar=aiohttp.CookieJar(unsafe=True)) as c:
            anon = (await c.get(base + "/dashboard", allow_redirects=False)).status
            signin = await c.post(base + "/signin", data={"password": "pw"}, allow_redirects=False)
            await c.post(f"{base}/runs/{rid}/clip/{cid}/approve")
            page = await (await c.get(base + "/dashboard")).text()
        await r.cleanup()
        return anon, signin.headers["Location"], page

    anon, landing, page = asyncio.run(run())
    assert anon == 302 and landing == "/dashboard"
    for href in ("/control", "/control/posts?status=crafted", "/control/posts", "/control/connections",
                 "/clips", "/hooklab"):
        assert f"class='tile' href='{href}'" in page
    assert "1 held for a safety check" in page
    assert "<h3>Posts</h3><div class='big'>1</div>" in page          # the approved clip waits in the queue
    assert "<h3>Connections</h3><div class='big'>0/3</div>" in page
    assert "Auto on but not connected: Instagram, YouTube" in page


def test_held_clip_needs_a_confirmed_approve(tmp_path):
    rid, cid, run_dir = make_run(tmp_path)
    q = ClipQueue(run_dir / "queue.db")
    q.update(cid, status="held", receipt={**q.get(cid).receipt, "hold_reasons": ["nudity check: unsure"]})
    q.db.close()

    async def run():
        app = build_app(TT, tmp_path / "q.db", tmp_path / "tiktok_token.json",
                        password_hash=hash_password("pw", 1000), allow_posting=True,
                        control_dir=tmp_path / "control", ig_cfg=IG, post_loop=False)
        r = web.AppRunner(app)
        await r.setup()
        s = web.TCPSite(r, "127.0.0.1", 0)
        await s.start()
        base = f"http://127.0.0.1:{s._server.sockets[0].getsockname()[1]}"
        url = f"{base}/runs/{rid}/clip/{cid}/approve"
        out = {}
        async with aiohttp.ClientSession(cookie_jar=aiohttp.CookieJar(unsafe=True)) as c:
            await c.post(base + "/signin", data={"password": "pw"})
            first = await c.post(url, data={"next": "/control/posts"}, allow_redirects=False)
            out["first"] = (first.status, await first.text())
            out["status_after_first"] = ClipQueue(run_dir / "queue.db").get(cid).status
            out["queued_after_first"] = app["poster"].queue.get(rid, cid)
            ok = await c.post(url, data={"next": "/control/posts", "confirm_held": "1"},
                              allow_redirects=False)
            out["ok"] = (ok.status, ok.headers.get("Location"))
            out["queued"] = app["poster"].queue.get(rid, cid)
        await r.cleanup()
        return out

    out = asyncio.run(run())
    status, page = out["first"]
    assert status == 409 and "nudity check: unsure" in page and "name='confirm_held'" in page
    assert out["status_after_first"] == "held" and out["queued_after_first"] is None
    assert out["ok"] == (302, "/control/posts") and out["queued"] is not None
    assert ClipQueue(run_dir / "queue.db").get(cid).status == "approved"


def test_platform_that_took_the_video_is_never_posted_again(tmp_path):
    """A post fn marks the clip as soon as the platform accepts it; if a later step fails,
    the retry must see that mark instead of uploading again."""
    rid, cid, _ = make_run(tmp_path)
    runs = RunManager(tmp_path / "control")
    q = PostQueue(tmp_path / "pq.json")
    q.settings["auto"] = {"instagram": True, "tiktok": False, "youtube": False}
    calls = []

    async def instagram(r, c, settings):
        calls.append(c)
        runs.set_posted(r, c, "instagram", "media-1")     # Meta published it ...
        raise RuntimeError("permalink lookup timed out")  # ... then a follow-up call failed

    poster = Poster(q, runs, {"instagram": instagram})
    q.add(rid, cid, now=100)
    asyncio.run(poster.tick(now=200))
    st = q.get(rid, cid)["platforms"]["instagram"]
    assert st["state"] == "failed"
    st["next_try"] = 0
    asyncio.run(poster.tick(now=300))
    assert st["state"] == "posted" and st["url"] == "media-1" and calls == [cid]


def test_tiktok_status_hiccup_or_failure_never_double_posts(tmp_path, monkeypatch):
    from clipfarm.tiktok import api as tt
    from test_tiktok import fake_tiktok

    calls = {"statuses": ["ERR", "PUBLISH_COMPLETE"]}
    rid, cid, run_dir = make_run(tmp_path)
    second = add_clip(run_dir)

    async def run():
        f = web.AppRunner(fake_tiktok(calls))
        await f.setup()
        fs = web.TCPSite(f, "127.0.0.1", 0)
        await fs.start()
        monkeypatch.setattr(tt, "API", f"http://127.0.0.1:{fs._server.sockets[0].getsockname()[1]}")
        tt.TokenStore(tmp_path / "tiktok_token.json").save(tt.Token({"access_token": "a", "expires_in": 9999}))
        app = build_app(TT, tmp_path / "q.db", tmp_path / "tiktok_token.json", allow_posting=True,
                        control_dir=tmp_path / "control", post_loop=False)
        r = web.AppRunner(app)
        await r.setup()
        state = app["poster"].posters["tiktok"].__self__
        state.poll_s = 0
        url = await state.auto_post(rid, cid, {"tiktok_privacy": "SELF_ONLY"})
        calls["statuses"] = ["FAILED"]
        failed = None
        try:
            await state.auto_post(rid, second, {"tiktok_privacy": "SELF_ONLY"})
        except tt.TikTokError as ex:
            failed = str(ex)
        out = (url, state.runs.clip(rid, cid).receipt, state.runs.clip(rid, second).receipt, failed)
        await r.cleanup()
        await f.cleanup()
        return out

    url, first, second_receipt, failed = asyncio.run(run())
    assert url == "https://www.tiktok.com/@bob" and first["posted_to"]["tiktok"] == url
    assert len(calls["chunks"]) == 2                               # one upload per clip, no repeat
    assert "too_short" in failed and "tiktok" not in (second_receipt.get("posted_to") or {})
