"""Instagram: connect, review a run clip, post it as a reel through a fake Graph API."""
import asyncio
import json
import time
from urllib.parse import parse_qs, urlparse

import aiohttp
from aiohttp import web

from clipfarm.control import hash_password
from clipfarm.instagram import api as ig
from clipfarm.queue import ClipQueue
from clipfarm.tiktok import api as tt
from clipfarm.tiktok.webapp import build_app

TT = tt.Config("ck", "cs", "https://clipbros.test/callback")
IG = ig.Config("app", "secret", ("https://clipbros.test/callback/instagram",
                                 "https://laptop.clipbros.test/callback/instagram"))


def fake_graph(calls, pages=({"id": "p1"}, {"id": "p2"})):
    async def oauth(req):
        q = dict(req.query)
        if q.get("grant_type") == "fb_exchange_token":
            calls["exchange"] = q
            return web.json_response({"access_token": "long", "token_type": "bearer"})
        calls["code"] = q
        return web.json_response({"access_token": "short", "token_type": "bearer", "expires_in": 5000})

    async def accounts(req):
        return web.json_response({"data": list(pages)})

    async def node(req):
        i = req.match_info["id"]
        if i == "p1":                            # a Page without an Instagram account
            return web.json_response({"id": "p1", "access_token": "pt1"})
        if i == "p2":
            calls["page_token_with"] = req.query["access_token"]
            return web.json_response({"id": "p2", "access_token": "page-token",
                                      "instagram_business_account": {"id": "1784"}})
        if i == "1784":
            calls["me_token"] = req.query["access_token"]
            return web.json_response({"id": "1784", "username": "clipbros.cb", "profile_picture_url": ""})
        if i == "c1":
            calls["polls"] = calls.get("polls", 0) + 1
            return web.json_response({"status_code": "FINISHED" if calls["polls"] > 1 else "IN_PROGRESS"})
        return web.json_response({"permalink": "https://www.instagram.com/reel/abc/"})

    async def media(req):
        calls["media"] = dict(await req.post())
        return web.json_response({"id": "c1"})

    async def rupload(req):
        calls.setdefault("upload", []).append({"container": req.match_info["c"], "body": await req.read(),
                                               **{k: req.headers.get(k) for k in ("Authorization", "offset", "file_size")}})
        if calls.get("upload_fails"):
            return web.json_response({"debug_info": {"retriable": False, "type": "ProcessingFailedError",
                                                     "message": "unauthorized user request"}})
        return web.json_response({"success": True, "message": "Upload successful."})

    async def publish(req):
        calls.setdefault("publish", []).append(dict(await req.post()))
        return web.json_response({"id": "m1"})

    app = web.Application()
    v = ig.VERSION
    app.add_routes([web.get(f"/{v}/oauth/access_token", oauth), web.get(f"/{v}/me/accounts", accounts),
                    web.post(f"/{v}/{{ig}}/media", media), web.post(f"/{v}/{{ig}}/media_publish", publish),
                    web.post(f"/ig-api-upload/{v}/{{c}}", rupload), web.get(f"/{v}/{{id}}", node)])
    return app


def make_run(tmp_path, rid="20261125-173803-7542"):
    run_dir = tmp_path / "control" / rid
    (run_dir / "clips").mkdir(parents=True)
    now = time.time()
    (run_dir / "run.json").write_text(json.dumps(
        {"id": rid, "channel": "nickmercs", "game": "gta6", "minutes": 30, "status": "done",
         "created": now, "started": now, "ended": now}))
    reel = run_dir / "clips" / "00003_reel.mp4"
    reel.write_bytes(b"reel-bytes")
    q = ClipQueue(run_dir / "queue.db")
    cid = q.add("nickmercs", "twitch", 0, 10, 5.0, {"hook": 'Nick: "DUDE DUDE DUDE"'})
    q.update(cid, reel_path=str(reel), status="crafted")
    q.db.close()
    return rid, cid, run_dir


def test_connect_review_and_post_a_reel(tmp_path, monkeypatch):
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
        app = build_app(TT, tmp_path / "q.db", tmp_path / "tiktok_token.json",
                        password_hash=hash_password("pw", 1000), allow_posting=True,
                        control_dir=tmp_path / "control", ig_cfg=IG)
        app["poster"].posters["instagram"].__self__.poll_s = 0.01
        r = web.AppRunner(app)
        await r.setup()
        s = web.TCPSite(r, "127.0.0.1", 0)
        await s.start()
        base = f"http://127.0.0.1:{s._server.sockets[0].getsockname()[1]}"
        clip = f"{base}/runs/{rid}/clip/{cid}/instagram"
        out = {}
        async with aiohttp.ClientSession(cookie_jar=aiohttp.CookieJar(unsafe=True)) as anon:
            out["anon_review"] = (await anon.get(clip, allow_redirects=False)).status
        async with aiohttp.ClientSession(cookie_jar=aiohttp.CookieJar(unsafe=True)) as c:
            await c.post(base + "/signin", data={"password": "pw"})
            login = await c.get(base + "/instagram/login", allow_redirects=False)
            q = parse_qs(urlparse(login.headers["Location"]).query)
            out["auth"] = login.headers["Location"].split("?")[0]
            out["scope"] = q["scope"][0]
            out["bad_state"] = await (await c.get(f"{base}/callback/instagram?code=abc&state=nope")).text()
            await c.get(f"{base}/callback/instagram?code=abc%23_&state={q['state'][0]}")
            out["account"] = await (await c.get(base + "/instagram")).text()
            out["clips"] = await (await c.get(base + "/clips")).text()
            out["review"] = await (await c.get(clip)).text()
            out["no_consent"] = await (await c.post(clip + "/post", data={"caption": "x"})).text()
            out["posting"] = await (await c.post(clip + "/post", data={
                "caption": "hi", "share_to_feed": "on", "consent": "on"})).text()
            # nobody polls (the page was closed): the app publishes the reel on its own
            for _ in range(200):
                if (ClipQueue(run_dir / "queue.db").get(cid).receipt.get("posted_to") or {}).get("instagram"):
                    break
                await asyncio.sleep(0.02)
            out["s1"] = await (await c.get(base + "/instagram/status/c1")).json()
            out["again"] = await (await c.post(clip + "/post", data={
                "caption": "hi", "consent": "on"})).text()
            out["s2"] = await (await c.get(base + "/instagram/status/c1")).json()
            out["clips_after"] = await (await c.get(base + "/clips")).text()
        await r.cleanup()
        await g.cleanup()
        return out

    out = asyncio.run(run())
    assert out["anon_review"] == 302
    assert out["auth"] == "https://www.facebook.com/dialog/oauth"
    assert out["scope"] == ("instagram_basic,instagram_content_publish,pages_show_list,"
                            "pages_read_engagement,business_management")
    assert "Invalid login state" in out["bad_state"] and "exchange" in calls   # only the good state got through
    assert calls["code"]["code"] == "abc" and calls["code"]["client_secret"] == "secret"
    assert calls["code"]["redirect_uri"] == "https://clipbros.test/callback/instagram"
    assert calls["exchange"]["fb_exchange_token"] == "short" and calls["page_token_with"] == "long"
    assert "@clipbros.cb" in out["account"] and calls["me_token"] == "page-token"
    assert calls["media"]["access_token"] == "page-token"
    assert f"/runs/{rid}/clip/{cid}/instagram'>Post to Instagram" in out["clips"]
    assert "Nick: &quot;DUDE DUDE DUDE&quot;" in out["review"] and "name='consent'" in out["review"]
    assert "Not posted" in out["no_consent"] and "processing" in out["posting"]
    assert calls["media"]["media_type"] == "REELS" and calls["media"]["share_to_feed"] == "true"
    assert calls["media"]["upload_type"] == "resumable" and "video_url" not in calls["media"]
    up, = calls["upload"]                                        # the app sent the file itself
    assert up["container"] == "c1" and up["body"] == b"reel-bytes"
    assert up["Authorization"] == "OAuth page-token" and up["offset"] == "0" and up["file_size"] == "10"
    assert out["s1"]["status"] == "PUBLISHED" and out["s1"]["permalink"].endswith("/reel/abc/")
    assert out["s2"] == out["s1"] and len(calls["publish"]) == 1               # published once
    assert "Already posting" in out["again"] and len(calls["upload"]) == 1     # no second post
    r = ClipQueue(run_dir / "queue.db").get(cid).receipt
    assert r["posted_to"]["instagram"] == "https://www.instagram.com/reel/abc/"
    assert "Post to Instagram" not in out["clips_after"] and "On Instagram" in out["clips_after"]


def test_redirect_uri_follows_the_host_and_is_reused_for_the_code(tmp_path, monkeypatch):
    calls = {}

    async def run():
        g = web.AppRunner(fake_graph(calls))
        await g.setup()
        gs = web.TCPSite(g, "127.0.0.1", 0)
        await gs.start()
        monkeypatch.setattr(ig, "GRAPH", f"http://127.0.0.1:{gs._server.sockets[0].getsockname()[1]}")
        app = build_app(TT, tmp_path / "q.db", tmp_path / "t.json", password_hash=hash_password("pw", 1000),
                        allow_posting=True, control_dir=tmp_path / "control", ig_cfg=IG)
        r = web.AppRunner(app)
        await r.setup()
        s = web.TCPSite(r, "127.0.0.1", 0)
        await s.start()
        base = f"http://127.0.0.1:{s._server.sockets[0].getsockname()[1]}"
        async with aiohttp.ClientSession(cookie_jar=aiohttp.CookieJar(unsafe=True)) as c:
            await c.post(base + "/signin", data={"password": "pw"})
            login = await c.get(base + "/instagram/login?redirect_uri=https://evil.test/x",
                                headers={"X-Forwarded-Host": "laptop.clipbros.test"}, allow_redirects=False)
            q = parse_qs(urlparse(login.headers["Location"]).query)
            # the callback comes back without the header: the stored redirect still wins
            await c.get(f"{base}/callback/instagram?code=abc&state={q['state'][0]}")
        await r.cleanup()
        await g.cleanup()
        return q["redirect_uri"][0]

    sent = asyncio.run(run())
    assert sent == calls["code"]["redirect_uri"] == "https://laptop.clipbros.test/callback/instagram"


def test_redirect_for_only_returns_listed_uris():
    assert IG.redirect_for("laptop.clipbros.test:443") == IG.redirect_uris[1]
    assert IG.redirect_for("LAPTOP.clipbros.test, proxy.internal") == IG.redirect_uris[1]
    assert IG.redirect_for("clipbros.test") == IG.redirect_uris[0]
    assert IG.redirect_for("evil.test") == IG.redirect_uris[0] and IG.redirect_for("") == IG.redirect_uris[0]


def test_config_reads_the_comma_separated_list(monkeypatch):
    monkeypatch.setenv("INSTAGRAM_APP_ID", "a")
    monkeypatch.setenv("INSTAGRAM_APP_SECRET", "s")
    monkeypatch.setenv("INSTAGRAM_REDIRECT_URIS", " https://a.test/cb , https://b.test/cb,")
    assert ig.Config.from_env().redirect_uris == ("https://a.test/cb", "https://b.test/cb")
    monkeypatch.setenv("INSTAGRAM_REDIRECT_URIS", "")
    assert ig.Config.from_env() is None


def test_without_setup_the_page_says_what_is_missing(tmp_path):
    async def run():
        app = build_app(TT, tmp_path / "q.db", tmp_path / "t.json", password_hash=hash_password("pw", 1000),
                        allow_posting=True, control_dir=tmp_path / "control")
        r = web.AppRunner(app)
        await r.setup()
        s = web.TCPSite(r, "127.0.0.1", 0)
        await s.start()
        base = f"http://127.0.0.1:{s._server.sockets[0].getsockname()[1]}"
        async with aiohttp.ClientSession(cookie_jar=aiohttp.CookieJar(unsafe=True)) as c:
            await c.post(base + "/signin", data={"password": "pw"})
            text = await (await c.get(base + "/instagram")).text()
            guessed = (await c.get(base + "/ig/media/" + "a" * 30 + ".mp4")).status
        await r.cleanup()
        return text, guessed

    text, guessed = asyncio.run(run())
    assert "INSTAGRAM_APP_ID" in text and guessed == 404


def test_posting_off_means_no_instagram_pages(tmp_path):
    app = build_app(TT, tmp_path / "q.db", tmp_path / "t.json", control_dir=tmp_path / "control", ig_cfg=IG)
    paths = {r.resource.canonical for r in app.router.routes() if r.resource}
    assert not any("instagram" in p or "/ig/" in p for p in paths)


def test_no_page_with_instagram_gives_a_clear_error(tmp_path, monkeypatch):
    async def run():
        g = web.AppRunner(fake_graph({}, pages=({"id": "p1"},)))
        await g.setup()
        gs = web.TCPSite(g, "127.0.0.1", 0)
        await gs.start()
        monkeypatch.setattr(ig, "GRAPH", f"http://127.0.0.1:{gs._server.sockets[0].getsockname()[1]}")
        async with aiohttp.ClientSession() as http:
            try:
                await ig.InstagramClient(IG, http).exchange_code("abc", IG.redirect_uris[0])
            except ig.InstagramError as ex:
                return str(ex)
            finally:
                await g.cleanup()

    assert "No Facebook Page linked to an Instagram" in asyncio.run(run())


def test_graph_errors_are_readable():
    try:
        ig._check({"error": {"message": "Invalid OAuth access token.", "code": 190}})
    except ig.InstagramError as ex:
        assert "Invalid OAuth access token." in str(ex) and "190" in str(ex)


def test_failed_video_upload_is_a_readable_error(tmp_path, monkeypatch):
    calls = {"upload_fails": True}
    reel = tmp_path / "reel.mp4"
    reel.write_bytes(b"reel-bytes")

    async def run():
        g = web.AppRunner(fake_graph(calls))
        await g.setup()
        gs = web.TCPSite(g, "127.0.0.1", 0)
        await gs.start()
        monkeypatch.setattr(ig, "RUPLOAD", f"http://127.0.0.1:{gs._server.sockets[0].getsockname()[1]}")
        tok = ig.Token({"access_token": "page-token", "user_id": "1784"})
        async with aiohttp.ClientSession() as http:
            try:
                await ig.InstagramClient(IG, http).upload_video(tok, "c1", reel)
            except ig.InstagramError as ex:
                return str(ex)
            finally:
                await g.cleanup()

    msg = asyncio.run(run())
    assert msg == "Video upload failed: ProcessingFailedError: unauthorized user request"
