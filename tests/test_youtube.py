"""YouTube: connect a channel, review a run clip, post it as a Short through a fake Google API."""
import asyncio
import json
import time
from urllib.parse import parse_qs, urlparse

import aiohttp
from aiohttp import web

from clipfarm.control import hash_password
from clipfarm.queue import ClipQueue
from clipfarm.tiktok import api as tt
from clipfarm.tiktok.webapp import build_app
from clipfarm.youtube import api as yt

from test_instagram import make_run

TT = tt.Config("ck", "cs", "https://clipbros.test/callback")
YT = yt.Config("gid", "gsecret", ("https://clipbros.test/callback/youtube",
                                  "https://laptop.clipbros.test/callback/youtube"))


def fake_google(calls, refresh_ok=True):
    async def token(req):
        form = dict(await req.post())
        calls.setdefault("token", []).append(form)
        if form["grant_type"] == "authorization_code":
            return web.json_response({"access_token": "at1", "refresh_token": "rt", "expires_in": 3599})
        if not refresh_ok:
            return web.json_response({"error": "invalid_grant", "error_description": "revoked"}, status=400)
        return web.json_response({"access_token": "at2", "expires_in": 3599})

    async def channels(req):
        calls.setdefault("channel_auth", []).append(req.headers["Authorization"])
        return web.json_response({"items": [{"id": "UC1", "snippet": {
            "title": "ClipBros", "customUrl": "@clipbros", "thumbnails": {"default": {"url": ""}}}}]})

    async def start(req):
        calls["start_query"] = dict(req.query)
        calls["start_headers"] = dict(req.headers)
        calls["meta"] = json.loads(await req.text())
        base = f"http://{req.host}"
        return web.Response(status=200, headers={"Location": f"{base}/upload/session/s1"})

    async def put(req):
        calls["bytes"] = await req.read()
        calls["put_type"] = req.headers.get("Content-Type")
        calls["puts"] = calls.get("puts", 0) + 1
        return web.json_response({"id": "vid123", "kind": "youtube#video"})

    app = web.Application()
    app.add_routes([web.post("/token", token), web.get("/youtube/v3/channels", channels),
                    web.post("/upload/youtube/v3/videos", start), web.put("/upload/session/s1", put)])
    return app


async def serve(app):
    r = web.AppRunner(app)
    await r.setup()
    s = web.TCPSite(r, "127.0.0.1", 0)
    await s.start()
    return r, f"http://127.0.0.1:{s._server.sockets[0].getsockname()[1]}"


def point_at(monkeypatch, gbase):
    monkeypatch.setattr(yt, "API", gbase)
    monkeypatch.setattr(yt, "TOKEN_URL", gbase + "/token")


def test_connect_review_and_post_a_short(tmp_path, monkeypatch):
    calls = {}
    rid, cid, run_dir = make_run(tmp_path)

    async def run():
        g, gbase = await serve(fake_google(calls))
        point_at(monkeypatch, gbase)
        app = build_app(TT, tmp_path / "q.db", tmp_path / "tiktok_token.json",
                        password_hash=hash_password("pw", 1000), allow_posting=True,
                        control_dir=tmp_path / "control", yt_cfg=YT)
        r, base = await serve(app)
        clip = f"{base}/runs/{rid}/clip/{cid}/youtube"
        out = {}
        async with aiohttp.ClientSession(cookie_jar=aiohttp.CookieJar(unsafe=True)) as anon:
            out["anon_review"] = (await anon.get(clip, allow_redirects=False)).status
        async with aiohttp.ClientSession(cookie_jar=aiohttp.CookieJar(unsafe=True)) as c:
            await c.post(base + "/signin", data={"password": "pw"})
            out["before"] = await (await c.get(base + "/youtube")).text()
            login = await c.get(base + "/youtube/login", allow_redirects=False)
            q = parse_qs(urlparse(login.headers["Location"]).query)
            out["auth"], out["q"] = login.headers["Location"].split("?")[0], q
            out["bad_state"] = await (await c.get(f"{base}/callback/youtube?code=abc&state=nope")).text()
            await c.get(f"{base}/callback/youtube?code=abc&state={q['state'][0]}")
            out["account"] = await (await c.get(base + "/youtube")).text()
            out["clips"] = await (await c.get(base + "/clips")).text()
            out["review"] = await (await c.get(clip)).text()
            out["no_consent"] = await (await c.post(clip + "/post", data={"title": "x"})).text()
            out["bad_privacy"] = await (await c.post(clip + "/post", data={"consent": "on", "privacy": "x"})).text()
            out["posted"] = await (await c.post(clip + "/post", data={
                "title": 'Nick: "DUDE DUDE DUDE"', "description": "d", "privacy": "unlisted",
                "consent": "on"})).text()
            out["again"] = await (await c.post(clip + "/post", data={"consent": "on", "privacy": "public"})).text()
            out["clips_after"] = await (await c.get(base + "/clips")).text()
        await r.cleanup()
        await g.cleanup()
        return out

    out = asyncio.run(run())
    q = out["q"]
    assert out["anon_review"] == 302 and "Connect YouTube" in out["before"]
    assert out["auth"] == "https://accounts.google.com/o/oauth2/v2/auth"
    assert q["access_type"] == ["offline"] and q["prompt"] == ["consent"]
    assert "youtube.upload" in q["scope"][0] and q["redirect_uri"] == ["https://clipbros.test/callback/youtube"]
    assert "Invalid login state" in out["bad_state"]
    code = calls["token"][0]
    assert code["code"] == "abc" and code["client_secret"] == "gsecret"
    assert code["redirect_uri"] == "https://clipbros.test/callback/youtube"
    assert "ClipBros" in out["account"] and "@clipbros" in out["account"]
    assert f"/runs/{rid}/clip/{cid}/youtube'>Post to YouTube" in out["clips"]
    assert "Nick: &quot;DUDE DUDE DUDE&quot; #Shorts" in out["review"] and "name='consent'" in out["review"]
    assert "Not posted" in out["no_consent"] and "Pick a visibility" in out["bad_privacy"]
    assert "https://youtube.com/shorts/vid123" in out["posted"]
    assert calls["start_query"]["uploadType"] == "resumable"
    assert calls["start_headers"]["Authorization"] == "Bearer at1"
    assert calls["start_headers"]["X-Upload-Content-Length"] == str(len(b"reel-bytes"))
    assert calls["meta"]["snippet"]["title"] == 'Nick: "DUDE DUDE DUDE" #Shorts'
    assert calls["meta"]["snippet"]["categoryId"] == "20"
    assert calls["meta"]["status"] == {"privacyStatus": "unlisted", "selfDeclaredMadeForKids": False,
                                       "embeddable": True}
    assert calls["bytes"] == b"reel-bytes" and calls["put_type"] == "video/mp4"
    assert "Already on YouTube" in out["again"] and calls["puts"] == 1          # uploaded once
    r = ClipQueue(run_dir / "queue.db").get(cid).receipt
    assert r["posted_to"]["youtube"] == "https://youtube.com/shorts/vid123"
    assert "Post to YouTube" not in out["clips_after"] and "On YouTube" in out["clips_after"]
    tok = json.loads((tmp_path / "youtube_token.json").read_text())
    assert tok["refresh_token"] == "rt"


def test_expired_access_token_is_refreshed_and_saved(tmp_path, monkeypatch):
    calls = {}

    async def run():
        g, gbase = await serve(fake_google(calls))
        point_at(monkeypatch, gbase)
        store = yt.TokenStore(tmp_path / "youtube_token.json")
        store.save(yt.Token({"access_token": "old", "refresh_token": "rt", "expires_at": time.time() - 10}))
        async with aiohttp.ClientSession() as http:
            c = yt.YouTubeClient(YT, http)
            tok = await c.fresh(store.load())
            ch = await c.channel(tok)
        await g.cleanup()
        return tok, ch

    tok, ch = asyncio.run(run())
    assert calls["token"][0] == {"client_id": "gid", "client_secret": "gsecret",
                                 "grant_type": "refresh_token", "refresh_token": "rt"}
    assert tok.access_token == "at2" and tok.refresh_token == "rt"      # Google keeps the old refresh token
    assert calls["channel_auth"] == ["Bearer at2"] and ch["id"] == "UC1"


def test_revoked_login_disconnects(tmp_path, monkeypatch):
    async def run():
        g, gbase = await serve(fake_google({}, refresh_ok=False))
        point_at(monkeypatch, gbase)
        (tmp_path / "youtube_token.json").write_text(json.dumps(
            {"access_token": "old", "refresh_token": "rt", "expires_at": 1}))
        app = build_app(TT, tmp_path / "q.db", tmp_path / "t.json", password_hash=hash_password("pw", 1000),
                        allow_posting=True, control_dir=tmp_path / "control", yt_cfg=YT)
        r, base = await serve(app)
        async with aiohttp.ClientSession(cookie_jar=aiohttp.CookieJar(unsafe=True)) as c:
            await c.post(base + "/signin", data={"password": "pw"})
            text = await (await c.get(base + "/youtube")).text()
        await r.cleanup()
        await g.cleanup()
        return text

    assert "Connect YouTube" in asyncio.run(run())
    assert not (tmp_path / "youtube_token.json").exists()


def test_without_setup_the_page_says_what_is_missing(tmp_path):
    async def run():
        app = build_app(TT, tmp_path / "q.db", tmp_path / "t.json", password_hash=hash_password("pw", 1000),
                        allow_posting=True, control_dir=tmp_path / "control")
        r, base = await serve(app)
        async with aiohttp.ClientSession(cookie_jar=aiohttp.CookieJar(unsafe=True)) as c:
            await c.post(base + "/signin", data={"password": "pw"})
            text = await (await c.get(base + "/youtube")).text()
        await r.cleanup()
        return text

    assert "YOUTUBE_CLIENT_ID" in asyncio.run(run())


def test_posting_off_means_no_youtube_pages(tmp_path):
    app = build_app(TT, tmp_path / "q.db", tmp_path / "t.json", control_dir=tmp_path / "control", yt_cfg=YT)
    paths = {r.resource.canonical for r in app.router.routes() if r.resource}
    assert not any("youtube" in p for p in paths)


def test_config_and_redirects(monkeypatch):
    monkeypatch.setenv("YOUTUBE_CLIENT_ID", "a")
    monkeypatch.setenv("YOUTUBE_CLIENT_SECRET", "s")
    monkeypatch.setenv("YOUTUBE_REDIRECT_URIS", " https://a.test/cb , https://b.test/cb,")
    assert yt.Config.from_env().redirect_uris == ("https://a.test/cb", "https://b.test/cb")
    monkeypatch.setenv("YOUTUBE_REDIRECT_URIS", "")
    assert yt.Config.from_env() is None
    assert YT.redirect_for("laptop.clipbros.test:443") == YT.redirect_uris[1]
    assert YT.redirect_for("evil.test") == YT.redirect_uris[0]


def test_shorts_title():
    assert yt.shorts_title("Big   <win>") == "Big win #Shorts"
    assert yt.shorts_title("already #shorts") == "already #shorts"
    long = yt.shorts_title("x" * 300)
    assert len(long) == 100 and long.endswith(" #Shorts")


def test_api_errors_are_readable():
    try:
        yt._check({"error": {"code": 403, "message": "quota exceeded",
                             "errors": [{"reason": "quotaExceeded"}]}}, 403)
    except yt.YouTubeError as ex:
        assert "quota exceeded" in str(ex) and "quotaExceeded" in str(ex)
    try:
        yt._check({"error": "invalid_grant", "error_description": "Token has been revoked."}, 400)
    except yt.YouTubeError as ex:
        assert str(ex) == "invalid_grant: Token has been revoked."


def test_dropped_upload_asks_youtube_before_failing(tmp_path, monkeypatch):
    """The connection breaks after YouTube got the file: use the finished video, don't fail
    (a retry would post the Short twice). If YouTube doesn't have it all, fail cleanly."""
    video = tmp_path / "v.mp4"
    video.write_bytes(b"reel")
    calls = {"full_puts": 0}

    async def start(req):
        return web.Response(headers={"Location": f"http://{req.host}/upload/session/s1"})

    async def put(req):
        if req.headers.get("Content-Range", "").startswith("bytes */"):   # status check
            if calls["have_it"]:
                return web.json_response({"id": "vid9"})
            return web.Response(status=308)
        calls["full_puts"] += 1
        await req.read()
        await asyncio.sleep(1)                     # the answer never makes it back in time
        return web.json_response({"id": "vid9"})

    async def run(have_it):
        calls["have_it"] = have_it
        app = web.Application()
        app.add_routes([web.post("/upload/youtube/v3/videos", start), web.put("/upload/session/s1", put)])
        g, gbase = await serve(app)
        point_at(monkeypatch, gbase)
        try:
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=0.3)) as s:
                c = yt.YouTubeClient(YT, s)
                tok = yt.Token({"access_token": "at", "expires_in": 3600})
                try:
                    return await c.upload(tok, video, "t", "d")
                except yt.YouTubeError as ex:
                    return f"error: {ex}"
        finally:
            await g.cleanup()

    assert asyncio.run(run(True)) == "vid9"
    assert asyncio.run(run(False)).startswith("error: Upload interrupted")
    assert calls["full_puts"] == 2                 # one upload each time, never a second one
