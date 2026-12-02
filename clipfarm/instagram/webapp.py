"""Instagram pages of the web app: connect the account, review a clip, post it as a reel.

Same flow as TikTok: every reel is checked on a review screen and posted with an explicit
click. The app sends the video file straight to Meta (resumable upload), so Meta never has to
download it from this app and nothing is served publicly.
"""
from __future__ import annotations

import asyncio
import html
import os
import secrets
import time
from urllib.parse import urlparse

import aiohttp
from aiohttp import web

from ..posting import back_to
from ..safety import held_why

from .api import Config, InstagramClient, InstagramError, Token, TokenStore, authorize_url

e = html.escape
DEFAULT_CAPTION = "Clip from {channel} #gaming #streamer #clips #reels"


def default_caption(clip) -> str:
    """The clip's hook, then INSTAGRAM_DEFAULT_CAPTION ({channel} is replaced)."""
    tail = (os.getenv("INSTAGRAM_DEFAULT_CAPTION") or DEFAULT_CAPTION).replace("{channel}", clip.channel)
    hook = str((clip.receipt or {}).get("hook") or "").strip()
    return (f"{hook}\n{tail}" if hook else tail)[:2200]


class InstagramPages:
    def __init__(self, cfg: Config | None, store: TokenStore, runs, page, http_getter):
        self.cfg, self.store, self.runs, self.page = cfg, store, runs, page
        self.http = http_getter                 # the app's aiohttp session (made at startup)
        self.states: dict[str, str] = {}       # OAuth state -> the redirect_uri the login used
        self.pending: dict[str, dict] = {}      # container id -> a manual post being published
        self.locks: dict[tuple, asyncio.Lock] = {}   # per clip: one upload/publish at a time
        self.tasks: set[asyncio.Task] = set()
        self.poll_s = 5.0                       # auto_post: seconds between processing checks

    @property
    def redirect_paths(self) -> list[str]:
        if not self.cfg:
            return ["/callback/instagram"]
        return list(dict.fromkeys(urlparse(u).path for u in self.cfg.redirect_uris))

    def redirect_for(self, request: web.Request) -> str:
        return self.cfg.redirect_for(request.headers.get("X-Forwarded-Host") or request.host)

    def client(self) -> InstagramClient:
        return InstagramClient(self.cfg, self.http())

    async def token(self) -> Token | None:
        t = self.store.load()
        if not t:
            return None
        if t.expired or not t.user_id:           # no user_id: a token from the old Instagram Login
            self.store.clear()
            return None
        return t

    def not_set_up(self) -> web.Response:
        return self.page("Instagram", (
            "<div class='card'><p>Instagram is not set up yet. Put <code>INSTAGRAM_APP_ID</code>, "
            "<code>INSTAGRAM_APP_SECRET</code> and <code>INSTAGRAM_REDIRECT_URIS</code> in <code>.env</code> "
            "and restart the app (see README, 'Post to Instagram').</p></div>"))

    # -- account --------------------------------------------------------------------
    async def index(self, request: web.Request) -> web.Response:
        if not self.cfg:
            return self.not_set_up()
        tok = await self.token()
        if not tok:
            return self.page("Instagram", "<div class='card'><p>Connect your Instagram professional "
                             "account (through the Facebook Page it is linked to) to post reels.</p><a class='btn' href='/instagram/login'>Connect "
                             "Instagram</a></div>")
        try:
            me = await self.client().me(tok)
        except InstagramError as ex:
            return self.page("Instagram", f"<p class='err'>{e(str(ex))}</p>"
                             "<a class='btn' href='/instagram/login'>Connect again</a>")
        return self.page("Instagram", (
            f"<div class='card row'><img class='av' src='{e(me.get('profile_picture_url', ''))}' alt=''>"
            f"<div><b>@{e(me.get('username', ''))}</b><br><span class='mut'>Instagram connected"
            f" &middot; login valid until {time.strftime('%d %b %Y', time.localtime(tok.expires_at))}</span></div>"
            "<form method='post' action='/instagram/logout' style='margin-left:auto'>"
            "<button class='ghost'>Disconnect</button></form></div>"
            "<p>Post reels from <a href='/clips'>Clips</a>.</p>"))

    async def login(self, request: web.Request) -> web.Response:
        if not self.cfg:
            return self.not_set_up()
        state, redirect = secrets.token_urlsafe(16), self.redirect_for(request)
        self.states[state] = redirect
        raise web.HTTPFound(authorize_url(self.cfg, state, redirect))

    async def callback(self, request: web.Request) -> web.Response:
        if not self.cfg:
            return self.not_set_up()
        q = request.query
        if q.get("error"):
            return self.page("Login cancelled", "<p class='err'>Instagram login was not completed: "
                             f"{e(q.get('error_description') or q['error'])}</p>")
        if q.get("state", "") not in self.states:
            return self.page("Login failed", "<p class='err'>Invalid login state. Start again from "
                             "<a href='/instagram'>Instagram</a>.</p>")
        redirect = self.states.pop(q["state"])
        try:
            self.store.save(await self.client().exchange_code(q.get("code", ""), redirect))
        except (InstagramError, KeyError) as ex:
            return self.page("Login failed", f"<p class='err'>{e(str(ex))}</p>")
        raise web.HTTPFound("/instagram")

    async def account(self) -> dict:
        """Who is connected, for the Connections page."""
        if not self.cfg:
            return {"set_up": False}
        tok = await self.token()
        if not tok:
            return {"set_up": True, "connected": False}
        try:
            me = await self.client().me(tok)
        except InstagramError as ex:
            return {"set_up": True, "connected": True, "error": str(ex)}
        return {"set_up": True, "connected": True, "name": "@" + me.get("username", ""),
                "avatar": me.get("profile_picture_url", ""),
                "detail": "login valid until " + time.strftime("%d %b %Y", time.localtime(tok.expires_at))}

    async def logout(self, request: web.Request) -> web.Response:
        self.store.clear()
        raise web.HTTPFound(back_to(await request.post(), "/instagram"))

    # -- review and post ------------------------------------------------------------
    def _clip(self, request: web.Request):
        rid, cid = request.match_info["rid"], int(request.match_info["cid"])
        if rid not in self.runs.runs:
            raise web.HTTPNotFound()
        c, p = self.runs.clip(rid, cid), self.runs.clip_file(rid, cid)
        if not c or not p:
            raise web.HTTPNotFound()
        return rid, c, p

    async def review(self, request: web.Request) -> web.Response:
        if not self.cfg:
            return self.not_set_up()
        rid, c, _ = self._clip(request)
        tok = await self.token()
        if not tok:
            raise web.HTTPFound("/instagram/login")
        try:
            me = await self.client().me(tok)
        except InstagramError as ex:
            return self.page("Review", f"<p class='err'>Could not load your Instagram account: {e(str(ex))}</p>")
        base = f"/runs/{rid}/clip/{c.id}"
        done = (c.receipt.get("posted_to") or {}).get("instagram")
        held = (f"<p class='err'>Held ({e(held_why(c.receipt))}): watch the whole clip before posting.</p>"
                if c.status == "held" else "")
        again = f"<p class='err'>Already posted to Instagram: {e(done)}</p>" if done else ""
        body = f"""
<div class='card row'><div>Posting as <b>@{e(me.get('username', ''))}</b> on Instagram (public reel)</div></div>
{held}{again}<video controls playsinline src='{base}.mp4'></video>
<form id='f' class='card' method='post' action='{base}/instagram/post'>
 <label>Caption<textarea name='caption' rows='4' maxlength='2200'>{e(default_caption(c))}</textarea></label>
 <label class='opt'><input type='checkbox' name='share_to_feed' checked> Also show on my profile grid</label>
 <label class='opt'><input type='checkbox' id='consent' name='consent' required> I have reviewed this video and want to post it publicly to my Instagram account.</label>
 <button id='go' disabled>Post to Instagram</button></form>
<script>const c=document.getElementById('consent'),g=document.getElementById('go');
c.addEventListener('change',()=>{{g.disabled=!c.checked;}});</script>"""
        return self.page(f"Instagram: clip {c.id}", body)

    async def post(self, request: web.Request) -> web.Response:
        if not self.cfg:
            return self.not_set_up()
        rid, c, path = self._clip(request)
        tok = await self.token()
        if not tok:
            raise web.HTTPFound("/instagram/login")
        form = await request.post()
        if "consent" not in form:
            return self.page("Not posted", "<p class='err'>Tick the box to confirm you reviewed the clip.</p>")
        ig_id = tok.user_id
        lock = self.locks.setdefault((rid, c.id), asyncio.Lock())
        busy = lock.locked() or any(j["rid"] == rid and j["cid"] == c.id and not j.get("done")
                                    for j in self.pending.values())
        done = (self.runs.clip(rid, c.id).receipt.get("posted_to") or {}).get("instagram")
        if busy or done:                         # a double click must not post twice
            return self.page("Already posting", "<p>This clip is already "
                             f"{'on Instagram: ' + e(done) if done else 'being posted to Instagram'}.</p>"
                             "<p><a href='/clips'>&larr; Clips</a></p>")
        async with lock:
            try:
                container = await self.client().create_reel(
                    tok, ig_id, str(form.get("caption", "")), "share_to_feed" in form)
                await self.client().upload_video(tok, container, path)
            except InstagramError as ex:
                return self.page("Not posted", f"<p class='err'>{e(str(ex))}</p>"
                                 f"<a href='/runs/{rid}/clip/{c.id}/instagram'>Back</a>")
        job = {"rid": rid, "cid": c.id, "status": "IN_PROGRESS", "permalink": "", "error": "",
               "done": False}
        self.pending[container] = job
        # published by the app itself, so closing this page (or never polling) can't stop it
        task = asyncio.get_running_loop().create_task(self._run_job(tok, ig_id, container, job))
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)
        body = f"""<div class='card'><p>Instagram is processing the reel. This takes up to a few minutes.
The app publishes it when it's ready, even if you close this page.</p><p id='s' class='mut'>IN_PROGRESS</p></div>
<script>
async function poll(){{const r=await fetch('/instagram/status/{e(container)}');const j=await r.json();
 const s=document.getElementById('s');
 if(j.permalink){{s.innerHTML="Posted: <a href='"+j.permalink+"' target='_blank' rel='noopener'>"+j.permalink+"</a>";return;}}
 s.textContent=j.status||j.error||'unknown';
 if(!j.error&&!['ERROR','EXPIRED'].includes(j.status))setTimeout(poll,4000);}}poll();
</script>"""
        return self.page("Posting to Instagram", body)

    async def status(self, request: web.Request) -> web.Response:
        job = self.pending.get(request.match_info["container"])
        if not job:
            return web.json_response({"error": "unknown upload"}, status=404)
        if job["error"]:
            return web.json_response({"error": job["error"]})
        if job["permalink"]:
            return web.json_response({"status": "PUBLISHED", "permalink": job["permalink"]})
        return web.json_response({"status": job["status"]})

    async def _run_job(self, tok: Token, ig_id: str, container: str, job: dict) -> None:
        try:
            job["permalink"] = await self._publish_when_ready(tok, ig_id, container, job["rid"],
                                                              job["cid"], job)
        except Exception as ex:   # noqa: BLE001  shown on the page that polls
            job["error"] = str(ex)[:400]
        finally:
            job["done"] = True

    async def _publish_when_ready(self, tok: Token, ig_id: str, container: str, rid: str, cid: int,
                                  job: dict | None = None) -> str:
        """Wait for Meta to process the uploaded container, publish it once, and return the
        reel's link. The media id is recorded the moment it is published, so a failing link
        lookup afterwards can never lead to a second post."""
        deadline = time.time() + 15 * 60
        while True:
            try:
                st = await self.client().container_status(tok, container)
            except (InstagramError, aiohttp.ClientError, asyncio.TimeoutError):
                st = {}                           # a hiccup: keep checking until the deadline
            code = st.get("status_code", "")
            if job is not None and code:
                job["status"] = code
            if code == "FINISHED":
                break
            if code in ("ERROR", "EXPIRED"):
                raise InstagramError(f"Instagram could not process the reel: {st.get('status') or code}")
            if time.time() > deadline:
                raise InstagramError("Instagram took longer than 15 minutes to process the reel.")
            await asyncio.sleep(self.poll_s)
        async with self.locks.setdefault(("publish", rid, cid), asyncio.Lock()):
            done = (self.runs.clip(rid, cid).receipt.get("posted_to") or {}).get("instagram")
            if done:
                return done
            media = await self.client().publish(tok, ig_id, container)
            self.runs.set_posted(rid, cid, "instagram", media)
        try:
            link = await self.client().permalink(tok, media) or media
        except (InstagramError, aiohttp.ClientError, asyncio.TimeoutError):
            return media                         # posted; only the link is missing
        self.runs.set_posted(rid, cid, "instagram", link)
        return link

    async def auto_post(self, rid: str, cid: int, settings: dict | None = None) -> str:
        """Post a queued clip without a page (the post queue). Returns the reel's link."""
        if not self.cfg:
            raise InstagramError("Instagram is not set up in .env.")
        tok = await self.token()
        if not tok:
            raise InstagramError("Instagram is not connected. Connect it at /instagram.")
        c, path = self.runs.clip(rid, cid), self.runs.clip_file(rid, cid)
        if not c or not path:
            raise InstagramError("The clip file is gone.")
        container = await self.client().create_reel(tok, tok.user_id, default_caption(c), True)
        await self.client().upload_video(tok, container, path)
        return await self._publish_when_ready(tok, tok.user_id, container, rid, cid)

    def routes(self) -> list:
        clip = "/runs/{rid}/clip/{cid:\\d+}/instagram"
        return [
            web.get("/instagram", self.index), web.get("/instagram/login", self.login),
            web.post("/instagram/logout", self.logout),
            *(web.get(p, self.callback) for p in self.redirect_paths),
            web.get(clip, self.review), web.post(clip + "/post", self.post),
            web.get("/instagram/status/{container}", self.status),
        ]
