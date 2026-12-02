"""YouTube pages of the web app: connect a channel, review a clip, post it as a Short.

Same flow as TikTok and Instagram: every Short is checked on a review screen and posted with
an explicit click. The app uploads the file itself (resumable upload), so unlike Instagram no
public media link is needed. The refresh token stays on the server in data/youtube_token.json.
"""
from __future__ import annotations

import asyncio
import html
import os
import secrets
from urllib.parse import urlparse

from aiohttp import web

from ..posting import back_to
from ..safety import held_why

from .api import PRIVACY, Config, Token, TokenStore, YouTubeClient, YouTubeError, authorize_url, short_url, shorts_title

e = html.escape
DEFAULT_DESCRIPTION = "Clip from {channel}'s stream.\n#Shorts #gaming #streamer #clips"


def default_title(clip) -> str:
    hook = str((clip.receipt or {}).get("hook") or "").strip()
    return shorts_title(hook or f"{clip.channel} clip")


def default_description(clip) -> str:
    return (os.getenv("YOUTUBE_DEFAULT_DESCRIPTION") or DEFAULT_DESCRIPTION).replace(
        "{channel}", clip.channel).replace("\\n", "\n")[:5000]


class YouTubePages:
    def __init__(self, cfg: Config | None, store: TokenStore, runs, page, http_getter):
        self.cfg, self.store, self.runs, self.page = cfg, store, runs, page
        self.http = http_getter                 # the app's aiohttp session (made at startup)
        self.states: dict[str, str] = {}       # OAuth state -> the redirect_uri the login used
        self.locks: dict[tuple, asyncio.Lock] = {}

    @property
    def redirect_paths(self) -> list[str]:
        if not self.cfg:
            return ["/callback/youtube"]
        return list(dict.fromkeys(urlparse(u).path for u in self.cfg.redirect_uris))

    def redirect_for(self, request: web.Request) -> str:
        return self.cfg.redirect_for(request.headers.get("X-Forwarded-Host") or request.host)

    def client(self) -> YouTubeClient:
        return YouTubeClient(self.cfg, self.http())

    async def token(self) -> Token | None:
        """The stored token, refreshed when needed. None (and cleared) when Google revoked it."""
        t = self.store.load()
        if not t:
            return None
        try:
            fresh = await self.client().fresh(t)
        except YouTubeError:
            self.store.clear()
            return None
        if fresh is not t:
            self.store.save(fresh)
        return fresh

    def not_set_up(self) -> web.Response:
        return self.page("YouTube", (
            "<div class='card'><p>YouTube is not set up yet. Put <code>YOUTUBE_CLIENT_ID</code>, "
            "<code>YOUTUBE_CLIENT_SECRET</code> and <code>YOUTUBE_REDIRECT_URIS</code> in <code>.env</code> "
            "and restart the app (see README, 'Post to YouTube Shorts').</p></div>"))

    # -- account --------------------------------------------------------------------
    async def index(self, request: web.Request) -> web.Response:
        if not self.cfg:
            return self.not_set_up()
        tok = await self.token()
        if not tok:
            return self.page("YouTube", "<div class='card'><p>Connect your YouTube channel to post "
                             "reels as Shorts.</p><a class='btn' href='/youtube/login'>Connect YouTube</a></div>")
        try:
            ch = await self.client().channel(tok)
        except YouTubeError as ex:
            return self.page("YouTube", f"<p class='err'>{e(str(ex))}</p>"
                             "<a class='btn' href='/youtube/login'>Connect again</a>")
        return self.page("YouTube", (
            f"<div class='card row'><img class='av' src='{e(ch['thumbnail'])}' alt=''>"
            f"<div><b>{e(ch['title'])}</b> <span class='mut'>{e(ch['handle'])}</span><br>"
            "<span class='mut'>YouTube connected</span></div>"
            "<form method='post' action='/youtube/logout' style='margin-left:auto'>"
            "<button class='ghost'>Disconnect</button></form></div>"
            "<p>Post Shorts from <a href='/clips'>Clips</a>.</p>"))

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
            return self.page("Login cancelled", f"<p class='err'>YouTube login was not completed: {e(q['error'])}</p>")
        if q.get("state", "") not in self.states:
            return self.page("Login failed", "<p class='err'>Invalid login state. Start again from "
                             "<a href='/youtube'>YouTube</a>.</p>")
        redirect = self.states.pop(q["state"])
        try:
            self.store.save(await self.client().exchange_code(q.get("code", ""), redirect))
        except YouTubeError as ex:
            return self.page("Login failed", f"<p class='err'>{e(str(ex))}</p>")
        raise web.HTTPFound("/youtube")

    async def account(self) -> dict:
        """Who is connected, for the Connections page."""
        if not self.cfg:
            return {"set_up": False}
        tok = await self.token()
        if not tok:
            return {"set_up": True, "connected": False}
        try:
            ch = await self.client().channel(tok)
        except YouTubeError as ex:
            return {"set_up": True, "connected": True, "error": str(ex)}
        return {"set_up": True, "connected": True, "name": ch.get("title", ""),
                "avatar": ch.get("thumbnail", ""), "detail": ch.get("handle", "")}

    async def logout(self, request: web.Request) -> web.Response:
        self.store.clear()
        raise web.HTTPFound(back_to(await request.post(), "/youtube"))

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
            raise web.HTTPFound("/youtube/login")
        try:
            ch = await self.client().channel(tok)
        except YouTubeError as ex:
            return self.page("Review", f"<p class='err'>Could not load your YouTube channel: {e(str(ex))}</p>")
        base = f"/runs/{rid}/clip/{c.id}"
        done = (c.receipt.get("posted_to") or {}).get("youtube")
        held = (f"<p class='err'>Held ({e(held_why(c.receipt))}): watch the whole clip before posting.</p>"
                if c.status == "held" else "")
        again = f"<p class='err'>Already posted to YouTube: {e(done)}</p>" if done else ""
        opts = "".join(f"<option value='{p}'{' selected' if p == 'public' else ''}>{p.title()}</option>"
                       for p in PRIVACY)
        body = f"""
<div class='card row'><div>Posting as <b>{e(ch['title'])}</b> on YouTube (Short)</div></div>
{held}{again}<video controls playsinline src='{base}.mp4'></video>
<form id='f' class='card' method='post' action='{base}/youtube/post'>
 <label>Title<input type='text' name='title' maxlength='100' value='{e(default_title(c))}'></label>
 <label>Description<textarea name='description' rows='4' maxlength='5000'>{e(default_description(c))}</textarea></label>
 <label>Visibility<select name='privacy'>{opts}</select></label>
 <p class='mut'>Until Google audits the app, YouTube makes every API upload private, whatever you pick here.</p>
 <label class='opt'><input type='checkbox' id='consent' name='consent' required> I have reviewed this video and want to post it to my YouTube channel.</label>
 <button id='go' disabled>Post to YouTube</button></form>
<script>const c=document.getElementById('consent'),g=document.getElementById('go');
c.addEventListener('change',()=>{{g.disabled=!c.checked;}});
document.getElementById('f').addEventListener('submit',()=>{{g.disabled=true;g.textContent='Uploading...';}});</script>"""
        return self.page(f"YouTube: clip {c.id}", body)

    async def post(self, request: web.Request) -> web.Response:
        if not self.cfg:
            return self.not_set_up()
        rid, c, path = self._clip(request)
        tok = await self.token()
        if not tok:
            raise web.HTTPFound("/youtube/login")
        form = await request.post()
        back = f"<a href='/runs/{rid}/clip/{c.id}/youtube'>Back</a>"
        if "consent" not in form:
            return self.page("Not posted", "<p class='err'>Tick the box to confirm you reviewed the clip.</p>")
        privacy = str(form.get("privacy", "public"))
        if privacy not in PRIVACY:
            return self.page("Not posted", f"<p class='err'>Pick a visibility.</p>{back}")
        lock = self.locks.setdefault((rid, c.id), asyncio.Lock())
        async with lock:                         # a double click must not upload twice
            done = (self.runs.clip(rid, c.id).receipt.get("posted_to") or {}).get("youtube")
            if done:
                return self.page("Already posted", f"<p>Already on YouTube: <a href='{e(done)}' target='_blank' "
                                 f"rel='noopener'>{e(done)}</a></p>")
            try:
                vid = await self.client().upload(tok, path, str(form.get("title", "")) or default_title(c),
                                                 str(form.get("description", "")), privacy,
                                                 tags=[c.channel, "shorts", "gaming", "clips"])
            except YouTubeError as ex:
                return self.page("Not posted", f"<p class='err'>{e(str(ex))}</p>{back}")
            url = short_url(vid)
            self.runs.update_receipt(rid, c.id, {"posted_to": {
                **(self.runs.clip(rid, c.id).receipt.get("posted_to") or {}), "youtube": url}})
        return self.page("Posted to YouTube", (
            f"<div class='card'><p>Uploaded: <a href='{e(url)}' target='_blank' rel='noopener'>{e(url)}</a></p>"
            "<p class='mut'>YouTube needs a few minutes to process it. Check its visibility in YouTube "
            "Studio.</p></div><p><a href='/clips'>&larr; Clips</a></p>"))

    async def auto_post(self, rid: str, cid: int, settings: dict | None = None) -> str:
        """Upload a queued clip as a Short without a page (the post queue). Returns its link."""
        if not self.cfg:
            raise YouTubeError("YouTube is not set up in .env.")
        tok = await self.token()
        if not tok:
            raise YouTubeError("YouTube is not connected. Connect it at /youtube.")
        c, path = self.runs.clip(rid, cid), self.runs.clip_file(rid, cid)
        if not c or not path:
            raise YouTubeError("The clip file is gone.")
        privacy = (settings or {}).get("youtube_privacy") or "public"
        async with self.locks.setdefault((rid, cid), asyncio.Lock()):
            done = (self.runs.clip(rid, cid).receipt.get("posted_to") or {}).get("youtube")
            if done:
                return done
            vid = await self.client().upload(tok, path, default_title(c), default_description(c),
                                             privacy if privacy in PRIVACY else "public",
                                             tags=[c.channel, "shorts", "gaming", "clips"])
            url = short_url(vid)
            self.runs.update_receipt(rid, cid, {"posted_to": {
                **(self.runs.clip(rid, cid).receipt.get("posted_to") or {}), "youtube": url}})
        return url

    def routes(self) -> list:
        clip = "/runs/{rid}/clip/{cid:\\d+}/youtube"
        return [
            web.get("/youtube", self.index), web.get("/youtube/login", self.login),
            web.post("/youtube/logout", self.logout),
            *(web.get(p, self.callback) for p in self.redirect_paths),
            web.get(clip, self.review), web.post(clip + "/post", self.post),
        ]
