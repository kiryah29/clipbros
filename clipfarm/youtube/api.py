"""Thin async client for Google OAuth 2.0 and YouTube Data API v3 uploads (Shorts).

  1. https://accounts.google.com/o/oauth2/v2/auth  access_type=offline  -> code (+ state, checked)
  2. POST https://oauth2.googleapis.com/token  grant_type=authorization_code
                                              -> access token (1 h) + refresh token (kept)
     POST .../token  grant_type=refresh_token  -> a fresh access token, whenever it runs out
  3. GET  /youtube/v3/channels?part=snippet&mine=true                -> the linked channel
  4. POST /upload/youtube/v3/videos?uploadType=resumable  (metadata) -> upload URL (Location)
     PUT  <upload URL>  (the mp4 bytes)                              -> the video resource

A vertical video of 3 minutes or less is a Short; "#Shorts" in the title helps YouTube file it.
videos.insert costs a lot of quota (the default project quota is 10,000 units a day), and
projects that Google has not audited can only upload private videos.
"""
from __future__ import annotations

import asyncio
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlencode, urlparse

import aiohttp

AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
TOKEN_URL = "https://oauth2.googleapis.com/token"
API = "https://www.googleapis.com"
# upload: post videos. readonly: show which channel is linked.
SCOPES = "https://www.googleapis.com/auth/youtube.upload https://www.googleapis.com/auth/youtube.readonly"
GAMING = "20"                    # YouTube video category "Gaming"
PRIVACY = ("public", "unlisted", "private")


class YouTubeError(RuntimeError):
    pass


@dataclass
class Config:
    client_id: str
    client_secret: str
    redirect_uris: tuple[str, ...]          # the first one is the default

    @classmethod
    def from_env(cls) -> "Config | None":
        """None when YouTube is not set up (the app still runs, the page says what's missing)."""
        cid, secret = os.getenv("YOUTUBE_CLIENT_ID", ""), os.getenv("YOUTUBE_CLIENT_SECRET", "")
        uris = tuple(u.strip() for u in os.getenv("YOUTUBE_REDIRECT_URIS", "").split(",") if u.strip())
        if not (cid and secret and uris):
            return None
        return cls(cid, secret, uris)

    def redirect_for(self, host: str) -> str:
        """The listed redirect URI whose host is `host`, else the first. Never a value from the request."""
        host = host.split(",")[0].strip().lower().rsplit(":", 1)[0] if host else ""
        return next((u for u in self.redirect_uris if urlparse(u).hostname == host), self.redirect_uris[0])


def authorize_url(cfg: Config, state: str, redirect_uri: str) -> str:
    # offline + consent: Google returns a refresh token every time, so a reconnect always works
    return AUTH_URL + "?" + urlencode({
        "client_id": cfg.client_id, "redirect_uri": redirect_uri, "response_type": "code",
        "scope": SCOPES, "state": state, "access_type": "offline", "prompt": "consent",
        "include_granted_scopes": "true"})


def _check(body: dict, status: int = 200) -> dict:
    err = body.get("error")
    if isinstance(err, dict):                                   # Data API style
        reasons = ", ".join(x.get("reason", "") for x in err.get("errors", []) if x.get("reason"))
        raise YouTubeError(f"{err.get('message', 'error')} (HTTP {err.get('code', status)}"
                           + (f", {reasons})" if reasons else ")"))
    if err:                                                     # OAuth endpoint style
        raise YouTubeError(f"{err}: {body.get('error_description', '')}".rstrip(": "))
    if status >= 400:
        raise YouTubeError(f"HTTP {status}: {str(body)[:200]}")
    return body


class Token:
    def __init__(self, data: dict):
        self.access_token = data["access_token"]
        self.refresh_token = data.get("refresh_token", "")
        self.expires_at = float(data.get("expires_at") or time.time() + float(data.get("expires_in") or 3600))

    @property
    def expired(self) -> bool:
        return time.time() >= self.expires_at - 60

    def to_dict(self) -> dict:
        return {"access_token": self.access_token, "refresh_token": self.refresh_token,
                "expires_at": self.expires_at}


class TokenStore:
    def __init__(self, path: Path):
        self.path = path

    def load(self) -> Token | None:
        try:
            return Token(json.loads(self.path.read_text()))
        except (OSError, ValueError, KeyError):
            return None

    def save(self, tok: Token) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(tok.to_dict()))
        try:
            os.chmod(self.path, 0o600)           # the refresh token is a long-lived secret
        except OSError:
            pass

    def clear(self) -> None:
        self.path.unlink(missing_ok=True)


def short_url(video_id: str) -> str:
    return f"https://youtube.com/shorts/{video_id}"


def shorts_title(text: str) -> str:
    """YouTube titles: at most 100 characters, no < or >. Ends with #Shorts."""
    text = " ".join(text.replace("<", "").replace(">", "").split())
    tag = "#Shorts"
    if tag.lower() in text.lower():
        return text[:100]
    return f"{text[:100 - len(tag) - 1].rstrip()} {tag}".strip()


class YouTubeClient:
    def __init__(self, cfg: Config, http: aiohttp.ClientSession):
        self.cfg, self.http = cfg, http

    async def _json(self, resp: aiohttp.ClientResponse) -> dict:
        try:
            body = await resp.json(content_type=None)
        except ValueError:
            raise YouTubeError(f"HTTP {resp.status}: {(await resp.text())[:200]}")
        return _check(body if isinstance(body, dict) else {"data": body}, resp.status)

    async def _token(self, form: dict) -> dict:
        form = {"client_id": self.cfg.client_id, "client_secret": self.cfg.client_secret, **form}
        async with self.http.post(TOKEN_URL, data=form) as r:
            return await self._json(r)

    async def exchange_code(self, code: str, redirect_uri: str) -> Token:
        """redirect_uri must be the one the login was started with, or Google rejects the code."""
        body = await self._token({"grant_type": "authorization_code", "code": code,
                                  "redirect_uri": redirect_uri})
        if not body.get("refresh_token"):
            raise YouTubeError("Google sent no refresh token. Remove ClipBros under "
                               "myaccount.google.com/permissions and connect again.")
        return Token(body)

    async def fresh(self, tok: Token) -> Token:
        """tok, or a new access token from the refresh token when it has run out."""
        if not tok.expired:
            return tok
        body = await self._token({"grant_type": "refresh_token", "refresh_token": tok.refresh_token})
        return Token({**body, "refresh_token": body.get("refresh_token") or tok.refresh_token})

    def _auth(self, tok: Token) -> dict:
        return {"Authorization": f"Bearer {tok.access_token}"}

    async def channel(self, tok: Token) -> dict:
        async with self.http.get(f"{API}/youtube/v3/channels", params={"part": "snippet", "mine": "true"},
                                 headers=self._auth(tok)) as r:
            items = (await self._json(r)).get("items") or []
        if not items:
            raise YouTubeError("This Google account has no YouTube channel. Create one at "
                               "youtube.com (or pick the right brand account when connecting).")
        sn = items[0].get("snippet", {})
        thumb = ((sn.get("thumbnails") or {}).get("default") or {}).get("url", "")
        return {"id": items[0].get("id", ""), "title": sn.get("title", ""),
                "handle": sn.get("customUrl", ""), "thumbnail": thumb}

    async def upload(self, tok: Token, path: Path, title: str, description: str,
                     privacy: str = "public", tags: list[str] | None = None) -> str:
        """Upload an mp4 as a Short. Returns the video id."""
        if privacy not in PRIVACY:
            raise YouTubeError(f"privacy must be one of {', '.join(PRIVACY)}")
        meta = {"snippet": {"title": shorts_title(title), "description": description[:5000],
                            "categoryId": GAMING, "tags": (tags or [])[:30]},
                "status": {"privacyStatus": privacy, "selfDeclaredMadeForKids": False,
                           "embeddable": True}}
        size = path.stat().st_size
        headers = {**self._auth(tok), "Content-Type": "application/json; charset=UTF-8",
                   "X-Upload-Content-Type": "video/mp4", "X-Upload-Content-Length": str(size)}
        params = {"uploadType": "resumable", "part": "snippet,status", "notifySubscribers": "true"}
        async with self.http.post(f"{API}/upload/youtube/v3/videos", params=params,
                                  data=json.dumps(meta), headers=headers) as r:
            if r.status >= 400:
                await self._json(r)
            session_url = r.headers.get("Location", "")
        if not session_url:
            raise YouTubeError("YouTube did not return an upload URL")
        try:
            with path.open("rb") as f:
                async with self.http.put(session_url, data=f, headers={
                        **self._auth(tok), "Content-Type": "video/mp4"}) as r:
                    video = await self._json(r)
        except (aiohttp.ClientError, asyncio.TimeoutError) as ex:
            # the connection broke, maybe after YouTube got the whole file: ask before failing,
            # or a retry uploads the same Short twice
            video = await self.upload_result(tok, session_url, size)
            if video is None:
                raise YouTubeError(f"Upload interrupted ({ex.__class__.__name__}); nothing was posted.")
        if not video.get("id"):
            raise YouTubeError(f"Upload finished without a video id: {str(video)[:200]}")
        return str(video["id"])

    async def upload_result(self, tok: Token, session_url: str, size: int) -> dict | None:
        """The video resource of a resumable upload that finished, or None if YouTube does not
        have the whole file (HTTP 308 = incomplete; Google's "check the upload status" call)."""
        try:
            async with self.http.put(session_url, data=b"", headers={
                    **self._auth(tok), "Content-Range": f"bytes */{size}"}) as r:
                if r.status in (200, 201):
                    return await self._json(r)
        except (aiohttp.ClientError, asyncio.TimeoutError, YouTubeError):
            pass
        return None
