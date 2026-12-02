"""Post queue: every approved clip is queued and posted to the socials on its own.

Approving a clip (on /clips or /control/posts) puts it in the queue. The first clip goes out
at the next check; every next one waits until `gap_hours` (default 4) after the last post,
so the accounts never post in bursts. A background task (`Poster.tick`, every 30 s) posts a
due clip to each platform whose auto switch is on; platforms with auto off show "post by hand"
and keep their review page. Where a clip went is kept per platform, both in the queue and in
the clip's receipt (`posted_to`), so a clip posted by hand is never posted twice.

The queue lives in data/post_queue.json, next to data/control/.
"""
from __future__ import annotations

import asyncio
import html
import json
import logging
import os
import time
from pathlib import Path
from typing import Awaitable, Callable

from aiohttp import web

from .safety import held_why

log = logging.getLogger(__name__)
e = html.escape

PLATFORMS = ("instagram", "tiktok", "youtube")
LABELS = {"instagram": "Instagram", "tiktok": "TikTok", "youtube": "YouTube"}
REVIEW = {"instagram": "instagram", "tiktok": "tiktok", "youtube": "youtube"}   # review page suffix
CONNECT = {"instagram": "/instagram", "tiktok": "/tiktok", "youtube": "/youtube"}
TIKTOK_PRIVACY = {"PUBLIC_TO_EVERYONE": "Everyone", "MUTUAL_FOLLOW_FRIENDS": "Friends",
                  "FOLLOWER_OF_CREATOR": "Followers", "SELF_ONLY": "Only me"}
YOUTUBE_PRIVACY = ("public", "unlisted", "private")
DEFAULTS = {
    "gap_hours": 4.0,
    "paused": False,
    "auto": {"instagram": True, "tiktok": False, "youtube": True},
    "tiktok_privacy": "",          # TikTok's rules: no default, the owner picks it once
    "tiktok_comments": False, "tiktok_duet": False, "tiktok_stitch": False,
    "youtube_privacy": "public",
}
MAX_TRIES = 3
RETRY_S = 20 * 60
TICK_S = 30
STATUSES = ("crafted", "held", "approved", "posted", "rejected", "failed")
TAB_LABELS = {"": "All", "crafted": "To review", "held": "Held", "approved": "Approved",
              "posted": "Posted", "rejected": "Rejected", "failed": "Failed"}

# name -> async fn(rid, cid, settings) -> url (or id) of the post; raises on failure
PostFn = Callable[[str, int, dict], Awaitable[str]]


def back_to(form, default: str) -> str:
    """Where a Disconnect button sends you after: back to Connections, or the platform's page."""
    nxt = str(form.get("next", "")) if form else ""
    return nxt if nxt == "/control/connections" else default


def _key(rid: str, cid: int) -> str:
    return f"{rid}/{cid}"


class PostQueue:
    """Approved clips waiting for (or done with) their automatic posts, plus the settings."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.settings: dict = json.loads(json.dumps(DEFAULTS))
        self.items: dict[str, dict] = {}
        self.last_post_at: float | None = None
        self._load()

    # -- storage --------------------------------------------------------------------
    def _load(self) -> None:
        try:
            data = json.loads(self.path.read_text())
        except (OSError, ValueError):
            return
        s = data.get("settings") or {}
        self.settings.update({k: v for k, v in s.items() if k in DEFAULTS and k != "auto"})
        self.settings["auto"].update({k: bool(v) for k, v in (s.get("auto") or {}).items() if k in PLATFORMS})
        self.items = {k: v for k, v in (data.get("items") or {}).items() if isinstance(v, dict)}
        self.last_post_at = data.get("last_post_at")
        for it in self.items.values():   # the app stopped mid-upload: it may have gone out, check by hand
            for st in it["platforms"].values():
                if st["state"] == "posting":
                    st.update(state="failed", tries=MAX_TRIES,
                              error="The app stopped during this upload. Check the account, then retry if it isn't there.")
        self.save()

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"settings": self.settings, "items": self.items,
                                   "last_post_at": self.last_post_at}, indent=1))
        os.replace(tmp, self.path)

    # -- queue ----------------------------------------------------------------------
    @property
    def gap_s(self) -> float:
        return float(self.settings["gap_hours"]) * 3600

    def get(self, rid: str, cid: int) -> dict | None:
        return self.items.get(_key(rid, cid))

    def add(self, rid: str, cid: int, channel: str = "", hook: str = "", posted_to: dict | None = None,
            now: float | None = None) -> dict:
        """Queue an approved clip. Approving it again keeps its place."""
        now = now or time.time()
        it = self.items.get(_key(rid, cid))
        if it is None:
            it = {"rid": rid, "cid": cid, "channel": channel, "hook": hook, "approved_at": now,
                  "order": now, "slot_at": None, "started_at": None,
                  "platforms": {p: {"state": "queued", "url": "", "error": "", "tries": 0, "next_try": 0}
                                for p in PLATFORMS}}
            self.items[_key(rid, cid)] = it
        for p, url in (posted_to or {}).items():      # already posted by hand
            if p in it["platforms"] and url:
                it["platforms"][p].update(state="posted", url=str(url), error="")
        self.reflow(now)
        self.save()
        return it

    def remove(self, rid: str, cid: int, now: float | None = None) -> bool:
        """Take a clip out of the queue. Only before anything of it went out."""
        it = self.get(rid, cid)
        if not it or any(st["state"] in ("posted", "posting") for st in it["platforms"].values()):
            return False
        del self.items[_key(rid, cid)]
        self.reflow(now)
        self.save()
        return True

    def post_now(self, rid: str, cid: int, now: float | None = None) -> None:
        """Move a waiting clip to the front and post it at the next check, gap or not."""
        now = now or time.time()
        it = self.get(rid, cid)
        if not it or it["started_at"]:
            return
        first = min((i["order"] for i in self.waiting()), default=now)
        it["order"], it["force"] = first - 1, True
        self.reflow(now)
        self.save()

    def retry(self, rid: str, cid: int, platform: str) -> None:
        it = self.get(rid, cid)
        st = it and it["platforms"].get(platform)
        if st and st["state"] == "failed" and it["started_at"]:
            st.update(state="queued", tries=0, next_try=0, error="", force=True)   # also when auto is off
            self.save()

    def waiting(self) -> list[dict]:
        """Clips not started yet that have something to post automatically, in posting order."""
        return sorted((i for i in self.items.values() if not i["started_at"]
                       and any(st["state"] == "queued" for st in i["platforms"].values())),
                      key=lambda i: i["order"])

    def reflow(self, now: float | None = None) -> None:
        """Set each waiting clip's state per platform (auto on/off) and its posting time."""
        now = now or time.time()
        auto = self.settings["auto"]
        for it in self.items.values():
            if it["started_at"]:
                continue
            for p, st in it["platforms"].items():
                if st["state"] in ("queued", "manual"):
                    st["state"] = "queued" if auto.get(p) and self.ready(p) else "manual"
        t = now if self.last_post_at is None else max(now, self.last_post_at + self.gap_s)
        for it in self.items.values():
            if not it["started_at"]:
                it["slot_at"] = None
        for it in self.waiting():
            it["slot_at"] = now if it.get("force") else t
            t = max(t, it["slot_at"]) + self.gap_s

    def ready(self, platform: str) -> bool:
        """Settings complete enough to post there without a person (TikTok needs a privacy pick)."""
        return platform != "tiktok" or self.settings["tiktok_privacy"] in TIKTOK_PRIVACY

    def update_settings(self, form: dict) -> None:
        try:
            gap = float(str(form.get("gap_hours", self.settings["gap_hours"])).replace(",", "."))
        except ValueError:
            gap = self.settings["gap_hours"]
        s = self.settings
        s["gap_hours"] = min(24.0, max(0.5, gap))
        s["paused"] = "paused" in form
        s["auto"] = {p: f"auto_{p}" in form for p in PLATFORMS}
        priv = str(form.get("tiktok_privacy", ""))
        s["tiktok_privacy"] = priv if priv in TIKTOK_PRIVACY else ""
        for k in ("tiktok_comments", "tiktok_duet", "tiktok_stitch"):
            s[k] = k in form
        yp = str(form.get("youtube_privacy", "public"))
        s["youtube_privacy"] = yp if yp in YOUTUBE_PRIVACY else "public"
        self.reflow()
        self.save()

    def keeps_run(self, rid: str) -> bool:
        """A run folder must stay while one of its clips still has an automatic post to do."""
        return any(i["rid"] == rid and any(st["state"] in ("queued", "posting", "failed")
                                            for st in i["platforms"].values())
                   for i in self.items.values())


class Poster:
    """Posts due clips. tick() is called every TICK_S seconds from the web app."""

    def __init__(self, queue: PostQueue, runs, posters: dict[str, PostFn]):
        self.queue, self.runs, self.posters = queue, runs, posters
        self.lock = asyncio.Lock()

    async def tick(self, now: float | None = None) -> None:
        async with self.lock:
            await self._tick(now or time.time())

    async def _tick(self, now: float) -> None:
        q = self.queue
        if q.settings["paused"]:
            return
        q.reflow(now)
        # 1. retries of earlier failures (they don't wait for the gap: the slot was already used)
        for it in sorted(q.items.values(), key=lambda i: i["order"]):
            if not it["started_at"]:
                continue
            due = [p for p, st in it["platforms"].items() if st["state"] in ("failed", "queued")
                   and st["tries"] < MAX_TRIES and st["next_try"] <= now and q.ready(p)
                   and (q.settings["auto"].get(p) or st.get("force"))]
            if due:
                await self._post(it, due, now)
                return
        # 2. the next clip whose time has come
        nxt = next(iter(q.waiting()), None)
        if nxt and nxt["slot_at"] is not None and nxt["slot_at"] <= now:
            nxt["started_at"] = q.last_post_at = now
            nxt.pop("force", None)
            await self._post(nxt, [p for p, st in nxt["platforms"].items() if st["state"] == "queued"], now)

    async def _post(self, it: dict, platforms: list[str], now: float) -> None:
        q = self.queue
        clip = self.runs.clip(it["rid"], it["cid"])
        posted_to = (clip.receipt.get("posted_to") or {}) if clip else {}
        for p in platforms:
            st = it["platforms"][p]
            if posted_to.get(p):                       # someone posted it by hand meanwhile
                st.update(state="posted", url=str(posted_to[p]), error="")
                continue
            fn = self.posters.get(p)
            if not clip or not self.runs.clip_file(it["rid"], it["cid"]) or not fn:
                st.update(state="failed", tries=MAX_TRIES,
                          error="The clip file is gone." if fn else f"{LABELS[p]} posting is not set up.")
                continue
            st.update(state="posting", error="")
            st.pop("force", None)
            q.save()
            try:
                url = await fn(it["rid"], it["cid"], dict(q.settings))
            except Exception as ex:   # noqa: BLE001  any platform error ends up on the page
                log.warning("auto post %s %s/%s failed: %s", p, it["rid"], it["cid"], ex)
                st["tries"] += 1
                st.update(state="failed", error=str(ex)[:400], next_try=time.time() + RETRY_S)
            else:
                st.update(state="posted", url=str(url), error="", at=time.time())
                self.runs.set_status(it["rid"], it["cid"], "posted")
            q.save()

    async def loop(self) -> None:
        while True:
            try:
                await self.tick()
            except Exception:   # noqa: BLE001  never let one bad tick stop posting
                log.exception("post queue tick failed")
            await asyncio.sleep(TICK_S)


# --------------------------------------------------------------------------- page
def when(ts: float | None, now: float | None = None) -> str:
    if not ts:
        return ""
    now = now or time.time()
    left = ts - now
    clock = time.strftime("%a %d %b %H:%M", time.localtime(ts))
    if left <= 60:
        return "next check (within a minute)"
    h, m = divmod(int(left // 60), 60)
    return f"{clock} (in {f'{h} h ' if h else ''}{m} min)"


CSS = """<style>
.tabs{display:flex;gap:6px;flex-wrap:wrap;margin:8px 0}.tabs a{padding:6px 12px;border:1px solid var(--line);
border-radius:999px;text-decoration:none;color:var(--fg);font-size:.9rem}.tabs a.on{background:var(--acc);color:var(--on-acc);border-color:var(--acc)}
.chips{display:flex;gap:6px;flex-wrap:wrap;margin:6px 0}.chip{font-size:.8rem;padding:3px 9px;border-radius:999px;
border:1px solid var(--line);white-space:nowrap;text-decoration:none;color:var(--fg)}
.chip.posted{border-color:var(--acc);color:var(--acc)}.chip.failed{border-color:#FF6B6B;color:#FF6B6B}
.chip.posting,.chip.queued{border-style:dashed}.chip.off{opacity:.5}
.badge{font:600 .75rem Inter,sans-serif;text-transform:uppercase;letter-spacing:.06em;padding:2px 8px;border-radius:6px;border:1px solid var(--line)}
.clip{display:grid;grid-template-columns:120px 1fr;gap:12px;align-items:start}
.clip video{width:120px;max-height:213px;aspect-ratio:9/16;object-fit:cover}
.clip form{display:inline}.small{padding:6px 10px;font-size:.85rem}
@media(max-width:480px){.clip{grid-template-columns:90px 1fr}.clip video{width:90px}}
</style>"""


LOGIN = {"instagram": "/instagram/login", "tiktok": "/login", "youtube": "/youtube/login"}
LOGOUT = {"instagram": "/instagram/logout", "tiktok": "/logout", "youtube": "/youtube/logout"}
ENV = {"instagram": "INSTAGRAM_APP_ID", "tiktok": "TIKTOK_CLIENT_KEY", "youtube": "YOUTUBE_CLIENT_ID"}


class ConnectionsPage:
    """/control/connections: which account is connected per platform, with Connect / Disconnect."""

    def __init__(self, page, accounts: dict[str, Callable[[], Awaitable[dict]]], queue: PostQueue | None = None):
        self.page, self.accounts, self.queue = page, accounts, queue

    async def _card(self, p: str) -> str:
        fn = self.accounts.get(p)
        try:
            a = await fn() if fn else {"set_up": False}
        except Exception as ex:   # noqa: BLE001  one platform failing must not break the page
            a = {"set_up": True, "connected": True, "error": str(ex)}
        name = LABELS[p]
        auto = bool(self.queue and self.queue.settings["auto"].get(p))
        auto_txt = (" &middot; auto posting <b>on</b>" if auto else " &middot; auto posting off") if self.queue else ""
        if not a.get("set_up"):
            return (f"<div class='card'><b>{name}</b> <span class='badge'>not set up</span><br>"
                    f"<span class='mut'>Add the {name} keys ({ENV[p]} and the rest, see the README) to .env and restart.</span></div>")
        if not a.get("connected"):
            warn = ("<br><span class='err'>Auto posting is on, so queued clips will fail on "
                    f"{name} until you connect.</span>" if auto else "")
            return (f"<div class='card row'><div><b>{name}</b> <span class='badge'>not connected</span>"
                    f"<br><span class='mut'>Nothing is posted here.{auto_txt}</span>{warn}</div>"
                    f"<a class='btn' style='margin-left:auto' href='{LOGIN[p]}'>Connect</a></div>")
        av = f"<img class='av' src='{e(a['avatar'])}' alt=''>" if a.get("avatar") else ""
        who = (f"<b>{e(a.get('name', ''))}</b>" + (f" <span class='mut'>{e(a['detail'])}</span>" if a.get("detail") else "")
               if a.get("name") else "")
        err = (f"<br><span class='err'>Connected, but {name} answered: {e(a['error'][:200])}. "
               "Disconnect and connect again if this stays.</span>" if a.get("error") else "")
        return (f"<div class='card row'>{av}<div><b>{name}</b> <span class='badge'>connected</span><br>{who}"
                f"<br><span class='mut'>{auto_txt.lstrip(' &middot;')}</span>{err}</div>"
                f"<form method='post' action='{LOGOUT[p]}' style='margin-left:auto' "
                f"onsubmit=\"return confirm('Disconnect {name}? Auto posting to {name} stops until you connect again.')\">"
                "<input type='hidden' name='next' value='/control/connections'>"
                "<button class='ghost'>Disconnect</button></form></div>")

    async def index(self, request: web.Request) -> web.Response:
        cards = await asyncio.gather(*(self._card(p) for p in PLATFORMS))
        body = (CSS + "<p><a href='/dashboard'>&larr; Dashboard</a> &middot; <a href='/control/posts'>Posts</a></p>"
                "<h2>Connections</h2><p class='mut'>The accounts ClipBros posts to. Disconnect removes the "
                "login from this app; to take away access completely, also remove ClipBros in the "
                "platform's own settings (connected apps).</p>" + "".join(cards))
        return self.page("Connections", body)

    def routes(self) -> list:
        return [web.get("/control/connections", self.index)]


class PostsPages:
    """/control/posts: the post queue, where each clip went, and every clip by status."""

    def __init__(self, runs, page, queue: PostQueue | None = None, poster: Poster | None = None,
                 connected: dict[str, Callable[[], bool]] | None = None):
        self.runs, self.page, self.queue, self.poster = runs, page, queue, poster
        self.connected = connected or {}

    # -- hooks from the approve/reject buttons --------------------------------------
    def approved(self, rid: str, cid: int) -> None:
        if not self.queue:
            return
        c = self.runs.clip(rid, cid)
        if c:
            self.queue.add(rid, cid, c.channel, str(c.receipt.get("hook") or ""),
                           c.receipt.get("posted_to") or {})

    def rejected(self, rid: str, cid: int) -> None:
        if self.queue:
            self.queue.remove(rid, cid)

    # -- html -----------------------------------------------------------------------
    def _all_clips(self) -> list[tuple[dict, object]]:
        out = []
        for r in sorted(self.runs.runs.values(), key=lambda r: r["created"], reverse=True):
            out += [(r, c) for c in self.runs.clips(r["id"]) if c.reel_path or c.status == "failed"]
        return out

    def _chips(self, rid: str, c) -> str:
        """Where the clip is posted: one chip per platform."""
        posted_to = c.receipt.get("posted_to") or {}
        it = self.queue.get(rid, c.id) if self.queue else None
        base = f"/runs/{rid}/clip/{c.id}"
        out = []
        for p in PLATFORMS:
            st = (it or {}).get("platforms", {}).get(p, {})
            url = posted_to.get(p) or st.get("url", "")
            name = LABELS[p]
            if url or st.get("state") == "posted":
                link = url if str(url).startswith("https://") else ""
                out.append(f"<a class='chip posted' href='{e(link)}' target='_blank' rel='noopener'>{name} &check;</a>"
                           if link else f"<span class='chip posted'>{name} &check;</span>")
            elif not it:
                out.append(f"<span class='chip off'>{name}: not posted</span>")
            elif st["state"] == "queued":
                out.append(f"<span class='chip queued'>{name}: in queue</span>")
            elif st["state"] == "posting":
                out.append(f"<span class='chip posting'>{name}: posting&hellip;</span>")
            elif st["state"] == "failed":
                retry = (f"<form method='post' action='/control/posts/{rid}/{c.id}/retry/{p}'>"
                         f"<button class='ghost small'>Retry {name}</button></form>")
                left = (f" &middot; auto retry {when(st['next_try'])}"
                        if st["tries"] < MAX_TRIES and self.queue.settings["auto"].get(p) else "")
                out.append(f"<span class='chip failed' title='{e(st['error'])}'>{name}: failed</span>{retry}"
                           f"<br><span class='mut err'>{e(st['error'][:200])}{left}</span>")
            else:   # manual
                out.append(f"<a class='chip' href='{base}/{REVIEW[p]}'>{name}: post by hand &rarr;</a>")
        return "<div class='chips'>" + "".join(out) + "</div>"

    def _queue_html(self, now: float) -> str:
        if not self.queue:
            return ("<div class='card'><p class='mut'>Posting is off (CONTROL_ALLOW_POSTING is not 1), so "
                    "approved clips are not queued.</p></div>")
        q, s = self.queue, self.queue.settings
        modes = " &middot; ".join(
            f"{LABELS[p]} <b>{'auto' if s['auto'][p] and q.ready(p) else 'by hand'}</b>"
            + ("" if self.connected.get(p, lambda: True)() else
               " <a href='/control/connections' class='err'>(not connected)</a>")
            for p in PLATFORMS)
        paused = "<p class='err'><b>Paused:</b> nothing is posted until you turn it back on.</p>" if s["paused"] else ""
        tt_note = ("<p class='err'>TikTok auto is on, but pick who can view the posts first.</p>"
                   if s["auto"]["tiktok"] and not q.ready("tiktok") else "")
        waiting = q.waiting()
        rows = []
        for i, it in enumerate(waiting):
            vid = f"/runs/{it['rid']}/clip/{it['cid']}.mp4"
            to = ", ".join(LABELS[p] for p, st in it["platforms"].items() if st["state"] == "queued")
            now_btn = ("" if i == 0 and it["slot_at"] <= now + 60 else
                       f"<form method='post' action='/control/posts/{it['rid']}/{it['cid']}/now'>"
                       "<button class='small'>Post now</button></form>")
            rows.append(
                f"<div class='card clip'><video controls playsinline preload='none' src='{vid}'></video><div>"
                f"<b>{i + 1}. {e(it['channel'])}</b> &middot; clip #{it['cid']}<br>"
                f"<span class='mut'>{e(it['hook'])}</span><br>Posts {e(when(it['slot_at'], now))}"
                f"<br><span class='mut'>to {e(to)}</span>"
                f"<div class='row' style='margin-top:6px'>{now_btn}"
                f"<form method='post' action='/control/posts/{it['rid']}/{it['cid']}/unqueue'>"
                "<button class='ghost small'>Take out of queue</button></form></div></div></div>")
        last = (f"Last post {time.strftime('%a %d %b %H:%M', time.localtime(q.last_post_at))}. "
                if q.last_post_at else "")
        empty = "<p class='mut'>Nothing waiting. Approve a clip below and it lands here.</p>"
        return (f"<div class='card'><p style='margin:0'>One post every <b>{s['gap_hours']:g} h</b> &middot; {modes}</p>"
                f"<p class='mut' style='margin:4px 0 0'>{last}The first approved clip goes out right away, "
                f"each next one {s['gap_hours']:g} h after the last post.</p>{paused}{tt_note}"
                f"{self._settings_html()}</div>" + ("".join(rows) or empty))

    def _settings_html(self) -> str:
        s = self.queue.settings
        chk = lambda on: " checked" if on else ""   # noqa: E731
        autos = "".join(f"<label class='opt'><input type='checkbox' name='auto_{p}'{chk(s['auto'][p])}> "
                        f"Post to {LABELS[p]} automatically</label>" for p in PLATFORMS)
        tt = "<option value=''>Pick who can view TikTok posts</option>" + "".join(
            f"<option value='{k}'{' selected' if s['tiktok_privacy'] == k else ''}>{v}</option>"
            for k, v in TIKTOK_PRIVACY.items())
        yt = "".join(f"<option value='{p}'{' selected' if s['youtube_privacy'] == p else ''}>{p.title()}</option>"
                     for p in YOUTUBE_PRIVACY)
        return f"""<details style='margin-top:8px'><summary>Settings</summary>
<form method='post' action='/control/posts/settings'>
 <label>Hours between posts (0.5-24)<input type='number' name='gap_hours' min='0.5' max='24' step='0.5' value='{s['gap_hours']:g}'></label>
 {autos}
 <label>TikTok: who can view<select name='tiktok_privacy'>{tt}</select></label>
 <p class='mut' style='margin:2px 0'>Until TikTok audits the app only "Only me" works, and the account must be private.</p>
 <label class='opt'><input type='checkbox' name='tiktok_comments'{chk(s['tiktok_comments'])}> TikTok: allow comments</label>
 <label class='opt'><input type='checkbox' name='tiktok_duet'{chk(s['tiktok_duet'])}> TikTok: allow duets</label>
 <label class='opt'><input type='checkbox' name='tiktok_stitch'{chk(s['tiktok_stitch'])}> TikTok: allow stitches</label>
 <label>YouTube visibility<select name='youtube_privacy'>{yt}</select></label>
 <p class='mut' style='margin:2px 0'>Until Google audits the app, every API upload is private anyway.</p>
 <label class='opt'><input type='checkbox' name='paused'{chk(s['paused'])}> Pause all automatic posting</label>
 <p><button>Save</button></p></form></details>"""

    def _clip_row(self, r: dict, c, nxt: str) -> str:
        base = f"/runs/{r['id']}/clip/{c.id}"
        rc = c.receipt
        held = (f"<br><span class='err'>Held: {e(held_why(rc))}</span>"
                if c.status == "held" else "")
        act = []
        if c.status not in ("approved", "posted"):
            act.append(f"<form method='post' action='{base}/approve'><input type='hidden' name='next' value='{e(nxt)}'>"
                       "<button class='small'>Approve</button></form>")
        if c.status not in ("rejected", "posted"):
            act.append(f"<form method='post' action='{base}/reject'><input type='hidden' name='next' value='{e(nxt)}'>"
                       "<button class='ghost small'>Reject</button></form>")
        video = (f"<video controls playsinline preload='none' src='{base}.mp4'></video>" if c.reel_path
                 else "<div class='mut'>no video</div>")
        return (f"<div class='card clip'>{video}<div><b>{e(c.channel)}</b> &middot; #{c.id} &middot; "
                f"score {c.score:.1f} <span class='badge'>{e(TAB_LABELS.get(c.status, c.status))}</span><br>"
                f"<span class='mut'>{e(str(rc.get('hook', '')))}</span>{held}"
                f"{self._chips(r['id'], c) if c.reel_path else ''}"
                f"<div class='row'>{''.join(act)}<a class='btn ghost small' href='{base}.mp4?dl=1'>Download</a></div>"
                "</div></div>")

    async def index(self, request: web.Request) -> web.Response:
        now = time.time()
        tab = request.query.get("status", "")
        tab = tab if tab in STATUSES else ""
        clips = self._all_clips()
        counts = {s: sum(c.status == s for _, c in clips) for s in STATUSES}
        counts[""] = sum(c.status != "rejected" for _, c in clips)   # "All" leaves rejected clips out
        tabs = "".join(
            f"<a class='{'on' if tab == s else ''}' href='/control/posts{f'?status={s}' if s else ''}'>"
            f"{TAB_LABELS[s]} {counts[s]}</a>" for s in ("",) + STATUSES)
        nxt = f"/control/posts{f'?status={tab}' if tab else ''}"
        shown = [(r, c) for r, c in clips if c.status == tab or (not tab and c.status != "rejected")][:150]
        rows = "".join(self._clip_row(r, c, nxt) for r, c in shown) or "<p class='mut'>No clips here.</p>"
        body = (CSS + "<p><a href='/dashboard'>&larr; Dashboard</a> &middot; "
                "<a href='/control/connections'>Connections</a></p><h2>Post queue</h2>"
                + self._queue_html(now) + f"<h2>All clips</h2><div class='tabs'>{tabs}</div>{rows}")
        return self.page("Posts", body)

    def _target(self, request: web.Request) -> tuple[str, int]:
        rid, cid = request.match_info["rid"], int(request.match_info["cid"])
        if rid not in self.runs.runs or not self.queue:
            raise web.HTTPNotFound()
        return rid, cid

    async def settings(self, request: web.Request) -> web.Response:
        if not self.queue:
            raise web.HTTPNotFound()
        self.queue.update_settings(dict(await request.post()))
        raise web.HTTPFound("/control/posts")

    async def action(self, request: web.Request) -> web.Response:
        rid, cid = self._target(request)
        act = request.match_info["action"]
        if act == "now":
            self.queue.post_now(rid, cid)
            if self.poster:   # don't make them wait for the next 30 s check
                asyncio.get_running_loop().create_task(self.poster.tick())
        elif act == "unqueue" and self.queue.remove(rid, cid):
            self.runs.set_status(rid, cid, "crafted")
        raise web.HTTPFound("/control/posts")

    async def retry(self, request: web.Request) -> web.Response:
        rid, cid = self._target(request)
        p = request.match_info["platform"]
        self.queue.retry(rid, cid, p)
        if self.poster:
            asyncio.get_running_loop().create_task(self.poster.tick())
        raise web.HTTPFound("/control/posts")

    def routes(self) -> list:
        item = "/control/posts/{rid}/{cid:\\d+}"
        return [web.get("/control/posts", self.index), web.post("/control/posts/settings", self.settings),
                web.post(item + "/{action:now|unqueue}", self.action),
                web.post(item + "/retry/{platform:instagram|tiktok|youtube}", self.retry)]
