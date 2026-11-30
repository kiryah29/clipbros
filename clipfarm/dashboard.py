"""/dashboard: the signed-in home page. One tile per part of the app, each with an icon and the
few numbers worth knowing at a glance; click a tile to open that page."""
from __future__ import annotations

import html
import time
from typing import Callable

from aiohttp import web

from .posting import LABELS, PLATFORMS, PostQueue, when

e = html.escape

# simple line icons (24x24, drawn with currentColor so they follow the theme)
_P = "fill='none' stroke='currentColor' stroke-width='1.8' stroke-linecap='round' stroke-linejoin='round'"
ICONS = {
    "control": f"<path {_P} d='M5 21v-7M5 10V3M12 21v-9M12 8V3M19 21v-5M19 12V3M2 14h6M9 8h6M16 16h6'/>",
    "review": f"<path {_P} d='M2 12s3.5-7 10-7 10 7 10 7-3.5 7-10 7S2 12 2 12z'/><circle {_P} cx='12' cy='12' r='3'/>",
    "posts": f"<path {_P} d='M22 2 11 13M22 2l-7 20-4-9-9-4 20-7z'/>",
    "connections": f"<path {_P} d='M10 13a5 5 0 0 0 7.5.5l3-3a5 5 0 0 0-7-7l-1.7 1.7'/>"
                   f"<path {_P} d='M14 11a5 5 0 0 0-7.5-.5l-3 3a5 5 0 0 0 7 7l1.7-1.7'/>",
    "clips": f"<rect {_P} x='2' y='4' width='20' height='16' rx='2'/><path {_P} d='m10 9 5 3-5 3z'/>",
    "hooklab": f"<path {_P} d='M9 3h6M10 3v6L4.5 18.5A1.7 1.7 0 0 0 6 21h12a1.7 1.7 0 0 0 1.5-2.5L14 9V3M7 15h10'/>",
}

CSS = """<style>
.tiles{display:grid;grid-template-columns:repeat(auto-fill,minmax(220px,1fr));gap:12px;margin:12px 0}
a.tile{display:block;text-decoration:none;color:var(--fg);background:var(--card);border:1px solid var(--line);
border-radius:14px;padding:16px;transition:border-color .15s,transform .15s}
a.tile:hover,a.tile:focus-visible{border-color:var(--acc);transform:translateY(-2px)}
.tile .ic{width:40px;height:40px;border-radius:10px;display:grid;place-items:center;
background:color-mix(in srgb,var(--acc) 15%,transparent);color:var(--acc)}
.tile .ic svg{width:22px;height:22px}
.tile h3{margin:12px 0 2px;font-size:1.05rem}.tile .big{font-size:1.9rem;font-weight:700;line-height:1.15}
.tile .mut{font-size:.88rem}.tile .alert{color:#FF6B6B;font-size:.88rem;font-weight:600}
</style>"""


class DashboardPage:
    def __init__(self, runs, page, posts, queue: PostQueue | None = None,
                 connected: dict[str, Callable[[], bool]] | None = None, picks=None):
        self.runs, self.page, self.posts, self.queue = runs, page, posts, queue
        self.connected, self.picks = connected or {}, picks

    @staticmethod
    def _tile(href: str, icon: str, title: str, big: str, lines: list[str], alert: str = "") -> str:
        body = "".join(f"<div class='mut'>{ln}</div>" for ln in lines if ln)
        warn = f"<div class='alert'>{alert}</div>" if alert else ""
        return (f"<a class='tile' href='{href}'><div class='ic'><svg viewBox='0 0 24 24' aria-hidden='true'>"
                f"{ICONS[icon]}</svg></div><h3>{title}</h3><div class='big'>{big}</div>{body}{warn}</a>")

    def tiles(self, now: float | None = None) -> str:
        now = now or time.time()
        runs = list(self.runs.runs.values())
        running = sum(r["status"] == "running" for r in runs)
        waiting = sum(r["status"] == "waiting" for r in runs)
        clips = [c for _, c in self.posts._all_clips()]
        count = lambda s: sum(c.status == s for c in clips)   # noqa: E731
        out = []

        out.append(self._tile(
            "/control", "control", "Control", str(running),
            [f"run{'s' if running != 1 else ''} going" + (f" &middot; {waiting} waiting" if waiting else ""),
             f"{len(runs)} run{'s' if len(runs) != 1 else ''} kept"]))

        crafted, held = count("crafted"), count("held")
        out.append(self._tile(
            "/control/posts?status=crafted", "review", "To review", str(crafted),
            ["clips waiting for approve or reject"], f"{held} held by the nudity check" if held else ""))

        if self.queue:
            q = self.queue
            waiting_posts = q.waiting()
            failed = sum(st["state"] == "failed" for it in q.items.values() for st in it["platforms"].values())
            nxt = (f"next {e(when(waiting_posts[0]['slot_at'], now))}" if waiting_posts and waiting_posts[0]["slot_at"]
                   else "nothing waiting")
            out.append(self._tile(
                "/control/posts", "posts", "Posts", str(len(waiting_posts)),
                ["in the queue &middot; " + nxt, f"{count('posted')} posted"
                 + (" &middot; <b>paused</b>" if q.settings["paused"] else "")],
                f"{failed} failed post{'s' if failed != 1 else ''}" if failed else ""))

            con = {p: bool(self.connected.get(p, lambda: False)()) for p in PLATFORMS}
            off_auto = [LABELS[p] for p in PLATFORMS if q.settings["auto"].get(p) and not con[p]]
            out.append(self._tile(
                "/control/connections", "connections", "Connections", f"{sum(con.values())}/{len(PLATFORMS)}",
                [" &middot; ".join(f"{LABELS[p]} {'&check;' if con[p] else '&times;'}" for p in PLATFORMS)],
                f"Auto on but not connected: {', '.join(off_auto)}" if off_auto else ""))

        out.append(self._tile(
            "/clips", "clips", "Clips", str(len(clips)),
            [f"{count('approved')} approved &middot; {count('rejected')} rejected"]))

        reviewed = self.picks.summary()["reviewed"] if self.picks else 0
        out.append(self._tile("/hooklab", "hooklab", "Hook lab", str(reviewed), ["hooks compared so far"]))
        return "<div class='tiles'>" + "".join(out) + "</div>"

    async def index(self, request: web.Request) -> web.Response:
        hour = time.localtime().tm_hour
        hi = "Good morning" if 5 <= hour < 12 else "Good afternoon" if hour < 18 else "Good evening"
        return self.page("Dashboard", CSS + f"<h2>{hi}</h2><p class='mut'>Click a tile to open it.</p>" + self.tiles())

    def routes(self) -> list:
        return [web.get("/dashboard", self.index)]
