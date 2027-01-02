"""배운 기록들을 한 화면에서 견준다. 배우는 동안에는 저절로 이어 그린다.
  python -m srf_gym.board <runs 폴더> [--port 6006]
runs 폴더 대신 run 하나나, 과제가 여럿 든 폴더도 된다. 읽기만 하고, 이 컴퓨터에서만 열린다 (127.0.0.1)."""
import argparse
import contextlib
import json
import re
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from .report import BY_TIME, Report

PAGE = Path(__file__).parents[2] / "artifacts" / "board-web"  # src/board-front 을 빌드한 것 (커밋되어 있다: 볼 때는 node 가 없어도 된다)
KINDS = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8"}
SEEN = {"pictures": ("jpg", "image/jpeg"), "videos": ("mp4", "video/mp4")}
QUIET = 300  # s: 이만큼 아무것도 안 적히면 배우는 중이 아니다 (채점하는 동안은 잠잠하다)


class Board:
    def __init__(self, folder):
        self.folder = Path(folder).resolve()

    def runs(self):
        """{이름: 폴더} 새것부터. 화면이 부르는 이름은 여기 있는 것만 받는다."""
        every = [log.parent for log in self.folder.rglob("log.jsonl")]
        return {str(run.relative_to(self.folder)) if run != self.folder else run.name: run for run in sorted(every, key=lambda run: run.name, reverse=True)}

    def overview(self):
        return [self.one(name, run) for name, run in self.runs().items()]

    def one(self, name, run):
        log = run / "log.jsonl"
        size, quiet = log.stat().st_size, time.time() - log.stat().st_mtime
        with open(log, "rb") as file:
            file.seek(max(size - 4000, 0))
            rows = [json.loads(line) for line in file.read().split(b"\n")[:-1] if line.startswith(b"{") and line.endswith(b"}")]
        last = max((row["iteration"] for row in rows if not row["tag"].endswith(BY_TIME)), default=0)
        plan = Report(run).plan()
        state = "done" if plan["wanted"] and last >= plan["wanted"] - 1 else "learning" if quiet < QUIET else "stopped"
        changed = max(path.stat().st_mtime for path in (run, *(run / name for name in ("measures.json", "scores.jsonl", "report.json", *SEEN))) if path.exists())
        return {"name": name, "size": size, "changed": changed, "last": last, "state": state, **plan}

    def log(self, run, after):
        """after 바이트부터 다 적힌 줄까지."""
        with open(run / "log.jsonl", "rb") as file:
            file.seek(after)
            text = file.read()
        text = text[: text.rfind(b"\n") + 1]
        series = {}
        for line in text.splitlines():
            row = json.loads(line)
            if row["tag"].endswith(BY_TIME):
                continue
            series.setdefault(row["tag"], []).append((row["iteration"], row["value"]))
        return {"at": after + len(text), "series": series}

    def detail(self, run):
        found = Report(run).detail()
        if "lang" not in found:  # 글을 적기 전에 배운 run: 같은 과제의 다른 run 의 것으로
            beside = next((said for other in sorted(run.parent.iterdir(), reverse=True) if "lang" in (said := Report(other).detail())), {})
            found = {**{key: beside[key] for key in ("main", "headline", "measures", "lang") if key in beside}, **found}
        return {**found, **{kind: sorted(path.name for path in (run / kind).glob(f"*.{end}")) for kind, (end, _) in SEEN.items()}}


def handler(board):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.headers.get("Host", "").rsplit(":", 1)[0] not in ("127.0.0.1", "localhost"):
                return self.send_error(403)  # 다른 사이트가 이름을 돌려 이 컴퓨터의 것을 읽지 못하게
            url = urlsplit(self.path)
            asked = {key: values[0] for key, values in parse_qs(url.query).items()}
            file = PAGE / (url.path.strip("/") or "index.html")
            if file.parent == PAGE and file.suffix in KINDS and file.is_file():
                return self.answer(file.read_bytes(), KINDS[file.suffix])
            if url.path == "/api/runs":
                return self.answer({"folder": board.folder.name, "task": board.folder.parent.name, "runs": board.overview()})
            run = board.runs().get(asked.get("run", ""))
            if run is None:
                return self.send_error(404)
            if url.path == "/api/log":
                after = asked.get("after", "0")
                return self.answer(board.log(run, int(after) if after.isdecimal() else 0))
            if url.path == "/api/run":
                return self.answer(board.detail(run))
            kind, name = url.path.strip("/"), asked.get("name", "")
            if kind in SEEN and re.fullmatch(rf"\d+_\d+\.{SEEN[kind][0]}", name) and (run / kind / name).is_file():
                return self.answer((run / kind / name).read_bytes(), SEEN[kind][1])
            self.send_error(404)

        def answer(self, body, kind="application/json"):
            body = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
            part = re.fullmatch(r"bytes=(\d+)-(\d*)", self.headers.get("Range", ""))  # 영상은 브라우저가 조각으로 달라고 한다: 그래야 아무 데나 돌려 볼 수 있다
            first, last, size = int(part[1]) if part else 0, min(int(part[2] or len(body)) if part else len(body), len(body) - 1), len(body)
            part = part and first <= last
            self.send_response(206 if part else 200)
            if part:
                body = body[first : last + 1]
                self.send_header("Content-Range", f"bytes {first}-{last}/{size}")
            for name, value in (("Accept-Ranges", "bytes"), ("Content-Type", kind), ("Content-Length", str(len(body))), ("Cache-Control", "no-store"), ("X-Content-Type-Options", "nosniff"),
                                ("Content-Security-Policy", "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'")):
                self.send_header(name, value)
            self.end_headers()
            with contextlib.suppress(ConnectionError):  # 다른 영상을 골라 받다가 끊었다
                self.wfile.write(body)

        def log_message(self, *_):
            pass
    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--port", type=int, default=6006)
    args = parser.parse_args()
    if not args.folder.is_dir():
        parser.error(f"그런 폴더가 없다: {args.folder}")
    board = Board(args.folder)
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler(board)) as server:
        print(f"run {len(board.runs())} 개: http://127.0.0.1:{server.server_port}   (끄기 Ctrl+C)", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
