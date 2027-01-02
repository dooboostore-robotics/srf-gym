"""학습 기록 (log.jsonl) 과 그것으로 만든 report.html 한 장. 밖에서 받는 것도, 경로 · 주소 · 사용자 이름도 없다.
  python -m srf_gym.report <run 폴더>     지금까지의 기록으로 다시 만든다 (체크포인트마다 저절로도 나온다)"""
import base64
import html
import json
import sys
from pathlib import Path

STYLE = """
.viz-root { color-scheme: light; --surface: #ffffff; --ink: #191919; --ink-2: #666666; --grid: #e6e6e6; --series-1: #257de0; --series-2: #f47230;
  background: var(--surface); color: var(--ink); font: 15px/1.5 system-ui, sans-serif; margin: 0 auto; max-width: 1080px; padding: 24px; }
@media (prefers-color-scheme: dark) { .viz-root { color-scheme: dark; --surface: #191919; --ink: #efefef; --ink-2: #9c9c9c; --grid: #333333; --series-1: #338ced; --series-2: #e76624; } }
body { margin: 0; } h1 { font-size: 24px; margin: 0; } h2 { font-size: 18px; margin: 32px 0 8px; } p, .note { color: var(--ink-2); margin: 4px 0; }
.tiles { display: flex; flex-wrap: wrap; gap: 32px; margin: 16px 0; } .tiles b { display: block; font-size: 26px; font-weight: 600; } .tiles span { color: var(--ink-2); }
.grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(320px, 1fr)); gap: 24px; }
figure img { display: block; width: 100%; height: auto; } figure { margin: 0; position: relative; } figcaption { font-size: 14px; } svg { display: block; width: 100%; height: auto; } svg text { fill: var(--ink-2); font-size: 11px; }
table { border-collapse: collapse; font-variant-numeric: tabular-nums; } td, th { padding: 4px 16px 4px 0; text-align: right; border-bottom: 1px solid var(--grid); font-weight: 400; } th { color: var(--ink-2); } td:first-child, th:first-child { text-align: left; }
pre { overflow-x: auto; font-size: 13px; } .scroll { overflow-x: auto; } .pictures { max-height: 640px; overflow-y: auto; grid-template-columns: repeat(auto-fill, minmax(min(460px, 100%), 1fr)); gap: 16px; }
.tip { position: absolute; top: 0; right: 0; font-size: 13px; color: var(--ink); }
"""

SCRIPT = """
for (const svg of document.querySelectorAll('svg[data-points]')) {
  const points = JSON.parse(svg.dataset.points), tip = svg.parentElement.querySelector('.tip'), line = svg.querySelector('.cross');
  svg.addEventListener('pointermove', e => {
    const x = (e.clientX - svg.getBoundingClientRect().left) / svg.getBoundingClientRect().width * 340;
    const p = points.reduce((a, b) => Math.abs(b[0] - x) < Math.abs(a[0] - x) ? b : a);
    line.setAttribute('x1', p[0]); line.setAttribute('x2', p[0]); line.style.visibility = 'visible'; tip.textContent = p[1] + ' 번째: ' + p[2];
  });
  svg.addEventListener('pointerleave', () => { line.style.visibility = 'hidden'; tip.textContent = ''; });
}
"""


# 정책이 끝 값만 오가는지: 과제가 무엇을 고르든 늘 보인다. 출력은 ±1 이 한계인 단위
HEALTH = {"Policy/mean_std": "흔들기 std", "action/size": "출력 크기 |a| 평균", "action/edge": "끝 값의 몫 (|a| > 0.95)", "action/change": "한 걸음의 명령 변화 (범위의 반 = 1)"}


def number(value):
    return f"{value:,.0f}" if abs(value) >= 1000 else "0" if abs(value) < 5e-4 else f"{value:.3g}"


def chart(tag, points, name=None):
    """iteration 에 따른 값 하나 (선 하나라 범례가 없다)."""
    tag = name or tag
    left, right, top, bottom, width, height = 44, 8, 8, 20, 340, 150
    steps, values = zip(*points)
    low, high = min(values), max(values)
    if high == low:
        low, high = low - 1, high + 1
    x = lambda s: left + (s - steps[0]) / max(steps[-1] - steps[0], 1) * (width - left - right)
    y = lambda v: top + (high - v) / (high - low) * (height - top - bottom)
    line = " ".join(f"{x(s):.1f},{y(v):.1f}" for s, v in points)
    grid = "".join(f'<line x1="{left}" x2="{width - right}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="var(--grid)"/><text x="{left - 6}" y="{y(v) + 4:.1f}" text-anchor="end">{number(v)}</text>' for v in (low, (low + high) / 2, high))
    data = html.escape(json.dumps([[round(x(s), 1), s, number(v)] for s, v in points]))
    dot = f'<circle cx="{x(steps[0]):.1f}" cy="{y(values[0]):.1f}" r="4" fill="var(--series-1)"/>' if len(points) == 1 else ""
    return (f'<figure><figcaption>{html.escape(tag)}</figcaption><div class="tip"></div><svg viewBox="0 0 {width} {height}" role="img" aria-label="{html.escape(tag)}: {number(values[0])} → {number(values[-1])}" data-points="{data}">{grid}'
            f'<line class="cross" y1="{top}" y2="{height - bottom}" stroke="var(--ink-2)" style="visibility:hidden"/><polyline points="{line}" fill="none" stroke="var(--series-1)" stroke-width="2" stroke-linejoin="round"/>{dot}'
            f'<text x="{left}" y="{height - 4}">{steps[0]}</text><text x="{width - right}" y="{height - 4}" text-anchor="end">{steps[-1]}</text></svg></figure>')


def table(rows):
    """rows: 첫 줄이 이름줄."""
    head, *body = [[number(c) if isinstance(c, (int, float)) else html.escape(str(c)) for c in row] for row in rows]
    return '<div class="scroll"><table><tr>' + "".join(f"<th>{c}</th>" for c in head) + "</tr>" + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in body) + "</table></div>"


def pictures(folder, most=200):
    """배우는 동안의 그림 (pictures.py) 을 처음부터 끝까지 고르게 most 장. 보고서 한 장만 옮겨도 보이게 그 안에 넣는다."""
    every = sorted(folder.glob("*.jpg"))
    if not every:
        return ""
    shown = every if len(every) <= most else [every[round(k * (len(every) - 1) / (most - 1))] for k in range(most)]
    out = ""
    for path in shown:
        iteration, seconds = map(int, path.stem.split("_"))
        name = f"{iteration} 번째 · {seconds // 60}분 {seconds % 60:02d}초"
        out += f'<figure><figcaption>{name}</figcaption><img alt="{name}" src="data:image/jpeg;base64,{base64.b64encode(path.read_bytes()).decode()}"></figure>'
    rest = f" 여기는 고르게 {len(shown)} 장, 모두는 이 run 의 pictures/ 에" if len(every) > len(shown) else ""
    return f"<h2>배우는 동안</h2><p>그때 배우던 세상 넷 · {len(every)} 장.{rest}</p><div class='grid pictures' tabindex='0' role='region' aria-label='배우는 동안의 그림'>{out}</div>"


def log_line(iteration, tag, value):
    """log.jsonl 의 한 줄."""
    return json.dumps({"iteration": int(iteration), "tag": tag, "value": float(value)}) + "\n"


class Report:
    def __init__(self, run):
        self.run = Path(run)

    def series(self):
        out = {}
        for line in (self.run / "log.jsonl").read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            out.setdefault(row["tag"], {})[row["iteration"]] = row["value"]
        return {tag: sorted(points.items()) for tag, points in out.items()}

    def write(self, title, tiles, main_tags, tables, figures, settings):
        """tiles: [(값, 뜻)] · tables: [(제목, 줄들)] · figures: [(제목, HTML)] · settings: 설정 글."""
        (self.run / "report.json").write_text(json.dumps([title, tiles, main_tags, tables, figures, settings], ensure_ascii=False), encoding="utf-8")  # 다시 만들 때 쓴다
        series = self.series()
        main = [t for t in main_tags if t in series and t not in HEALTH]
        parts = [f"<h1>{html.escape(title)}</h1><div class='tiles'>" + "".join(f"<div><b>{html.escape(str(v))}</b><span>{html.escape(k)}</span></div>" for v, k in tiles) + "</div>"]
        parts += [f"<h2>{html.escape(name)}</h2>{table(rows)}" for name, rows in tables]
        parts += [f"<h2>{html.escape(name)}</h2>{body}" for name, body in figures]
        parts.append(pictures(self.run / "pictures"))
        parts.append("<h2>학습 곡선</h2><p>가로는 iteration</p><div class='grid'>" + "".join(chart(t, series[t]) for t in main) + "</div>")
        parts.append("<h2>행동이 끝 값에 붙었나</h2><p>std · 크기 · 끝 값의 몫이 같이 커지면 새 움직임을 시험하지 못한다: 멈추고 고친다</p><div class='grid'>" + "".join(chart(t, series[t], name) for t, name in HEALTH.items() if t in series) + "</div>")
        parts.append("<details><summary>나머지 기록</summary><div class='grid'>" + "".join(chart(t, p) for t, p in sorted(series.items()) if t not in main and t not in HEALTH) + "</div></details>")
        every = max(len(series[main[0]]) // 20, 1) if main else 1
        if main:
            lookup = [dict(series[t]) for t in main]
            parts.append("<details><summary>표로 보기</summary>" + table([["iteration", *main]] + [[str(s)] + [d.get(s, "") for d in lookup] for s, _ in series[main[0]][::every]]) + "</details>")
        parts.append(f"<details><summary>설정</summary><pre>{html.escape(settings)}</pre></details>")
        path = self.run / "report.html"
        path.write_text(f"<!doctype html><html lang='ko'><meta charset='utf-8'><meta name='viewport' content='width=device-width'><title>{html.escape(title)}</title><style>{STYLE}</style><body><main class='viz-root'>{''.join(parts)}</main><script>{SCRIPT}</script></body></html>", encoding="utf-8")
        return path


def main():
    run = Path(sys.argv[1])
    if not (run / "report.json").is_file():
        sys.exit(f"{run.name}/report.json 이 없다: 첫 체크포인트 앞이거나, 이것을 적기 전에 배운 옛 run 이다")
    print(Report(run).write(*json.loads((run / "report.json").read_text(encoding="utf-8"))))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main()
