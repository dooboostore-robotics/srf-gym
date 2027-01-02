"""학습 기록 (log.jsonl · scores.jsonl) 과 그것으로 만든 report.html 한 장. 밖에서 받는 것도, 경로 · 주소 · 사용자 이름도 없다.
  python -m srf_gym.report <run 폴더>     지금까지의 기록으로 다시 만든다 (체크포인트마다 저절로도 나온다)"""
import base64
import html
import json
import re
import sys
from pathlib import Path
from typing import NamedTuple

PAGE = Path(__file__).parents[2] / "artifacts" / "report-web" / "report.html"  # src/report-front 을 빌드한 것 (커밋되어 있다: node 가 없어도 된다)
EMPTY = '{"title":"","tiles":[],"sections":[]}'  # 그 안의 window.REPORT: 잰 것이 들어갈 자리
BY_TIME = "/time"  # RSL-RL 이 같은 값을 한 번 더 적는 것: 번호가 iteration 이 아니라 초다


class Measure(NamedTuple):
    """재는 것 하나. 이름과 뜻은 lang 폴더에: "evaluate/<이름>" 과 "evaluate/<이름>.about"."""
    better: int = 0             # 1: 클수록 좋다, -1: 작을수록 좋다, 0: 좋고 나쁨을 말하지 않는다
    unit: str = ""              # "%": 0 – 1 인 값을 백분율로. 글인 단위는 lang 의 "unit/<이름>"
    limit: float | None = None  # 넘으면 안 되는 값: 그래프에 선으로


# 어느 과제나 적히는 기록 (RSL-RL 과 rsl_rl.py). 출력은 ±1 이 한계인 단위
COMMON = {
    "Train/mean_reward": Measure(1), "Train/mean_episode_length": Measure(), "Policy/mean_std": Measure(),
    "action/size": Measure(), "action/edge": Measure(-1, "%"), "action/change": Measure(-1),
    "Perf/total_fps": Measure(), "Perf/collection_time": Measure(0, "s"), "Perf/learning_time": Measure(0, "s"),
    "Loss/value": Measure(), "Loss/surrogate": Measure(), "Loss/entropy": Measure(), "Loss/learning_rate": Measure(),
}


def read(path):
    return path.read_text(encoding="utf-8") if path.is_file() else ""


def section(title, note="", rows=None, curves=(), pictures=(), drawing="", text="", folded=False):
    """보고서의 절 하나. rows: 첫 줄이 이름줄, 칸은 수 · 글 · (글, 작은 설명) · curves: [(이름, [(몇 번째, 값)])] · pictures: [(글, 주소)] · drawing: SVG 를 담은 HTML · folded: 접어 둔다"""
    return {"title": title, **{key: value for key, value in (("note", note), ("rows", rows), ("curves", curves), ("pictures", pictures), ("drawing", drawing), ("text", text), ("folded", folded)) if value}}


def write_page(path, title, tiles, sections, **more):
    """report.html 한 장: 빌드한 화면에 잰 것을 넣는다. 그 한 장만 옮겨도 열린다. more: run 의 모든 기록 (Report.write)"""
    said = json.dumps({"title": title, "tiles": tiles, "sections": sections, **more}, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")  # 글 속의 </script> 가 여기서 끝나지 않게
    before, after = PAGE.read_text(encoding="utf-8").split(EMPTY)
    Path(path).write_text(before.replace("<title>학습 보고서</title>", f"<title>{html.escape(title)}</title>") + said + after, encoding="utf-8")
    return path


def jpeg(data):
    return f"data:image/jpeg;base64,{base64.b64encode(data).decode()}"


def pictures(folder, most=200):
    """배우는 동안의 그림 (pictures.py) 을 처음부터 끝까지 고르게 most 장: [(몇 번째, 켜고 몇 초, 주소)]. 보고서 한 장만 옮겨도 보이게 그 안에 넣는다."""
    every = sorted(folder.glob("*.jpg"))
    shown = every if len(every) <= most else [every[round(k * (len(every) - 1) / (most - 1))] for k in range(most)]
    out = []
    for path in shown:
        iteration, seconds = map(int, path.stem.split("_"))
        out.append((iteration, seconds, jpeg(path.read_bytes())))
    return out


def log_line(iteration, tag, value):
    """log.jsonl 의 한 줄."""
    return json.dumps({"iteration": int(iteration), "tag": tag, "value": float(value)}) + "\n"


class Report:
    """run 폴더에 적는 것. 보드 (board.py) 와 보고서가 같은 것을 읽고 같은 그래프로 그린다.
      measures.json  재는 것들과 그 글   scores.jsonl  채점마다 세상 하나하나의 값   report.json  과제가 그린 그림"""
    def __init__(self, run):
        self.run = Path(run)

    def explain(self, main, headline, measures, lang):
        """배우기 앞에 한 번. main: 먼저 보일 기록 · headline: 맨 위에 보일 것 · lang: {언어: {키: 글}}"""
        (self.run / "measures.json").write_text(json.dumps({"main": main, "headline": headline, "measures": COMMON | measures, "lang": lang}, ensure_ascii=False), encoding="utf-8")

    def score(self, result, groups, iteration=None, baseline=None):
        """채점 하나: 몇 번째까지 배운 정책이거나, 견줄 상대. 평균이 아니라 세상마다의 값을 남긴다: 오차와 퍼진 모양을 그리려면 있어야 한다."""
        who = {"iteration": iteration, "baseline": baseline}
        row = {**who, "groups": {name: mask.nonzero()[:, 0].tolist() for name, mask in groups.items()}, "values": {name: [float(f"{v:.4g}") for v in value.tolist()] for name, value in result.items()}}
        others = [other for other in self.scores() if {key: other[key] for key in who} != who]
        rows = sorted([*others, row], key=lambda one: -1 if one["iteration"] is None else one["iteration"])
        (self.run / "scores.jsonl").write_text("".join(json.dumps(one, ensure_ascii=False) + "\n" for one in rows), encoding="utf-8")

    def carry(self, run):
        """이어 배울 때 앞 run 의 채점을 잇는다. 견줄 상대의 값까지 똑같을 때만: 그래야 같은 세상에서 잰 것이다."""
        before, mine = Report(run).scores(), self.scores()
        if [one for one in before if one["iteration"] is None] == mine:
            (self.run / "scores.jsonl").write_text("".join(json.dumps(one, ensure_ascii=False) + "\n" for one in before), encoding="utf-8")

    def scores(self):
        return [json.loads(line) for line in read(self.run / "scores.jsonl").splitlines()]

    def series(self):
        out = {}
        for line in read(self.run / "log.jsonl").splitlines():
            row = json.loads(line)
            if not row["tag"].endswith(BY_TIME):
                out.setdefault(row["tag"], {})[row["iteration"]] = row["value"]
        return {tag: sorted(points.items()) for tag, points in out.items()}

    def detail(self):
        """자주 바뀌지 않는 것."""
        said = json.loads(read(self.run / "measures.json") or "{}")
        return {**(said if "lang" in said else {}), "scores": self.scores(), "figures": self.figures(), "settings": {path.stem: path.read_text(encoding="utf-8") for path in sorted((self.run / "params").glob("*.yaml"))}}

    def figures(self):
        found = json.loads(read(self.run / "report.json") or "{}")
        return found.get("figures", []) if isinstance(found, dict) else []

    def plan(self):
        """{wanted: 몇 번까지, worlds: 동시에 배우는 세상, steps: 한 번에 해 보는 걸음}"""
        def number(file, name):
            found = re.search(rf"^ *{name}: (\d+)", read(self.run / "params" / f"{file}.yaml"), re.M)
            return int(found[1]) if found else None
        worlds, each = number("env", "num_envs"), number("agent", "num_steps_per_env")
        return {"wanted": number("agent", "max_iterations"), "worlds": worlds, "steps": worlds * each if worlds and each else None}

    def write(self, figures=None):
        """figures: [(제목, HTML)] 과제가 그린 그림. 주지 않으면 앞에 그린 것 그대로."""
        if figures is not None:
            (self.run / "report.json").write_text(json.dumps({"figures": figures}, ensure_ascii=False), encoding="utf-8")
        series = {tag: [(i, float(f"{v:.4g}")) for i, v in points] for tag, points in self.series().items()}
        last = max((points[-1][0] for points in series.values()), default=0)
        task = self.run.resolve().parents[1].name
        return write_page(self.run / "report.html", f"{task} · {last}", [], [], run={"name": self.run.name, "task": task, "last": last, **self.plan(), **self.detail(), "series": series, "pictures": pictures(self.run / "pictures")})


def main():
    run = Path(sys.argv[1])
    if not (run / "log.jsonl").is_file():
        sys.exit(f"{run.name}/log.jsonl 이 없다: run 폴더가 아니다")
    print(Report(run).write())


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main()
