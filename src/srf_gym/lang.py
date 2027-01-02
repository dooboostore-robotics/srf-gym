"""사람이 읽는 글: configs/lang 과 과제의 lang 폴더. 코드에는 키만 있다 (srf-viz · data-studio 와 같은 모양).
  default.yaml 영어. 번역은 그 옆의 파일 하나 (ko.yaml), 없는 글은 default 에서 온다."""
import os
from pathlib import Path

import yaml

OURS = Path(__file__).parents[2] / "configs" / "lang"


def tables(*folders):
    """{언어: {키: 글}}. 뒤의 폴더가 앞의 것을 덮는다."""
    out = {}
    read = lambda path: (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("translation") or {}
    for folder in folders:
        default = read(folder / "default.yaml") if (folder / "default.yaml").is_file() else {}
        for path in sorted(folder.glob("*.yaml")):
            if path.stem != "default":
                out.setdefault(path.stem, {}).update({**default, **read(path)})
    return out


def say(found, key):
    """터미널에 찍을 글: 이 컴퓨터의 언어 (LANG) 로, 없으면 영어로, 그것도 없으면 키 그대로."""
    return found.get(os.environ.get("LANG", "")[:2], found.get("en", {})).get(key, key)
