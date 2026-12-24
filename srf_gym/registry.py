"""과제 이름 → 클래스들. 과제 폴더의 __init__.py 가 gym.register 와 같은 모양으로 문자열 자리만 적는다."""
import importlib
from pathlib import Path

import yaml

from .configclass import missing, override, update

_specs = {}


def register(id, entry_point, kwargs):
    """kwargs: env_cfg_entry_point · rsl_rl_cfg_entry_point · evaluation_entry_point ("모듈:클래스")."""
    _specs[id] = {"env": entry_point, "env_cfg": kwargs["env_cfg_entry_point"], "agent_cfg": kwargs["rsl_rl_cfg_entry_point"], "evaluation": kwargs["evaluation_entry_point"]}


class Task:
    def __init__(self, name):
        """name: 과제 폴더 이름 (rl_nav → 등록한 이름 RlNav). 그 위 폴더가 PYTHONPATH 에 있어야 한다."""
        self.name, self.folder = name, Path(importlib.import_module(name).__file__).parent
        for key, place in _specs["".join(part.capitalize() for part in name.split("_"))].items():
            module, cls = place.split(":")
            setattr(self, key, getattr(importlib.import_module(module), cls))

    def cfgs(self, overrides=(), checkpoint=None, play=False):
        """(환경, 학습자) 설정. checkpoint 를 주면 그것을 배운 값으로."""
        env, agent = self.env_cfg(), self.agent_cfg()
        if checkpoint:
            params = Path(checkpoint).parent.parent / "params"
            if not params.is_dir():
                raise FileNotFoundError(f"{params.parent.name}/params 가 없다: 무엇으로 배웠는지 모르는 run 은 읽지 않는다")
            for cfg, name in ((env, "env"), (agent, "agent")):
                values = yaml.safe_load((params / f"{name}.yaml").read_text(encoding="utf-8"))
                if absent := missing(cfg, values):
                    raise KeyError(f"{params.parent.name}/params/{name}.yaml 에 없는 이름: {', '.join(absent)}. 배운 뒤에 생긴 값이다: 그 run 이 쓴 값을 적어 넣는다")
                update(cfg, values)
        if play:
            env = env.play()
        override({"env": env, "agent": agent}, overrides)
        return env, agent
