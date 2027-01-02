"""설정 클래스. Isaac Lab 의 configclass 처럼 값만 적으면 필드가 되고, 목록 · dict · 다른 설정은 만들 때마다 복사한다."""
import copy
import dataclasses

import yaml


class _Missing:
    def __repr__(self):
        return "MISSING"

    def __deepcopy__(self, memo):
        return self


MISSING = _Missing()  # 과제가 꼭 정할 값


def configclass(cls):
    written = cls.__dict__.get("__annotations__", {})
    values = {name: value for name, value in vars(cls).items() if not name.startswith("_") and not callable(value) and not isinstance(value, (property, staticmethod, classmethod))}
    if bare := [name for name in written if name not in values]:
        raise TypeError(f"{cls.__name__}: 값이 없는 필드 {bare}. 과제가 정할 것이면 MISSING 으로 적는다")
    for name, value in values.items():
        if isinstance(value, (list, dict)) or dataclasses.is_dataclass(value):
            setattr(cls, name, dataclasses.field(default_factory=lambda value=value: copy.deepcopy(value)))
    cls.__annotations__ = {name: written.get(name, type(value)) for name, value in values.items()}
    return dataclasses.dataclass(cls)


def items(cfg):
    """한 단계 아래의 (이름, 값). 설정도 dict 도 아니면 빈 것."""
    if dataclasses.is_dataclass(cfg):
        return [(f.name, getattr(cfg, f.name)) for f in dataclasses.fields(cfg)]
    return list(cfg.items()) if isinstance(cfg, dict) else []


def check(cfg):
    """과제가 안 정한 값을 모두 모아 한 번에 알린다."""
    def missing(value, path):
        if value is MISSING:
            return [path]
        return [name for key, inner in items(value) for name in missing(inner, f"{path}.{key}" if path else key)]
    if names := missing(cfg, ""):
        raise TypeError(f"{type(cfg).__name__}: 과제가 정해야 하는 값 — {', '.join(names)}")


def update(cfg, values, path=""):
    """values (dict) 에 적힌 것만 바꾼다 (dict 인 필드는 통째로). 없는 이름 · 숫자 자리에 글자는 거절한다."""
    now = dict(items(cfg))
    for name, value in values.items():
        where = f"{path}.{name}" if path else name
        if name not in now:
            raise KeyError(f"없는 설정: {where} (있는 것: {', '.join(now)})")
        if isinstance(value, dict) and dataclasses.is_dataclass(now[name]):
            update(now[name], value, where)
            continue
        if isinstance(now[name], (int, float)) and not isinstance(value, (int, float)):
            raise TypeError(f"{where} 는 숫자다: {value!r}")
        setattr(cfg, name, value)


def missing(cfg, values, path=""):
    """cfg 에는 있는데 values 에는 없는 이름들."""
    out = []
    for name, value in items(cfg):
        if name not in values:
            out.append(path + name)
        elif dataclasses.is_dataclass(value):
            out += missing(value, values[name], f"{path}{name}.")
    return out


def override(cfgs, arguments):
    """cfgs: {"env": …, "agent": …}. arguments: ["env.scene.num_envs=16", …]"""
    for argument in arguments:
        path, equals, text = argument.partition("=")
        first, *names = path.split(".")
        if not equals or not names or first not in cfgs:
            raise ValueError(f"{argument!r}: {' · '.join(cfgs)} 로 시작하는 이름=값 이어야 한다")
        cfg = cfgs[first]
        for depth, name in enumerate(names[:-1]):
            cfg = dict(items(cfg)).get(name)
            if not dataclasses.is_dataclass(cfg):
                raise KeyError(f"없는 설정 묶음: {'.'.join((first, *names[:depth + 1]))}")
        update(cfg, {names[-1]: yaml.safe_load(text)}, ".".join((first, *names[:-1])))


def to_yaml(cfg):
    return yaml.safe_dump(dataclasses.asdict(cfg), sort_keys=False, allow_unicode=True)
