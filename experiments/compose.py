"""Build full FleetPy configurations from small layer files.

A layer is a YAML file under experiments/configs/. It may contain:
  extends: <sibling layer>   inherit that file, then override its keys (same folder)
  _meta: {tag: ..., ...}     naming metadata only; never passed to FleetPy
  any FleetPy parameters

A scenario file (experiments/scenarios/*.yaml) lists the layers to compose:
  study:      results folder name
  layers:     layers shared by every run, composed in order
  vary:       {category: [layer, ...]}; one run per combination, first key = outer loop
  name:       run-name template; {category} is that layer's tag, other {keys} come from
              any layer's _meta or from the composed parameters
  execution:  layer with run mechanics (n_parallel_sim, keep_old, ...)

Rule: each parameter has one home. Two different layers setting the same key is an
error, so a value can never be silently overridden. Overrides happen only through
`extends`, inside one layer's own chain.

Placeholders: ${data} = data/, ${root} = the AMS-560-Group8 folder (absolute paths).
"""
from __future__ import annotations

import hashlib
import itertools
from dataclasses import dataclass, field
from pathlib import Path

import yaml

EXPERIMENTS = Path(__file__).resolve().parent     # AMS-560-Group8/experiments
ROOT = EXPERIMENTS.parent                         # AMS-560-Group8: FleetPy's main folder (src/, data/, results/)
FLEETPY = ROOT
CONFIGS = EXPERIMENTS / "configs"
DATA = ROOT / "data"
PLACEHOLDERS = {"${data}": str(DATA), "${root}": str(ROOT)}
RUNNER_KEYS = ("n_parallel_sim",)   # execution keys the runner uses itself, not FleetPy


def _layer_path(name: str) -> Path:
    path = CONFIGS / (name if name.endswith(".yaml") else name + ".yaml")
    if not path.is_file():
        raise FileNotFoundError(f"layer not found: {path}")
    return path


def _substitute(value):
    if isinstance(value, str):
        for key, replacement in PLACEHOLDERS.items():
            value = value.replace(key, replacement)
        return value
    if isinstance(value, list):
        return [_substitute(v) for v in value]
    if isinstance(value, dict):
        return {k: _substitute(v) for k, v in value.items()}
    return value


@dataclass
class Layer:
    name: str                      # e.g. "policy_configs/repositioning/surge_reservation_15"
    params: dict                   # FleetPy parameters after extends + placeholders
    meta: dict                     # _meta, merged along the extends chain
    files: list = field(default_factory=list)   # every file read, for provenance

    @property
    def category(self) -> str:     # "repositioning", "events", "base", ...
        parts = self.name.split("/")
        return parts[-2] if len(parts) > 1 else parts[0]


def load_layer(name: str, _seen=()) -> Layer:
    path = _layer_path(name)
    if path in _seen:
        raise ValueError(f"extends cycle: {' -> '.join(map(str, _seen + (path,)))}")
    raw = yaml.safe_load(path.read_text()) or {}
    meta = raw.pop("_meta", {}) or {}
    parent_name = raw.pop("extends", None)
    if parent_name is None:
        return Layer(name, _substitute(raw), meta, [path])
    sibling = str(Path(name).parent / parent_name) if "/" in name else parent_name
    parent = load_layer(sibling, _seen + (path,))
    return Layer(name, {**parent.params, **_substitute(raw)}, {**parent.meta, **meta}, parent.files + [path])


def merge(layers: list[Layer]) -> dict:
    merged, owner = {}, {}
    for layer in layers:
        for key, value in layer.params.items():
            if key in merged:
                raise ValueError(f"'{key}' is set by both {owner[key]} and {layer.name}; give it one home")
            merged[key], owner[key] = value, layer.name
    return merged


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


@dataclass
class Run:
    name: str
    params: dict          # complete FleetPy scenario parameters
    layers: list          # Layer objects in composition order

    def provenance(self) -> dict:
        return {layer.name: {str(f.relative_to(CONFIGS)): _sha256(f) for f in layer.files} for layer in self.layers}


def expand(scenario_file: str | Path) -> tuple[dict, list[Run]]:
    """Return (scenario spec, one Run per combination of the `vary` layers, minus any listed under `skip`)."""
    spec = yaml.safe_load(Path(scenario_file).read_text())
    shared = [load_layer(n) for n in spec.get("layers", [])]
    execution = load_layer(spec["execution"]) if spec.get("execution") else None
    vary = spec.get("vary", {})
    runs = []
    for combo in itertools.product(*[[load_layer(n) for n in names] for names in vary.values()]):
        layers = shared + list(combo) + ([execution] if execution else [])
        params = merge(layers)
        fields = {k: v for k, v in params.items() if not isinstance(v, (dict, list))}
        for layer in layers:
            fields.update(layer.meta)
        fields.update({layer.category: layer.meta.get("tag", Path(layer.name).name) for layer in layers})
        name = spec["name"].format(**fields)
        params.update(study_name=spec["study"], scenario_name=name)
        runs.append(Run(name, params, layers))
    skip = set(spec.get("skip", []))      # combinations the scenario leaves out
    runs = [r for r in runs if r.name not in skip]
    names = [r.name for r in runs]
    if len(set(names)) != len(names):
        raise ValueError(f"run names are not unique: {names}")
    return spec, runs
