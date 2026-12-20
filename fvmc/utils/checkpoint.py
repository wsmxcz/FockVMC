from __future__ import annotations

import json
import os
import pickle
import platform
from dataclasses import asdict, fields
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING

import cloudpickle
import jax

from .batch import Batch

FORMAT_VERSION = 3

if TYPE_CHECKING:
    from ..vmc import VMC


def save(path: str | Path, vmc: VMC) -> Path:
    """Save the run at `vmc.n_steps` and return the checkpoint path."""
    path = Path(path)
    folder = path / "checkpoints"
    folder.mkdir(parents=True, exist_ok=True)
    sampler = vmc.sampler

    files = {}
    if not (path / "setup.pkl").exists():
        # Serialize the static object graph once to preserve shared operators.
        files[path / "meta.json"] = {
            "format": FORMAT_VERSION,
            "python": platform.python_version(),
            "versions": {name: version(name) for name in ("jax", "flax", "optax", "cloudpickle")},
            "x64": jax.config.x64_enabled,
            "batch": asdict(vmc.batch),
        }
        files[path / "setup.pkl"] = {
            "model": vmc.state.model,
            "sampler": (
                type(sampler),
                {
                    f.name: getattr(sampler, f.name)
                    for f in fields(sampler)
                    if f.init and f.name not in sampler.checkpoint_fields
                },
            ),
            "vmc": {"optimizer": vmc.optimizer, "ops": vmc.ops},
        }

    values = {name: getattr(sampler, name) for name in sampler.checkpoint_fields}
    file = folder / f"{vmc.n_steps:08d}.pkl"
    files[file] = jax.device_get((vmc.state.params, values, vmc.opt_state, vmc.n_steps))

    # Commit the log before exposing the corresponding restart point.
    history = path / "history.jsonl"
    if history.exists():
        with history.open("rb") as stream:
            os.fsync(stream.fileno())
    for target, data in files.items():
        with NamedTemporaryFile(dir=target.parent, delete_on_close=False) as stream:
            if target.suffix == ".json":
                stream.write(json.dumps(data, indent=2).encode())
            else:
                writer = pickle if target == file else cloudpickle
                writer.dump(data, stream, protocol=pickle.HIGHEST_PROTOCOL)
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            Path(stream.name).replace(target)
    return file


def load(path: str | Path, *, step: int | None = None) -> VMC:
    """Restore a run from its directory at the latest checkpoint or a specified `step`.

    The restored calculation includes the parameters, optimizer state and
    sampler state, so the next update continues without thermalization.
    """
    from ..vmc import VMC
    from ..vstate import VState

    path = Path(path)
    meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
    if meta.get("format") != FORMAT_VERSION:
        raise ValueError(f"expected checkpoint format {FORMAT_VERSION}")
    jax.config.update("jax_enable_x64", meta["x64"])
    with (path / "setup.pkl").open("rb") as stream:
        setup = pickle.load(stream)
    folder = path / "checkpoints"
    if step is None:
        step = max(int(p.stem) for p in folder.glob("*.pkl"))
    file = folder / f"{step:08d}.pkl"
    with file.open("rb") as stream:
        params, values, opt_state, n_steps = pickle.load(stream)

    params, values, opt_state = jax.device_put((params, values, opt_state))
    state = VState(setup["model"], params)
    sampler_type, args = setup["sampler"]
    sampler = sampler_type(**args, **values)
    return VMC(
        state,
        sampler,
        **setup["vmc"],
        batch=Batch(**meta["batch"]),
        opt_state=opt_state,
        n_steps=n_steps,
    )
