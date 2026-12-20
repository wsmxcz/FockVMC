from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import jax
import numpy as np

if TYPE_CHECKING:
    from matplotlib.figure import Figure


class Logger:
    """Store measurement records in `file`, one JSON object per line.

    With `verbose=True`, `keys` selects the observables to print and `every`
    sets the interval in steps.
    The file always includes all observables. Setting `resume=k` truncates
    the file to complete records with step numbers below `k`.
    """

    __slots__ = ("every", "file", "keys", "verbose")

    def __init__(
        self,
        file: str | Path = "vmc.jsonl",
        *,
        every: int = 1,
        keys: Iterable[str] | None = None,
        verbose: bool = True,
        resume: int | None = None,
    ) -> None:
        if every <= 0:
            raise ValueError("every must be positive")
        self.file = Path(file)
        self.every = every
        self.keys = None if keys is None else tuple(keys)
        self.verbose = verbose
        self.file.parent.mkdir(parents=True, exist_ok=True)

        # A checkpoint at step k commits the measurements up to k - 1.
        if resume is not None and self.file.exists():
            with self.file.open("rb+") as stream:
                end = 0
                for line in stream:
                    if not line.endswith(b"\n") or json.loads(line)["step"] >= resume:
                        break
                    end = stream.tell()
                stream.truncate(end)

    def write(self, record: Mapping[str, Any]) -> None:
        """Write each record to JSONL and print at the requested interval."""
        # JSON has neither complex numbers nor nonfinite floats.
        leaves, tree = jax.tree.flatten(record)
        for i, leaf in enumerate(leaves):
            value = np.asarray(leaf)
            parts = (value.real, value.imag) if np.iscomplexobj(value) else (value,)
            data = [np.where(np.isfinite(a), a, None).tolist() for a in parts]
            leaves[i] = data[0] if len(data) == 1 else {"real": data[0], "imag": data[1]}
        line = json.dumps(tree.unflatten(leaves), allow_nan=False, separators=(",", ":"))
        with self.file.open("ab+") as stream:
            if stream.tell():
                stream.seek(-1, 2)
                if stream.read(1) != b"\n":
                    raise ValueError("incomplete final record, resume with VMC.run")
            stream.write((line + "\n").encode())

        step = int(record["step"])
        if not self.verbose or step % self.every:
            return
        obs = record["obs"]
        status = [f"Step {step}", f"{record['time_step']:.3f} s"]
        for name in obs if self.keys is None else self.keys:
            item = obs[name]
            if not np.ndim(item["mean"]):
                status.append(
                    f"{name}={item['mean']:.12g} ± {item['mcse']:.2g}  var={item['var']:.5g}"
                )
        sampling = record["sampling"]
        for key, label in (
            ("acceptance_rate", "accept"),
            ("ess_weight", "ESS"),
            ("alpha", "α"),
        ):
            if key in sampling:
                status.append(f"{label}={sampling[key]:.4g}")
        print("   ".join(status))

    def read(self) -> dict[str, Any]:
        """Stack complete records along the leading step axis."""
        with self.file.open(encoding="utf-8") as stream:
            records = [json.loads(line) for line in stream if line.endswith("\n")]
        if not records:
            raise ValueError("no complete records")

        # Treat encoded complex numbers and array-valued observables as leaves.
        tree = jax.tree.structure(
            records[0],
            is_leaf=lambda x: (
                not isinstance(x, dict)
                or (x.keys() == {"real", "imag"} and not isinstance(x["real"], dict))
            ),
        )
        arrays = []
        for column in zip(*(tree.flatten_up_to(row) for row in records), strict=True):
            if isinstance(column[0], dict):
                real = np.asarray([v["real"] for v in column], dtype=float)
                value = real.astype(complex)
                value.imag = np.asarray([v["imag"] for v in column], dtype=float)
            else:
                value = np.asarray(column)
                if value.dtype == object:
                    value = value.astype(float)
            arrays.append(value)
        return tree.unflatten(arrays)

    def plot(self, *keys: str, file: str | Path | None = None) -> Figure:
        """Plot scalar means and variances with one-MCSE bands."""
        import matplotlib.pyplot as plt

        history = self.read()
        step, obs = history["step"], history["obs"]
        names = keys or tuple(name for name, item in obs.items() if item["mean"].ndim == 1)
        if not names or any(obs[name]["mean"].ndim != 1 for name in names):
            raise ValueError("plot requires scalar observables")
        fig, axes = plt.subplots(
            len(names),
            2,
            figsize=(10, 3 * len(names)),
            sharex=True,
            squeeze=False,
            layout="constrained",
        )
        for name, (left, right) in zip(names, axes, strict=True):
            item = obs[name]
            for ax, field, error in ((left, "mean", "mcse"), (right, "var", "var_mcse")):
                value, se = item[field], item[error]
                parts = ("real", "imag") if np.iscomplexobj(value) else ("real",)
                for part in parts:
                    y, dy = getattr(value, part), getattr(se, part)
                    (line,) = ax.plot(step, y, label=part)
                    ax.fill_between(step, y - dy, y + dy, color=line.get_color(), alpha=0.15)
                if len(parts) > 1:
                    ax.legend(frameon=False)
                ax.grid(axis="y", alpha=0.25)
                ax.spines[["top", "right"]].set_visible(False)
            left.set_ylabel(name)
            if np.all(item["var"] > 0):
                right.set_yscale("log")
        axes[0, 0].set_title("Mean ± 1 MCSE")
        axes[0, 1].set_title("Variance ± 1 MCSE")
        fig.supxlabel("Step")
        if file is not None:
            Path(file).parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(file)
        return fig
