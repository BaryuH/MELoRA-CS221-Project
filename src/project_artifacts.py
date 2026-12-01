"""Bind selected adapter bytes to the completed run before held-out evaluation."""
import argparse
import hashlib
import json
import math
import sys
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

TEXT_EXTENSIONS = {".json", ".md", ".txt"}


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    if path.suffix.lower() in TEXT_EXTENSIONS:
        # Normalize CRLF -> LF on text metadata so Linux <-> Windows transfers stay verifiable.
        digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
    else:
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def _adapter_files(run):
    folder = Path(run) / "best_adapter"
    if not (folder / "adapter_config.json").is_file() or not any(
        (folder / name).is_file() for name in ("adapter_model.bin", "adapter_model.safetensors")
    ):
        raise ValueError("Selected adapter config or weights are missing")
    files = {}
    for path in sorted(folder.rglob("*")):
        if path.is_file():
            files[path.relative_to(folder).as_posix()] = _file_sha256(path)
    return files


def _check_binding(run, config, selection):
    adapter = _read(Path(run) / "best_adapter/adapter_config.json")
    expected = {"lora": "LORA", "melora": "MELORA"}.get(config.get("method"))
    if expected is None or adapter.get("peft_type") != expected:
        raise ValueError("Selected adapter method differs from run config")
    if adapter.get("base_model_name_or_path") != config.get("model_id", config.get("model")):
        raise ValueError("Selected adapter backbone differs from run config")
    adapter_spec = config.get("adapter")
    if isinstance(adapter_spec, dict):
        rank = adapter_spec.get("rank", adapter_spec.get("rank_per_block"))
        blocks = adapter_spec.get("blocks")
        alpha = adapter_spec.get("alpha")
        targets = adapter_spec.get("targets")
        if rank is not None and blocks is not None:
            expected_r = rank if expected == "LORA" else [rank] * blocks
            if adapter.get("r") != expected_r:
                raise ValueError(f"Selected adapter rank {adapter.get('r')!r} differs from run config {expected_r!r}")
        if alpha is not None and blocks is not None:
            expected_alpha = alpha if expected == "LORA" else [alpha] * blocks
            if adapter.get("lora_alpha") != expected_alpha:
                raise ValueError(
                    f"Selected adapter alpha {adapter.get('lora_alpha')!r} differs from run config {expected_alpha!r}"
                )
        if targets is not None and sorted(adapter.get("target_modules", [])) != sorted(targets):
            raise ValueError("Selected adapter target_modules differ from run config")
    if (
        selection.get("metric") != config.get("primary_metric")
        or selection.get("global_step") != config.get("global_step")
        or not isinstance(selection.get("global_step"), int)
        or selection["global_step"] <= 0
    ):
        raise ValueError("Selection metric or completed optimizer steps differ from run config")
    score = selection.get("best_metric")
    if not isinstance(score, (int, float)) or not math.isfinite(score):
        raise ValueError("Selection needs a finite internal-dev best metric")


def seal_selection(run, selection):
    run = Path(run)
    if (run / "selection.json").exists():
        raise ValueError("Selection already sealed")
    config = _read(run / "resolved_config.json")
    _check_binding(run, config, selection)
    body = {**selection, "version": 1, "config_sha256": _digest(config), "adapter_files": _adapter_files(run)}
    body["selection_sha256"] = _digest(body)
    temporary = run / "selection.json.tmp"
    temporary.write_text(json.dumps(body, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(run / "selection.json")
    return body


def verify_selection(run):
    run = Path(run)
    if not (run / "selection.json").is_file():
        raise ValueError("Run has no sealed selection")
    selection = _read(run / "selection.json")
    config = _read(run / "resolved_config.json")
    identity = selection.get("selection_sha256")
    if selection.get("version") != 1 or identity != _digest({k: v for k, v in selection.items() if k != "selection_sha256"}):
        raise ValueError("Selection is missing its provenance or has changed")
    if selection.get("config_sha256") != _digest(config):
        raise ValueError("Resolved run config changed after selection")
    if selection.get("adapter_files") != _adapter_files(run):
        raise ValueError("Selected adapter files changed after selection")
    _check_binding(run, config, selection)
    return config, selection


@contextmanager
def evaluation_output(run, name):
    """Publish a complete evaluation directory; failed attempts remain retryable."""
    run = Path(run).resolve()
    if name not in ("final_eval", "test_eval"):
        raise ValueError("Unsupported evaluation directory")
    destination = run / name
    if destination.exists():
        raise FileExistsError(f"Evaluation already exists: {destination}")
    with TemporaryDirectory(prefix=f".{name}-", dir=run) as temporary:
        staging = Path(temporary)
        if staging.resolve().parent != run:
            raise ValueError("Staging escaped its run directory")
        yield staging
        if destination.exists():
            raise FileExistsError(f"Evaluation already exists: {destination}")
        staging.rename(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", required=True, help="Verify that a run directory has a valid sealed selection")
    args = parser.parse_args()
    try:
        verify_selection(args.verify)
    except Exception as exc:
        print(f"INVALID: {exc}", file=sys.stderr)
        sys.exit(1)
    print("VALID")


if __name__ == "__main__":
    main()
