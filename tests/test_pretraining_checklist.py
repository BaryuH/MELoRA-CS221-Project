"""Code-verified pre-training audit checks: 768x768 parameter/rank table, merge, 4 backbones, and resilience."""
import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

from datasets import Dataset
import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
import torch
from transformers import (
    PreTrainedTokenizerFast,
    RobertaConfig,
    RobertaForSequenceClassification,
    TrainingArguments,
    XLMRobertaConfig,
    XLMRobertaForSequenceClassification,
    set_seed,
)

from peft import LoraConfig, MELoraConfig, PeftModel, TaskType, get_peft_model
import peft.tuners.lora as lora_mod
import peft.tuners.melora as melora_mod

from extended_benmark import train as vn_train
from src import project_train
from src.project_artifacts import seal_selection, verify_selection


@pytest.mark.parametrize(
    "method,n,k,expected_params,expected_max_rank",
    [
        ("lora", 1, 8, 12_288, 8),
        ("melora", 1, 8, 12_288, 8),
        ("melora", 2, 8, 12_288, 16),
        ("melora", 4, 8, 12_288, 32),
        ("melora", 4, 2, 3_072, 8),
        ("melora", 8, 1, 1_536, 8),
    ],
)
def test_768x768_adapter_parameter_count_and_empirical_rank(method, n, k, expected_params, expected_max_rank):
    torch.manual_seed(123)
    if method == "lora":
        layer = lora_mod.Linear("default", 768, 768, r=k, lora_alpha=16, lora_dropout=0.0, bias=False).double()
        trainable = [p for p in layer.parameters() if p.requires_grad]
        assert sum(p.numel() for p in trainable) == expected_params
        # Zero-init has rank 0
        delta_zero = layer.get_delta_weight("default")
        assert torch.linalg.matrix_rank(delta_zero).item() == 0
        with torch.no_grad():
            layer.lora_A["default"].weight.normal_()
            layer.lora_B["default"].weight.normal_()
        delta = layer.get_delta_weight("default")
    else:
        layer = melora_mod.Linear(
            "default", 768, 768, r=[k] * n, lora_alpha=[16] * n, lora_dropout=0.0, bias=False
        ).double()
        assert layer.in_features == 768 and layer.out_features == 768
        assert layer.block_in_features == 768 // n and layer.block_out_features == 768 // n
        trainable = [p for p in layer.parameters() if p.requires_grad]
        assert sum(p.numel() for p in trainable) == expected_params
        # Zero-init has rank 0
        delta_zero = layer.get_delta_weight("default")
        assert torch.linalg.matrix_rank(delta_zero).item() == 0
        with torch.no_grad():
            for a, b in zip(layer.lora_A, layer.lora_B):
                a.weight.normal_()
                b.weight.normal_()
        delta = layer.get_delta_weight("default")

    assert delta.shape == (768, 768)
    assert torch.linalg.matrix_rank(delta).item() == expected_max_rank


def test_melora_supports_2d_and_3d_inputs_and_merge_unmerge_unload():
    torch.manual_seed(42)
    # 1. Standalone Linear layer: 2D [batch, hidden] and 3D [batch, seq, hidden]
    layer = melora_mod.Linear("default", 32, 32, r=[4, 4], lora_alpha=[16, 16], lora_dropout=0.0, bias=True).double()
    with torch.no_grad():
        for a, b in zip(layer.lora_A, layer.lora_B):
            a.weight.normal_()
            b.weight.normal_()
    layer.eval()
    x_2d = torch.randn(5, 32, dtype=torch.double)
    x_3d = torch.randn(3, 7, 32, dtype=torch.double)
    w_orig = layer.weight.detach().clone()

    with torch.no_grad():
        y2_before = layer(x_2d)
        y3_before = layer(x_3d)
        layer.merge()
        assert layer.merged
        y2_merged = layer(x_2d)
        y3_merged = layer(x_3d)
        torch.testing.assert_close(y2_merged, y2_before, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(y3_merged, y3_before, rtol=1e-12, atol=1e-12)

        layer.unmerge()
        assert not layer.merged
        torch.testing.assert_close(layer.weight, w_orig, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(layer(x_3d), y3_before, rtol=1e-12, atol=1e-12)

    # 2. Full PeftModel merge_and_unload equivalence
    cfg = RobertaConfig(
        vocab_size=30, hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
        intermediate_size=32, max_position_embeddings=32, num_labels=2,
    )
    base = RobertaForSequenceClassification(cfg)
    peft_model = get_peft_model(
        base, MELoraConfig(r=[2, 2], lora_alpha=[8, 8], target_modules=["query", "value"], task_type=TaskType.SEQ_CLS)
    )
    with torch.no_grad():
        for name, p in peft_model.named_parameters():
            if "lora_B" in name:
                p.normal_()
    peft_model.eval()
    batch = {"input_ids": torch.tensor([[0, 4, 5, 2], [0, 7, 8, 2]]), "attention_mask": torch.ones(2, 4, dtype=torch.long)}
    with torch.no_grad():
        logits_unmerged = peft_model(**batch).logits
        standalone = peft_model.merge_and_unload()
        standalone.eval()
        logits_standalone = standalone(**batch).logits
    assert not any(isinstance(m, melora_mod.LoraLayer) for m in standalone.modules())
    torch.testing.assert_close(logits_standalone, logits_unmerged, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize(
    "bad_fn",
    [
        lambda: MELoraConfig(r=[], lora_alpha=[]),
        lambda: MELoraConfig(r=[0, 4], lora_alpha=[16, 16]),
        lambda: MELoraConfig(r=[-2, 4], lora_alpha=[16, 16]),
        lambda: MELoraConfig(r=[4, 4], lora_alpha=[16]),
        lambda: MELoraConfig(r=[4, 4], lora_alpha=[16, 0]),
        lambda: MELoraConfig(r=[4, 4], lora_alpha=[16, 16], lora_dropout=1.0),
        lambda: melora_mod.Linear("default", 768, 768, r=[4] * 5, lora_alpha=[16] * 5),
    ],
)
def test_invalid_melora_configs_and_dimensions_fail_immediately(bad_fn):
    with pytest.raises(ValueError):
        bad_fn()


def test_wrong_input_last_dimension_fails_cleanly():
    layer = melora_mod.Linear("default", 16, 16, r=[2, 2], lora_alpha=[4, 4])
    with pytest.raises(ValueError, match="last dimension"):
        layer(torch.randn(2, 4, 12))


@pytest.mark.parametrize("model_key", ["phobert-base", "phobert-base-v2"])
def test_phobert_rejects_max_length_above_256_before_download(monkeypatch, model_key):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train", "--dataset", "vsfc", "--model", model_key, "--method", "melora",
            "--output-dir", "unused", "--model-revision", "a" * 40, "--max-length", "512",
        ],
    )
    with pytest.raises(SystemExit):
        vn_train.parse_args()


@pytest.mark.parametrize(
    "backbone_id,cls,num_labels",
    [
        ("FacebookAI/roberta-base", RobertaForSequenceClassification, 2),
        ("FacebookAI/roberta-base", RobertaForSequenceClassification, 1),  # STS-B regression
        ("vinai/phobert-base", RobertaForSequenceClassification, 3),         # UIT-VSFC 3-class
        ("vinai/phobert-base-v2", RobertaForSequenceClassification, 5),      # Review 5-class
        ("FacebookAI/xlm-roberta-base", XLMRobertaForSequenceClassification, 5),
    ],
)
def test_all_four_backbones_and_heads_compatible_and_fair_between_lora_and_melora(backbone_id, cls, num_labels):
    cfg_cls = XLMRobertaConfig if cls is XLMRobertaForSequenceClassification else RobertaConfig
    model_cfg = cfg_cls(
        vocab_size=50, hidden_size=24, num_hidden_layers=2, num_attention_heads=2,
        intermediate_size=48, max_position_embeddings=32, num_labels=num_labels,
        _name_or_path=backbone_id,
    )

    # Verify identical head initialization checksum under same seed for LoRA vs MELoRA
    set_seed(42)
    base_lora = cls(model_cfg)
    sha_lora = project_train.head_checksum(base_lora)
    # Also verify target_modules=None auto-resolves ["query", "value"] for both roberta and xlm-roberta
    lora_model = get_peft_model(
        base_lora, LoraConfig(r=4, lora_alpha=8, target_modules=None, lora_dropout=0.0, task_type=TaskType.SEQ_CLS)
    )
    opt_lora, counts_lora, _ = project_train.make_optimizer(lora_model, 4e-4)

    set_seed(42)
    base_melora = cls(model_cfg)
    sha_melora = project_train.head_checksum(base_melora)
    melora_model = get_peft_model(
        base_melora,
        MELoraConfig(r=[4, 4, 4], lora_alpha=[8, 8, 8], target_modules=None, lora_dropout=0.0, task_type=TaskType.SEQ_CLS),
    )
    opt_melora, counts_melora, _ = project_train.make_optimizer(melora_model, 4e-4)

    assert sha_lora is not None and sha_lora == sha_melora
    # Same mini-rank k == R == 4 -> identical adapter and head parameter counts!
    assert counts_lora == counts_melora
    assert counts_lora["other"] == 0

    labels = torch.tensor([2.5, 4.0]) if num_labels == 1 else torch.tensor([0, num_labels - 1])
    batch = {
        "input_ids": torch.tensor([[0, 5, 6, 2], [0, 9, 10, 2]]),
        "attention_mask": torch.ones(2, 4, dtype=torch.long),
        "labels": labels,
    }
    # At zero-init in eval(), LoRA and MELoRA produce identical loss & logits
    lora_model.eval()
    melora_model.eval()
    out_l = lora_model(**batch)
    out_m = melora_model(**batch)
    torch.testing.assert_close(out_l.logits, out_m.logits, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(out_l.loss, out_m.loss, rtol=1e-6, atol=1e-6)

    # Backward + step freezes backbone and updates adapter + active head
    emb_before = melora_model.get_input_embeddings().weight.detach().clone()
    out_m.loss.backward()
    opt_melora.step()
    torch.testing.assert_close(melora_model.get_input_embeddings().weight, emb_before, rtol=0, atol=0)


def test_resume_from_checkpoint_and_history_logging(monkeypatch, tmp_path):
    torch.manual_seed(42)
    base = RobertaForSequenceClassification(
        RobertaConfig(
            vocab_size=20, hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
            intermediate_size=32, max_position_embeddings=32, num_labels=2,
            _name_or_path=project_train.MODEL,
        )
    )
    raw = Tokenizer(WordLevel({"<unk>": 0, "<pad>": 1, "a": 2, "b": 3, "c": 4, "d": 5}, unk_token="<unk>"))
    raw.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="<unk>", pad_token="<pad>")
    rows = Dataset.from_dict(
        {
            "input_ids": [[0, 2, 3, 2], [0, 4, 5, 2], [0, 3, 4, 2], [0, 5, 2, 2]] * 2,
            "attention_mask": [[1, 1, 1, 1]] * 8,
            "label": [0, 1] * 4,
        }
    )
    run = tmp_path / "resume_run"
    monkeypatch.setattr(project_train.AutoTokenizer, "from_pretrained", lambda *a, **k: tokenizer)
    monkeypatch.setattr(project_train.AutoModelForSequenceClassification, "from_pretrained", lambda *a, **k: copy.deepcopy(base))
    monkeypatch.setattr(project_train, "prepare_data", lambda *a, **k: (rows, rows, rows, {"manifest_sha256": "fixture"}))

    # Phase 1: run 1 epoch (2 steps), then simulate interruption before sealing by removing selection.json & best_adapter
    args1 = SimpleNamespace(
        task="sst2", method="melora", output_dir=str(run), model_revision="a" * 40, dataset_revision="b" * 40,
        max_steps=None, max_train_samples=None, epochs=1.0, batch_size=4, gradient_accumulation_steps=1,
        seed=42, split_seed=2026, max_length=16, learning_rate=4e-4, precision="fp32",
        rank=4, num_blocks=2, lora_alpha=16, lora_dropout=0.0, resume_from_checkpoint=None,
    )
    monkeypatch.setattr(project_train, "parse_args", lambda: args1)
    project_train.main()
    assert (run / "checkpoints" / "checkpoint-2").is_dir()
    (run / "selection.json").unlink()
    shutil.rmtree(run / "best_adapter")

    # Phase 2: resume with 'auto' up to 2 epochs (4 total steps)
    args2 = copy.copy(args1)
    args2.epochs = 2.0
    args2.resume_from_checkpoint = "auto"
    monkeypatch.setattr(project_train, "parse_args", lambda: args2)
    project_train.main()

    cfg, sel = verify_selection(run)
    assert cfg["global_step"] == 4 and sel["global_step"] == 4
    assert cfg["resumed_from"] is not None and "checkpoint-2" in cfg["resumed_from"]
    assert cfg["adapter"]["effective_scaling"] == 4.0  # alpha=16 / k=4
    assert (run / "history.jsonl").is_file() and len((run / "history.jsonl").read_text().splitlines()) >= 2


def test_crlf_line_endings_on_readme_do_not_break_cross_os_verification(tmp_path):
    run = tmp_path / "run"
    adapter_dir = run / "best_adapter"
    adapter_dir.mkdir(parents=True)
    (adapter_dir / "adapter_model.bin").write_bytes(b"binary-weights")
    (adapter_dir / "adapter_config.json").write_bytes(
        b'{\n  "base_model_name_or_path": "FacebookAI/roberta-base",\n  "peft_type": "MELORA"\n}\n'
    )
    (adapter_dir / "README.md").write_bytes(b"---\nlibrary_name: peft\n---\n")
    cfg = {
        "model": "FacebookAI/roberta-base", "method": "melora", "primary_metric": "accuracy",
        "global_step": 5, "task": "sst2", "seed": 42, "model_revision": "a" * 40,
        "data": {"manifest_sha256": "fixture"},
    }
    (run / "resolved_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    seal_selection(run, {"best_checkpoint": "checkpoints/checkpoint-5", "best_metric": 0.9, "metric": "accuracy", "global_step": 5})

    # Convert LF -> CRLF in README.md and adapter_config.json (simulating Linux -> Windows transfer)
    for name in ("README.md", "adapter_config.json"):
        p = adapter_dir / name
        p.write_bytes(p.read_bytes().replace(b"\n", b"\r\n"))
    verify_selection(run)


def test_suite_skips_verified_completed_runs(tmp_path):
    bash = Path("C:/Program Files/Git/bin/bash.exe") if os.name == "nt" else Path(shutil.which("bash") or "/missing")
    if not bash.is_file():
        pytest.skip("Bash unavailable")
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    for name in ("run_glue_suite.sh", "run_main.sh"):
        shutil.copyfile(Path("scripts") / name, scripts / name)

    # Pre-populate one completed & sealed run: sst2-lora-s42
    done = tmp_path / "outputs" / "glue" / "pilot" / "sst2-lora-s42"
    (done / "best_adapter").mkdir(parents=True)
    (done / "best_adapter" / "adapter_model.bin").write_bytes(b"weights")
    (done / "best_adapter" / "adapter_config.json").write_text(
        json.dumps({"peft_type": "LORA", "base_model_name_or_path": "FacebookAI/roberta-base"})
    )
    (done / "resolved_config.json").write_text(
        json.dumps({"model": "FacebookAI/roberta-base", "method": "lora", "primary_metric": "accuracy", "global_step": 100})
    )
    seal_selection(done, {"best_metric": 0.85, "metric": "accuracy", "global_step": 100})

    real_py = Path(sys.executable).as_posix()
    repo_root = Path.cwd().as_posix()
    wrapper = tmp_path / "py-wrapper.sh"
    wrapper.write_text(
        f'#!/usr/bin/env bash\n'
        f'if [[ "$1" == "-m" && "$2" == "src.project_artifacts" ]]; then\n'
        f'  PYTHONPATH="{repo_root}" exec "{real_py}" "$@"\n'
        f'fi\n'
        f'printf "%s\\n" "$*" >> "$COMMAND_LOG"\n',
        encoding="utf-8",
    )
    wrapper.chmod(0o755)
    log = tmp_path / "calls.txt"
    res = subprocess.run(
        [str(bash), "scripts/run_glue_suite.sh", "pilot"],
        cwd=tmp_path,
        env={**os.environ, "PYTHON": str(wrapper), "COMMAND_LOG": str(log)},
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr
    assert "Skipping verified completed run" in res.stdout
    calls = log.read_text(encoding="utf-8").splitlines()
    # 8 total pilot jobs minus 1 pre-sealed job = 7 executed jobs
    assert len(calls) == 7
    assert not any("sst2-lora-s42" in c for c in calls)
