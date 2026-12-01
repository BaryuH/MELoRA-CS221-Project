"""Exercise adapter and active classifier updates and checkpoint roundtrips on CPU."""
import copy

import pytest
import torch
from peft import LoraConfig, MELoraConfig, PeftModel, TaskType, get_peft_model, get_peft_model_state_dict
from transformers import RobertaConfig, RobertaForSequenceClassification


@pytest.mark.parametrize("method", ["lora", "melora"])
def test_classifier_and_adapter_train_and_reload(method, tmp_path):
    torch.manual_seed(42)
    config = RobertaConfig(vocab_size=101, hidden_size=16, num_hidden_layers=1,
                           num_attention_heads=2, intermediate_size=32,
                           max_position_embeddings=32, num_labels=2)
    backbone = RobertaForSequenceClassification(config)
    original = copy.deepcopy(backbone)
    args = dict(target_modules=["query", "value"], lora_dropout=0.0,
                bias="none", task_type=TaskType.SEQ_CLS)
    if method == "melora":
        adapter = MELoraConfig(r=[2, 2], lora_alpha=[4, 4], mode="me", **args)
    else:
        adapter = LoraConfig(r=2, lora_alpha=4, **args)
    model = get_peft_model(backbone, adapter)
    for name, parameter in model.named_parameters():
        if ".original_module." in name:
            parameter.requires_grad_(False)
    base_weight = model.base_model.model.roberta.embeddings.word_embeddings.weight
    base_before = base_weight.detach().clone()
    head = model.base_model.model.classifier.modules_to_save["default"].out_proj.weight
    head_before = head.detach().clone()
    batch = {"input_ids": torch.tensor([[0, 5, 6, 2], [0, 7, 8, 2]]),
             "attention_mask": torch.ones(2, 4, dtype=torch.long),
             "labels": torch.tensor([0, 1])}
    model.eval()
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=0.01)
    model(**batch).loss.backward()
    assert head.grad is not None and torch.count_nonzero(head.grad)
    assert any(p.grad is not None and torch.count_nonzero(p.grad) for n, p in model.named_parameters() if "lora_B" in n)
    optimizer.step()
    torch.testing.assert_close(base_weight, base_before, rtol=0, atol=0)
    assert not torch.equal(head, head_before)
    with torch.no_grad():
        expected = model(**batch).logits
    model.save_pretrained(tmp_path)
    restored = PeftModel.from_pretrained(original, tmp_path)
    restored.eval()
    expected_adapter = {k: v for k, v in get_peft_model_state_dict(model).items() if "lora_" in k}
    restored_adapter = {k: v for k, v in get_peft_model_state_dict(restored).items() if "lora_" in k}
    assert expected_adapter.keys() == restored_adapter.keys()
    for key in expected_adapter:
        torch.testing.assert_close(restored_adapter[key], expected_adapter[key], rtol=0, atol=0)
    with torch.no_grad():
        actual = restored(**batch).logits
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
