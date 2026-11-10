import hashlib
import json
import re
from types import SimpleNamespace

import numpy as np
import pytest
import torch


def manifest_fixture(tmp_path):
    (tmp_path / "lora_state.pt").write_bytes(b"local state bytes")
    manifest = {"schema": "idea_a_lora_artifact_v1", "base_model": "test/base", "base_revision": "a" * 40,
                "instruction": "query: ", "max_seq_length": 512, "normalize_embeddings": True,
                "lora": {"r": 16, "lora_alpha": 32, "lora_dropout": 0.05, "target_modules": ["q_proj"],
                         "task_type": "FEATURE_EXTRACTION", "inference_mode": False},
                "files": {"lora_state.pt": hashlib.sha256(b"local state bytes").hexdigest()}}
    (tmp_path / "artifact.json").write_text(json.dumps(manifest))
    return manifest


def test_artifact_requires_exact_base_revision_and_matching_files(tmp_path):
    from bank.idea_a_model import read_manifest
    m = manifest_fixture(tmp_path)
    assert read_manifest(tmp_path)["base_revision"] == "a" * 40
    (tmp_path / "lora_state.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="hash"):
        read_manifest(tmp_path)
    m["base_revision"] = None
    (tmp_path / "artifact.json").write_text(json.dumps(m))
    with pytest.raises(ValueError, match="revision"):
        read_manifest(tmp_path)


def test_artifact_rejects_paths_outside_its_directory(tmp_path):
    from bank.idea_a_model import read_manifest
    m = manifest_fixture(tmp_path)
    m["files"]["../outside"] = "0" * 64
    (tmp_path / "artifact.json").write_text(json.dumps(m))
    with pytest.raises(ValueError, match="path"):
        read_manifest(tmp_path)


def test_adapter_state_requires_exact_keys_shapes_and_finite_values():
    from bank.idea_a_model import install_lora_state
    model = torch.nn.Module()
    model.lora_A = torch.nn.Linear(2, 2, bias=False)
    model.base = torch.nn.Linear(2, 2, bias=False)
    target = torch.tensor([[1., 2.], [3., 4.]])
    install_lora_state(model, {"lora_A.weight": target})
    assert torch.equal(model.lora_A.weight, target)
    with pytest.raises(ValueError, match="keys"):
        install_lora_state(model, {"lora_other.weight": target})
    with pytest.raises(ValueError, match="shape"):
        install_lora_state(model, {"lora_A.weight": torch.ones(1, 2)})
    with pytest.raises(ValueError, match="finite"):
        install_lora_state(model, {"lora_A.weight": torch.full((2, 2), float("nan"))})


def test_reload_comparison_detects_shape_nan_and_changed_embeddings():
    from bank.idea_a_model import compare_embeddings
    expected = np.array([[1., 0.], [0., 1.]], dtype=np.float32)
    assert compare_embeddings(expected, expected.copy())["passed"] is True
    assert compare_embeddings(expected, expected[::-1])["passed"] is False
    assert compare_embeddings(expected, np.full_like(expected, np.nan))["passed"] is False
    assert compare_embeddings(expected, expected[:1])["passed"] is False


def test_selected_variant_must_be_trained_reloaded_and_finite(tmp_path):
    from bank.kernels.idea_a_lora import select_variant
    from bank.idea_a_model import file_hash
    for name, score, smoke in [("A", 0.8, False), ("B", 0.7, True)]:
        folder = tmp_path / name
        folder.mkdir()
        manifest_fixture(folder)
        (folder / "result.json").write_text(json.dumps({"status": "ok", "steps_done": 2, "nan": 0,
                                                         "adapter_changed": True, "val": {"ndcg5_L2": score}}))
        (folder / "reload_smoke.json").write_text(json.dumps({"passed": smoke, "artifact_sha256": file_hash(folder / "artifact.json")}))
    assert select_variant(tmp_path, ["A", "B"])["variant"] == "B"
    (tmp_path / "B" / "reload_smoke.json").write_text('{"passed":false}')
    with pytest.raises(ValueError, match="successful|reload"):
        select_variant(tmp_path, ["A", "B"])


@pytest.mark.parametrize("field,value", [("status", "error"), ("steps_done", 0), ("nan", 1), ("adapter_changed", False)])
def test_selection_rejects_failed_or_untrained_variant(tmp_path, field, value):
    from bank.idea_a_model import file_hash
    from bank.kernels.idea_a_lora import select_variant
    folder = tmp_path / "A"
    folder.mkdir()
    manifest_fixture(folder)
    result = {"status": "ok", "steps_done": 2, "nan": 0, "adapter_changed": True, "val": {"ndcg5_L2": 0.8}}
    result[field] = value
    (folder / "result.json").write_text(json.dumps(result))
    (folder / "reload_smoke.json").write_text(json.dumps({"passed": True, "artifact_sha256": file_hash(folder / "artifact.json")}))
    with pytest.raises(ValueError, match="successful"):
        select_variant(tmp_path, ["A"])


def test_cached_qwen_revision_survives_transformers_config_change():
    from bank.idea_a_model import resolve_base_revision
    from transformers import AutoConfig, AutoTokenizer
    revision = resolve_base_revision("Qwen/Qwen3-Embedding-0.6B", local_files_only=True)
    assert re.fullmatch(r"[0-9a-f]{40}", revision)
    config = AutoConfig.from_pretrained("Qwen/Qwen3-Embedding-0.6B", revision=revision, local_files_only=True)
    assert getattr(config, "_commit_hash", None) is None  # Transformers 5.22.1 deliberately discards this attribute.
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-Embedding-0.6B", revision=revision, local_files_only=True)
    assert tokenizer.encode("2x + 3 = 11")


def test_explicit_revision_export_and_adapter_recovery_on_metadata_failure(tmp_path, monkeypatch):
    from bank import idea_a_model as M
    from transformers import AutoConfig
    revision = M.resolve_base_revision("Qwen/Qwen3-Embedding-0.6B", local_files_only=True)

    class TinyHF(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lora_A = torch.nn.Linear(2, 2, bias=False)
            self.config = AutoConfig.from_pretrained("Qwen/Qwen3-Embedding-0.6B", revision=revision, local_files_only=True)
            self._hf_peft_config_loaded = True
            self.peft_config = {"default": SimpleNamespace(base_model_name_or_path=None, revision=None)}

        def active_adapters(self):
            return ["default"]

        def save_pretrained(self, folder, **kwargs):
            folder.mkdir()
            (folder / "adapter_config.json").write_text(json.dumps({"r": 2, "target_modules": ["q_proj"]}))
            torch.save(self.state_dict(), folder / "adapter_model.bin")

    class TinyModel:
        max_seq_length = 512

        def __init__(self):
            self.hf = TinyHF()
            self.tokenizer = self

        def __getitem__(self, index):
            return SimpleNamespace(auto_model=self.hf)

        def save_pretrained(self, folder):
            folder.mkdir()
            (folder / "tokenizer_config.json").write_text("{}")

        def encode(self, texts, **kwargs):
            return np.tile(np.array([[1., 0.]], dtype=np.float32), (len(texts), 1))

    original_version = M.importlib.metadata.version
    monkeypatch.setattr(M.importlib.metadata, "version", lambda name: "0.21.2" if name == "peft" else original_version(name))
    model = TinyModel()
    manifest = M.save_artifact(model, tmp_path / "ok", base_model="Qwen/Qwen3-Embedding-0.6B", base_revision=revision,
                               instruction="q: ", sample_texts=["q: a", "b"], provenance={})
    assert manifest["base_revision"] == revision
    assert M.read_manifest(tmp_path / "ok")["base_revision"] == revision
    with pytest.raises(ValueError, match="revision"):
        M.save_artifact(model, tmp_path / "failed", base_model="Qwen/Qwen3-Embedding-0.6B", base_revision="main",
                        instruction="q: ", sample_texts=["a"], provenance={})
    recovered = torch.load(tmp_path / "failed" / "lora_state.pt", weights_only=True)
    assert torch.equal(recovered["lora_A.weight"], model.hf.lora_A.weight)
    assert not (tmp_path / "failed" / "artifact.json").exists()


def test_restore_tokenizer_uses_real_st62_processor_interface(tmp_path):
    from bank.idea_a_model import restore_tokenizer
    from sentence_transformers.base.modules.transformer import Transformer
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-Embedding-0.6B", local_files_only=True)
    tokenizer.save_pretrained(tmp_path)
    # Exercise the real ST component's property interface without loading a second model's weights.
    module = Transformer.__new__(Transformer)
    torch.nn.Module.__init__(module)
    module.processor = tokenizer
    assert module.tokenizer is tokenizer
    restore_tokenizer([module], tmp_path)
    assert module.tokenizer is module.processor and module.tokenizer is not tokenizer
    assert module.tokenizer.encode("2x + 3 = 11") == tokenizer.encode("2x + 3 = 11")
    assert module.tokenizer.padding_side == "left"
