"""Load and verify a locally exported Idea A LoRA artifact, without implicit downloads.

python -m bank.idea_a_model verify ARTIFACT_DIR --device cuda
Add --allow-download only when obtaining the recorded base-model revision is intended.
This module is copied into each artifact and can also be run directly there.
"""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import re
import shutil
import sys


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_base_revision(base_model: str, revision: str | None = None, *, local_files_only: bool = False) -> str:
    """Resolve once before loading; Transformers 5.22 no longer stores config._commit_hash."""
    from huggingface_hub import resolve_revision
    resolved = resolve_revision(base_model, revision=revision, local_files_only=local_files_only).resolved
    if not re.fullmatch(r"[0-9a-f]{40}", str(resolved)):
        raise ValueError("could not resolve an exact base-model revision before training")
    return resolved


def read_manifest(folder: Path) -> dict:
    folder = Path(folder).resolve()
    m = json.loads((folder / "artifact.json").read_text(encoding="utf-8"))
    if m.get("schema") != "idea_a_lora_artifact_v1":
        raise ValueError("unknown model artifact schema")
    if not re.fullmatch(r"[0-9a-f]{40}", str(m.get("base_revision", ""))):
        raise ValueError("exact base revision is required")
    if not m.get("base_model") or not isinstance(m.get("instruction"), str) or m.get("max_seq_length", 0) < 1:
        raise ValueError("missing model/input configuration")
    if m.get("base_dtype", "float32") not in {"float16", "bfloat16", "float32"}:
        raise ValueError("unsupported recorded base dtype")
    if "lora_state.pt" not in m.get("files", {}):
        raise ValueError("missing adapter hash")
    for relative, expected in m["files"].items():
        path = (folder / relative).resolve()
        if not path.is_relative_to(folder):
            raise ValueError("artifact path escapes its directory")
        if not path.is_file() or file_hash(path) != expected:
            raise ValueError(f"artifact hash mismatch: {relative}")
    return m


def install_lora_state(hf, state: dict) -> None:
    """Exact adapter-only load; missing base weights are expected, missing adapters are not."""
    import torch
    expected = {k: v for k, v in hf.state_dict().items() if "lora_" in k}
    if not expected or set(state) != set(expected):
        raise ValueError("adapter keys do not match the configured model")
    for key, value in state.items():
        if not isinstance(value, torch.Tensor) or value.shape != expected[key].shape:
            raise ValueError(f"adapter shape mismatch: {key}")
        if not torch.isfinite(value).all():
            raise ValueError(f"adapter contains non-finite values: {key}")
    result = hf.load_state_dict(state, strict=False)
    if result.unexpected_keys or any("lora_" in key for key in result.missing_keys):
        raise ValueError("adapter keys were not fully loaded")


def restore_tokenizer(model, folder: Path) -> None:
    """Restore a text tokenizer through ST 6.2's writable processor, not its read-only tokenizer property."""
    from transformers import AutoTokenizer
    model[0].processor = AutoTokenizer.from_pretrained(str(folder), local_files_only=True, padding_side="left")


def load_model(folder: Path, device: str = "cpu", *, local_files_only: bool = True):
    """Recreate the trained ST base revision/configuration and load every adapter tensor."""
    import torch
    from peft import LoraConfig
    from sentence_transformers import SentenceTransformer
    folder = Path(folder)
    m = read_manifest(folder)
    for name in ("sentence-transformers", "transformers", "peft", "huggingface-hub"):
        expected = m.get("versions", {}).get(name)
        if expected is not None and importlib.metadata.version(name) != expected:
            raise ValueError(f"install recorded {name} version {expected} before loading")
    model = SentenceTransformer(m["base_model"], revision=m["base_revision"], device=device,
                                local_files_only=local_files_only,
                                model_kwargs={"dtype": getattr(torch, m.get("base_dtype", "float16" if device.startswith("cuda") else "float32"))},
                                processor_kwargs={"padding_side": "left"})
    model.max_seq_length = m["max_seq_length"]
    restore_tokenizer(model, folder / "tokenizer")
    config = LoraConfig.from_pretrained(str(folder / "adapter"), local_files_only=True)
    config.inference_mode = True
    model.add_adapter(config)
    hf = model[0].auto_model
    # Training casts LoRA matrices to fp32 while the frozen GPU backbone is fp16.
    for name, parameter in hf.named_parameters():
        if "lora_" in name:
            parameter.data = parameter.data.float()
    state = torch.load(folder / "lora_state.pt", map_location="cpu", weights_only=True)
    install_lora_state(hf, state)
    model.eval()
    return model, m


def compare_embeddings(expected, actual) -> dict:
    import numpy as np
    e, a = np.asarray(expected, dtype=np.float64), np.asarray(actual, dtype=np.float64)
    if e.shape != a.shape or e.ndim != 2 or not e.shape[0] or not np.isfinite(e).all() or not np.isfinite(a).all():
        return {"passed": False, "reason": "shape or non-finite embeddings"}
    error = float(np.max(np.abs(e - a)))
    cosines = np.clip(np.sum(e * a, axis=1) / np.maximum(np.linalg.norm(e, axis=1) * np.linalg.norm(a, axis=1), 1e-12), -1., 1.)
    passed = bool(np.allclose(e, a, atol=1e-3, rtol=1e-3) and float(cosines.min()) >= 0.9999)
    return {"passed": passed, "max_abs_error": error, "min_cosine": float(cosines.min()),
            "atol": 1e-3, "rtol": 1e-3, "minimum_cosine": 0.9999, "n_inputs": len(e)}


def save_artifact(model, folder: Path, *, base_model: str, base_revision: str, instruction: str,
                  sample_texts: list[str], provenance: dict) -> dict:
    """Runtime export called while the trained model is still alive; fresh-process verification follows."""
    import numpy as np
    import torch
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    hf = model[0].auto_model
    state = {k: v.detach().cpu() for k, v in hf.state_dict().items() if "lora_" in k}
    if not state or any(not torch.isfinite(v).all() for v in state.values()):
        raise ValueError("missing or non-finite trained adapter")
    torch.save(state, folder / "lora_state.pt")
    # Preserve trained work even if a later configuration/export API fails. This receipt is never readiness evidence.
    (folder / "adapter_recovery.json").write_text(json.dumps({
        "status": "adapter_checkpoint_only_not_a_ready_artifact", "base_model": base_model,
        "base_revision": base_revision, "lora_state_sha256": file_hash(folder / "lora_state.pt"),
        "provenance": provenance}, indent=1), encoding="utf-8")
    if not re.fullmatch(r"[0-9a-f]{40}", str(base_revision)):
        raise ValueError("exact pinned base-model revision is required for artifact export")
    hf.config.to_json_file(folder / "base_config.json")
    model.tokenizer.save_pretrained(folder / "tokenizer")
    if not getattr(hf, "_hf_peft_config_loaded", False):
        raise ValueError("adapter export refused: HF model does not report a PEFT adapter")
    peft_config = hf.peft_config[hf.active_adapters()[0]]
    peft_config.base_model_name_or_path = base_model
    peft_config.revision = base_revision
    hf.save_pretrained(folder / "adapter", safe_serialization=True)
    lora_config = json.loads((folder / "adapter" / "adapter_config.json").read_text(encoding="utf-8"))
    (folder / "reload_inputs.json").write_text(json.dumps(sample_texts, ensure_ascii=False), encoding="utf-8")
    with torch.no_grad():
        expected = model.encode(sample_texts, batch_size=2, normalize_embeddings=True, convert_to_numpy=True)
    if not np.isfinite(expected).all():
        raise ValueError("non-finite export reference embeddings")
    np.save(folder / "reload_expected.npy", np.asarray(expected, dtype=np.float32))
    shutil.copy2(Path(__file__), folder / "idea_a_model.py")
    (folder / "INFERENCE.md").write_text(
        "# Idea A trained adapter\n\n"
        "Install the exact package versions in artifact.json. The recorded base-model revision is required; "
        "its weights are not bundled. The default loader only reads the local Hugging Face cache.\n\n"
        "```python\nfrom pathlib import Path\nfrom idea_a_model import load_model\n"
        "model, metadata = load_model(Path('.'), device='cuda')\n"
        "documents = model.encode(['document text'], normalize_embeddings=True)\n"
        "queries = model.encode([metadata['instruction'] + 'query text'], normalize_embeddings=True)\n```\n\n"
        "For an explicitly intended base download, pass local_files_only=False. "
        "Run `python idea_a_model.py verify . --device cuda` to compare fresh reload embeddings with "
        "the saved training-process reference. Plain problem text is used; figure descriptions are not appended.\n",
        encoding="utf-8")
    paths = [folder / name for name in ("lora_state.pt", "base_config.json", "reload_inputs.json", "reload_expected.npy", "idea_a_model.py", "INFERENCE.md")]
    paths += [p for sub in ("adapter", "tokenizer") for p in (folder / sub).rglob("*") if p.is_file()]
    manifest = {"schema": "idea_a_lora_artifact_v1", "base_model": base_model, "base_revision": base_revision,
                "base_dtype": str(next(hf.parameters()).dtype).removeprefix("torch."),
                "lora": lora_config, "max_seq_length": model.max_seq_length, "instruction": instruction,
                "normalize_embeddings": True, "versions": {p: importlib.metadata.version(p) for p in ("torch", "transformers", "peft", "sentence-transformers", "huggingface-hub")},
                "files": {p.relative_to(folder).as_posix(): file_hash(p) for p in paths}, "provenance": provenance,
                "reload_state": "unverified_until_reload_smoke_passes", "base_weights_included": False}
    (folder / "artifact.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    return manifest


def verify(folder: Path, device: str = "cpu", *, local_files_only: bool = True) -> dict:
    import numpy as np
    folder = Path(folder)
    receipt = {"kind": "fresh_process_reload", "passed": False, "device": device, "loader_sha256": file_hash(Path(__file__))}
    try:
        model, _ = load_model(folder, device, local_files_only=local_files_only)
        texts = json.loads((folder / "reload_inputs.json").read_text(encoding="utf-8"))
        actual = model.encode(texts, batch_size=2, normalize_embeddings=True, convert_to_numpy=True)
        receipt.update(compare_embeddings(np.load(folder / "reload_expected.npy"), actual))
        receipt["artifact_sha256"] = file_hash(folder / "artifact.json")
    except Exception as error:
        receipt["error"] = repr(error)[:1000]
    try:
        import psutil
        memory = psutil.Process().memory_info()
        receipt["peak_rss_bytes"] = getattr(memory, "peak_wset", memory.rss)
    except ImportError:
        pass
    (folder / "reload_smoke.json").write_text(json.dumps(receipt, indent=1), encoding="utf-8")
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["verify"])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--allow-download", action="store_true")
    args = parser.parse_args()
    result = verify(args.folder, args.device, local_files_only=not args.allow_download)
    print(json.dumps(result))
    sys.exit(0 if result["passed"] else 1)
