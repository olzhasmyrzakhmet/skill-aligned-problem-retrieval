"""Explicit official solution-document source; page linkage remains unverified."""
import base64
import hashlib
import json
import os
from pathlib import Path
import tempfile
import urllib.request
from uuid import UUID

from pilot import config as C

MAX_BYTES = 20 * 1024 * 1024
REFERENCE_FIELDS = {"inst", "workbookId", "solPage", "id", "number"}


def _uuid(value):
    if not isinstance(value, str):
        raise ValueError("source UUID must be a canonical string")
    normalized = str(UUID(value))
    if normalized != value.lower():
        raise ValueError("source UUID must be canonical")
    return normalized


def solution_reference(item: dict, bank_dir: Path) -> dict:
    """Build only an explicit solution URL and an institution-aware cache key."""
    if not isinstance(item, dict):
        raise ValueError("solution metadata must be an object")
    missing = [k for k in ("inst", "workbookId", "solPage", "id") if item.get(k) is None]
    if missing:
        return {"status": "missing_solution_metadata", "missing_fields": missing}
    page = item["solPage"]
    if type(page) is not int or page < 0:
        raise ValueError("solution page must be a nonnegative integer")
    number = item.get("number")
    if number is not None and (type(number) not in (str, int) or len(str(number)) > 128):
        raise ValueError("invalid question number")
    ref = {k: _uuid(item[k]) for k in ("inst", "workbookId", "id")}
    ref.update(solPage=page, number="" if number is None else str(number))
    bank_dir = Path(bank_dir).resolve()
    image = (bank_dir / "solution_pages" / ref["inst"] / ref["workbookId"] / f"{page:04d}.webp").resolve()
    if image.is_relative_to((bank_dir / "pages").resolve()):
        raise ValueError("solution cache cannot alias the problem-page cache")
    url = C.BASE_URL.format(inst=ref["inst"], wb=ref["workbookId"], kind="solution", n=page)
    return {"status": "solution_metadata_ready", "kind": "solution", "url": url,
            "item_reference": ref, "cache_root": str(bank_dir), "image_path": str(image),
            "origin_path": str(image.with_suffix(".origin.json"))}


def _valid_webp(data):
    if not 12 <= len(data) <= MAX_BYTES or data[:4] != b"RIFF" or data[8:12] != b"WEBP":
        raise ValueError("invalid or oversized solution WebP body")


def _unique_fields(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate solution origin field")
        result[key] = value
    return result


def solution_bundle(item: dict, bank_dir: Path) -> dict:
    """Load only a matching origin+image pair; never use the problem cache."""
    ref = solution_reference(item, bank_dir)
    bundle = {**ref, "source": None, "solution_link_verified": None, "contains_worked_reasoning": None}
    if ref["status"] == "missing_solution_metadata":
        return bundle
    image, origin_path = Path(ref["image_path"]), Path(ref["origin_path"])
    if not image.is_file() or not origin_path.is_file():
        return dict(bundle, status="solution_source_missing")
    origin_bytes = origin_path.read_bytes()
    try:
        origin = json.loads(origin_bytes, object_pairs_hook=_unique_fields)
        expected = {"schema_version", "kind", "url", "item_reference", "sha256", "bytes"}
        if not isinstance(origin, dict) or set(origin) != expected or type(origin["schema_version"]) is not int or origin["schema_version"] != 1:
            raise ValueError("invalid solution origin schema")
        if origin["kind"] != "solution" or origin["url"] != ref["url"] or set(origin["item_reference"]) != REFERENCE_FIELDS:
            raise ValueError("solution origin kind, URL or reference mismatch")
        original = solution_reference(origin["item_reference"], bank_dir)
        if original["status"] != "solution_metadata_ready" or any(original["item_reference"][k] != ref["item_reference"][k] for k in ("inst", "workbookId", "solPage")):
            raise ValueError("solution origin page mismatch")
        if type(origin["bytes"]) is not int or not 12 <= origin["bytes"] <= MAX_BYTES or image.stat().st_size != origin["bytes"]:
            raise ValueError("solution source size mismatch")
        data = image.read_bytes()
        _valid_webp(data)
        if hashlib.sha256(data).hexdigest() != origin["sha256"]:
            raise ValueError("solution source SHA mismatch")
    except (TypeError, KeyError, json.JSONDecodeError) as exc:
        raise ValueError("invalid solution origin manifest") from exc
    return dict(bundle, status="solution_document_available",
                origin_sha256=hashlib.sha256(origin_bytes).hexdigest(),
                source={"path": str(image), "sha256": origin["sha256"], "bytes": len(data)})


def _atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", suffix=".part", delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(data)
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def fetch_solution_page(item: dict, bank_dir: Path) -> dict:
    """One explicit bounded GET, or reuse an already verified local page."""
    ref = solution_reference(item, bank_dir)
    if ref["status"] == "missing_solution_metadata":
        return solution_bundle(item, bank_dir)
    image, origin_path = Path(ref["image_path"]), Path(ref["origin_path"])
    if image.exists() or origin_path.exists():
        bundle = solution_bundle(item, bank_dir)
        if bundle["source"] is None:
            raise ValueError("incomplete solution cache; refusing silent overwrite")
        return bundle
    request = urllib.request.Request(ref["url"], headers={"User-Agent": C.USER_AGENT})
    with urllib.request.urlopen(request, timeout=30) as response:
        if response.geturl() != ref["url"]:
            raise ValueError("solution request redirected to another source")
        data = response.read(MAX_BYTES + 1)
    _valid_webp(data)
    origin = {"schema_version": 1, "kind": "solution", "url": ref["url"],
              "item_reference": ref["item_reference"], "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
    _atomic(image, data)
    _atomic(origin_path, (json.dumps(origin, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8"))
    return solution_bundle(item, bank_dir)


def message_blocks(bundle: dict) -> list[dict]:
    """Encode the official document with an explicit unverified-link label."""
    if bundle.get("source") is None:
        raise ValueError("verified local solution-document source is missing")
    current = solution_bundle(bundle["item_reference"], Path(bundle["cache_root"]))
    if current["source"] != bundle["source"] or current.get("origin_sha256") != bundle.get("origin_sha256"):
        raise ValueError("solution source or origin changed after bundle creation")
    ref = current["item_reference"]
    text = (f"OFFICIAL SOLUTION-DOCUMENT PAGE; link and reasoning unverified. "
            f"Target item {ref['id']}, question identifier {ref['number']}. "
            "Confirm the target's matching block before using the page. It may contain answers only, unrelated sections or other questions. "
            "An official document page alone does not establish a worked solution or a verified target link.")
    data = Path(current["source"]["path"]).read_bytes()
    if hashlib.sha256(data).hexdigest() != current["source"]["sha256"]:
        raise ValueError("solution source changed before encoding")
    return [{"type": "text", "text": text},
            {"type": "image", "source": {"type": "base64", "media_type": "image/webp", "data": base64.b64encode(data).decode("ascii")}}]
