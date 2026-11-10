"""Provenance-preserving crop/full-page inputs for offline experiments.

python -m bank.source_context
Does not change rankings, infer task goals or call a model. Full-page context
can resolve shared instructions absent from a target crop.
"""
import base64
import hashlib
import json
from pathlib import Path
from uuid import UUID

from pilot import config as C


def context_bundle(item: dict, bank_dir: Path) -> dict:
    item_id, workbook = str(UUID(item["id"])), str(UUID(item["workbookId"]))
    page = item["page"]
    if type(page) is not int or page < 0:
        raise ValueError("problem page must be a nonnegative integer")
    bank_dir = Path(bank_dir)

    def source(path):
        if not path.is_file() or path.stat().st_size == 0:
            return None
        raw = path.read_bytes()
        return {"path": str(path.resolve()), "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}

    crop = source(bank_dir / "crops" / f"{item_id}.webp")
    full_page = source(bank_dir / "pages" / f"{workbook}_{page:04d}.webp")
    status = "target_crop_missing" if crop is None else ("crop_and_page_available" if full_page else "crop_only_page_missing")
    return {"item_id": item_id, "workbook_id": workbook, "problem_page_index": page,
            "question_number": str(item.get("number") or ""), "status": status,
            "crop": crop, "full_page": full_page, "goal_inferred": False,
            "context_completeness": "unverified",
            "provenance_note": "Page availability is not evidence that shared instructions or dependencies have been extracted."}


def message_blocks(bundle: dict) -> list[dict]:
    """Model-ready inputs; target first, full page only for inherited context.

    No answer, solution, grades, model predictions or neighboring-task text is
    copied from the item table. Existing source bytes must still match hashes.
    """
    if bundle["crop"] is None:
        raise ValueError("target crop is missing; full page alone does not identify the target")
    blocks = [{"type": "text", "text": (
        f'TARGET item {bundle["item_id"]}, question identifier {bundle["question_number"]}. '
        "The first image identifies the target problem. The second image, when present, is the original problem page. "
        "Use the page only to recover the target's shared instruction, referenced figure or preceding subparts. "
        "Do not replace the target with a neighboring question. If the goal or required dependency remains unclear, "
        "mark the input incomplete instead of inventing it. Page availability alone does not establish completeness.") }]
    for label in ("crop", "full_page"):
        source = bundle[label]
        if source is None:
            continue
        raw = Path(source["path"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != source["sha256"]:
            raise ValueError(f"{label} source changed since bundle creation")
        blocks += [{"type": "text", "text": "TARGET CROP:" if label == "crop" else "ORIGINAL PAGE — CONTEXT ONLY:"},
                   {"type": "image", "source": {"type": "base64", "media_type": "image/webp", "data": base64.b64encode(raw).decode("ascii")}}]
    return blocks


def main() -> None:
    import polars as pl
    root, bank = C.ROOT, C.ROOT / "data/bank"
    items = pl.read_parquet(bank / "items.parquet").to_dicts()
    dna_ids = set(pl.read_parquet(bank / "dna/dna.parquet")["id"].to_list())
    by_id = {r["id"]: r for r in items}
    audit_path = root / "results/pilot/certificate_candidate_audit.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    samples = [context_bundle(by_id[r["id"]], bank) for r in audit["observed_cases"]]
    crop_ok = page_ok = both_ok = dna_both_ok = 0
    unique_pages = set()
    for row in items:
        crop = bank / "crops" / f'{row["id"]}.webp'
        page = bank / "pages" / f'{row["workbookId"]}_{row["page"]:04d}.webp'
        c = crop.is_file() and crop.stat().st_size > 0
        p = page.is_file() and page.stat().st_size > 0
        crop_ok += c
        page_ok += p
        both_ok += c and p
        dna_both_ok += c and p and row["id"] in dna_ids
        if p:
            unique_pages.add(str(page))
    recovered = []
    for case in audit["observed_cases"]:
        recovery = case.get("context_recovery")
        if recovery:
            bundle = next(b for b in samples if b["item_id"] == case["id"])
            if bundle["full_page"] is None or bundle["full_page"]["sha256"] != recovery["source_sha256"]:
                raise ValueError("context recovery source does not match the item page")
            recovered.append({"item_id": case["id"], "crop_complete": case["image_complete"],
                              "recovery": recovery, "cached_role_confirmed_by_page": True})
    report = {"status": "input_provenance_experiment_not_retrieval_evaluation", "model_calls": 0,
              "bank_items": len(items), "crop_available": crop_ok, "page_available": page_ok,
              "both_available": both_ok, "unique_available_problem_pages": len(unique_pages),
              "dna_profiled_items": len(dna_ids), "dna_items_with_crop_and_page": dna_both_ok,
              "visually_audited_items": len(samples), "manually_recovered_shared_instructions": recovered,
              "samples": samples, "production_changed": False,
              "source_sha256": {str(p.relative_to(root)).replace("\\", "/"): hashlib.sha256(p.read_bytes()).hexdigest()
                                for p in [bank / "items.parquet", bank / "dna/dna.parquet", audit_path, Path(__file__)]},
              "limitations": ["Source availability is not an automatic completeness classifier.",
                              "Two recovered instructions are manually observed, not inferred for the whole bank.",
                              "The page confirms cached task roles in those cases; they are not demonstrated hallucinations.",
                              "No claim about retrieval precision, intended-strategy similarity or 90% follows.",
                              "Full pages can contain unrelated questions; target binding and model use need separate testing.",
                              "Extra image inference cost and latency have not been measured."]}
    out = root / "results/pilot/source_context_audit"
    out.with_suffix(".json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = ["# Контекст исходной задачи", "", "Готовится вход модели: исходный crop идентифицирует задачу, полная страница восстанавливает общую инструкцию. Цель автоматически не назначается; отсутствие контекста остаётся неизвестностью.", "",
             f"Банк: {len(items)} задач; crop доступен у {crop_ok}, полная страница — у {page_ok}, оба источника — у {both_ok}. Это доступность файлов, не подтверждённая полнота всех условий.", "",
             f"Среди {len(dna_ids)} задач с DNA-профилем оба источника доступны у {dna_both_ok}. Это позволяет проверять восстановление контекста без повторного скачивания страниц.", "",
             "## Проверенные случаи", ""]
    for row in recovered:
        rr = row["recovery"]
        lines += [f'- {row["item_id"]}: crop неполный; на исходной странице подтверждена инструкция «{rr["instruction_ru"]}».', ""]
    lines += ["В этих двух случаях сохранённая моделью цель оказалась верной. Дефект исходного crop — потеря общей инструкции; обвинение в галлюцинации цели не подтверждено. Сохраняются обе версии источника и SHA.", "",
              "Функция message_blocks() выдаёт изображения в порядке target crop → full page context, не включает DB answer или судейские метки и проверяет неизменность источников. Production не переключается на этот экспериментальный вход.", "",
              "Полная страница сама по себе не доказывает, что модель правильно связала инструкцию с задачей. Проверка использования контекста, стоимость дополнительных изображений и влияние на поиск ещё не измерены. Это не результат точности 90%.", ""]
    out.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("bank_items", "crop_available", "page_available", "both_available", "unique_available_problem_pages")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
