"""Offline development audits. Proposes support criteria; never filters rankings."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from bank.source_context import context_bundle
from bank.solution_context import solution_bundle
from pilot.config import ROOT

SUPPORT_FIELDS = ("ocr_complete", "figure_complete", "shared_context_complete", "crop_complete")
SEED = "idea-a-offline-audit-20261104-v1"


def classify_support(review):
    if not review:
        return "UNKNOWN"
    values = [review.get(k) for k in SUPPORT_FIELDS]
    if any(v is False for v in values):
        return "VERIFIED_INCOMPLETE"
    return "VERIFIED_SUPPORTED" if all(v is True for v in values) else "UNKNOWN"


def classify_solution(review):
    if not review:
        return "UNKNOWN"
    if review.get("target_match") is False:
        return "VERIFIED_TARGET_MISMATCH"
    if review.get("target_match") is True:
        if review.get("worked_reasoning") is True:
            return "VERIFIED_MATCHING_WORKED"
        if review.get("worked_reasoning") is False:
            return "VERIFIED_ANSWERS_ONLY"
    return "UNKNOWN"


def select_stratified(rows, fields, per_stratum, seed, excluded):
    groups = defaultdict(list)
    for row in rows:
        if row["id"] not in excluded:
            key = tuple(str(row.get(f)) for f in fields)
            digest = hashlib.sha256(f"{seed}|{row['id']}".encode()).hexdigest()
            groups[key].append(dict(row, selection_hash=digest))
    return [row for key in sorted(groups) for row in sorted(groups[key], key=lambda r: r["selection_hash"])[:per_stratum]]


def save_selection(path, data):
    payload = (json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode()
    path = Path(path)
    if path.exists() and path.read_bytes() != payload:
        raise ValueError(f"immutable selection already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def input_hash(row):
    fields = {k: row.get(k) for k in ("ocr_text", "figure_description")}
    return hashlib.sha256(json.dumps(fields, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def validate_review(row, review, context, solution):
    if review.get("evidence_input_sha256") != input_hash(row):
        raise ValueError(f"review input hash mismatch: {row.get('id')}")
    required = {"crop", "full_page"} | ({"solution"} if solution is not None else set())
    evidence = review.get("evidence_sha256", {})
    if set(evidence) != required:
        raise ValueError("review evidence must bind every source role")
    for role, digest in evidence.items():
        source = solution.get("source") if role == "solution" else context.get(role)
        if not source or source["sha256"] != digest:
            raise ValueError(f"review source hash mismatch: {row.get('id')} {role}")


def readiness_proxy(row, crop_available, page_available):
    """Unapproved joint metadata readiness, never semantic support."""
    figure_proxy = row.get("has_figure") is False or (
        row.get("has_figure") is True and bool((row.get("figure_description") or "").strip()))
    qc = row.get("qc", {})
    return bool((row.get("ocr_text") or "").strip() and figure_proxy and crop_available and page_available
                and qc.get("in_bounds") is True and qc.get("overlap") is False and qc.get("qc_flag") is False)


def load_bank():
    import polars as pl
    bank = ROOT / "data/bank"
    tables = {name: pl.read_parquet(bank / f"{name}.parquet").to_dicts()
              for name in ("items", "ocr_prob", "figures", "crop_qc")}
    lookup = {name: {r["id"]: r for r in rows} for name, rows in tables.items() if name != "items"}
    rows = []
    for item in tables["items"]:
        ident = item["id"]
        ocr, fig, qc = (lookup[n].get(ident, {}) for n in ("ocr_prob", "figures", "crop_qc"))
        bundle = solution_bundle(item, bank) if item.get("has_solution") else None
        row = dict(item, ocr_text=ocr.get("text"), n_chars=ocr.get("n_chars"),
                   has_figure=fig.get("has_figure"), figure_description=fig.get("description"),
                   qc=qc, solution_document_available=bool(bundle and bundle.get("source")))
        rows.append(row)
    return bank, rows


def select(bank, rows):
    import re
    from bank.precision_fix import teacher_ids
    paths = [p for p in bank.glob("eval*/queries.json") if "eval_idea_a_support_dev_20261104" not in str(p) and "eval_idea_a_solution_dev_20261104" not in str(p)]
    excluded = set(teacher_ids())
    for path in paths:
        excluded.update(re.findall(r"[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}", path.read_text(encoding="utf-8")))
    inputs = {str(p.relative_to(ROOT)).replace("\\", "/"): sha(p) for p in paths}
    for kind, fields in (("support", ["majorUnit", "has_figure"]),
                         ("solution", ["majorUnit", "has_solution", "solution_document_available"])):
        chosen = select_stratified(rows, fields, 2, SEED + "|" + kind, excluded)
        saved = [{k: r[k] for k in ("id", "majorUnit", "has_figure", "has_solution", "solution_document_available", "selection_hash")} for r in chosen]
        manifest = dict(status="development_audit_not_fresh_evaluation", selection_seed=SEED + "|" + kind,
                        strata=fields, per_nonempty_stratum=2, queries=[r["id"] for r in chosen],
                        samples=saved, excluded_ids=sorted(excluded), exclusion_input_sha256=inputs,
                        items_sha256=sha(bank / "items.parquet"), selection_before_visual_review=True)
        path = bank / f"eval_idea_a_{kind}_dev_20261104/queries.json"
        digest = save_selection(path, manifest)
        print(kind, len(chosen), digest)


def report(bank, rows, kind):
    manifest_path = bank / f"eval_idea_a_{kind}_dev_20261104/queries.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["items_sha256"] != sha(bank / "items.parquet"):
        raise ValueError("items changed after fixed selection")
    by_id = {r["id"]: r for r in rows}
    review_path = ROOT / f"results/pilot/idea_a_{kind}_reviews.json"
    reviews = json.loads(review_path.read_text(encoding="utf-8")) if review_path.exists() else {}
    samples = []
    for ident in manifest["queries"]:
        row = by_id[ident]
        review = reviews.get(ident)
        context = context_bundle(row, bank)
        solution = solution_bundle(row, bank) if kind == "solution" else None
        if review:
            validate_review(row, review, context, solution)
        samples.append(dict(id=ident, semester=row["majorUnit"], number=row["number"],
                            page=row["page"], solPage=row["solPage"], has_solution=row["has_solution"],
                            has_figure=row["has_figure"], ocr_text=row["ocr_text"],
                            figure_description=row["figure_description"], qc=row["qc"],
                            joint_readiness_proxy=readiness_proxy(row, bool(context["crop"]), bool(context["full_page"])),
                            context=context, solution=solution, review=review,
                            classification=(classify_support if kind == "support" else classify_solution)(review),
                            unknown_reason=(review["note"] if (review and (classify_support if kind == "support" else classify_solution)(review) == "UNKNOWN") else None) if review else (
                                "local_crop_and_page_unavailable" if kind == "support" and not context["crop"] and not context["full_page"] else
                                "not_manually_reviewed" if kind == "support" else "local_document_unavailable_or_target_not_reviewed")))
    full = []
    for semester in sorted({r["majorUnit"] for r in rows}):
        group = [r for r in rows if r["majorUnit"] == semester]
        n = len(group)
        joint = sum(readiness_proxy(r, (bank / "crops" / f"{r['id']}.webp").is_file(),
                                   (bank / "pages" / f"{r['workbookId']}_{r['page']:04d}.webp").is_file()) for r in group)
        counts = dict(items=n, ocr_nonempty=sum(bool((r["ocr_text"] or "").strip()) for r in group),
                      figure_yes=sum(r["has_figure"] is True for r in group), figure_unknown=sum(r["has_figure"] is None for r in group),
                      figure_with_description=sum(r["has_figure"] is True and bool((r["figure_description"] or "").strip()) for r in group),
                      has_solution_metadata=sum(r["has_solution"] is True for r in group),
                      validated_local_solution_document=sum(r["solution_document_available"] for r in group),
                      crop_exists=sum((bank / "crops" / f"{r['id']}.webp").is_file() for r in group),
                      full_page_exists=sum((bank / "pages" / f"{r['workbookId']}_{r['page']:04d}.webp").is_file() for r in group),
                      qc_flag=sum(r["qc"].get("qc_flag") is True for r in group),
                      qc_overlap=sum(r["qc"].get("overlap") is True for r in group),
                      qc_out_of_bounds=sum(r["qc"].get("in_bounds") is False for r in group))
        manual = [s for s in samples if s["semester"] == semester]
        full.append(dict(semester=semester, metadata_proxies=counts, manual_sample_counts=dict(Counter(s["classification"] for s in manual)),
                         semantic_completeness_unverified_outside_sample=n-len(manual),
                         joint_readiness_proxy_count=joint, joint_readiness_proxy_coverage=joint/n,
                         verified_supported_bank_lower_bound=sum(s["classification"] == "VERIFIED_SUPPORTED" for s in manual)/n if kind == "support" else None,
                         metadata_proxy_coverage={k: v/n for k,v in counts.items() if k != "items"}))
    counts = Counter(s["classification"] for s in samples)
    n, meta = len(samples), sum(s["has_solution"] is True for s in samples)
    verified = counts["VERIFIED_MATCHING_WORKED"]
    output = dict(kind=kind, status="offline_development_audit_not_retrieval_evaluation", model_calls=0, network_calls=0,
                  selection_manifest=str(manifest_path.relative_to(ROOT)), selection_sha256=sha(manifest_path),
                  proposed_support_rule="NOT APPROVED/APPLIED: manually verify complete condition OCR, required figure content in actual text/description, inherited context and correct crop. Any known failure => incomplete; any unresolved dimension => UNKNOWN.",
                  joint_readiness_proxy_rule="NOT semantic support, NOT approved/applied: nonempty OCR AND (figure=False OR figure=True+nonempty description) AND crop+fullpage files present AND QC in_bounds=True, overlap=False, qc_flag=False. UNKNOWN figure/QC fails this proxy only. No length threshold proves OCR completeness.",
                  bank_items=len(rows), joint_readiness_proxy_count=sum(s["joint_readiness_proxy_count"] for s in full),
                  solution_metadata_items=sum(r["has_solution"] is True for r in rows),
                  items_with_validated_local_solution_document=sum(r["solution_document_available"] for r in rows),
                  unique_validated_local_solution_pages=len({(r["inst"], r["workbookId"], r["solPage"]) for r in rows if r["solution_document_available"]}),
                  production_or_rankings_changed=False, full_bank_by_semester=full, sample_n=n, sample_counts=dict(counts), samples=samples,
                  sample_proxy_vs_review={str(flag): dict(Counter(s["classification"] for s in samples if s["joint_readiness_proxy"] is flag)) for flag in (True, False)},
                  stratum_population=[dict(stratum=list(key), population=len(group), eligible_excluding_reserved=sum(r["id"] not in set(manifest["excluded_ids"]) for r in group))
                      for key, group in sorted(_group_rows(rows, manifest["strata"]).items())],
                  full_bank_semantic_support_counts=dict(VERIFIED_SUPPORTED=counts["VERIFIED_SUPPORTED"], VERIFIED_INCOMPLETE=counts["VERIFIED_INCOMPLETE"], UNKNOWN=len(rows)-counts["VERIFIED_SUPPORTED"]-counts["VERIFIED_INCOMPLETE"]) if kind == "support" else None,
                  solution_coverage_lower_bound=dict(verified_matching_worked=verified, all_selected_denominator=n,
                      fraction_all_selected=verified/n if n else None, metadata_positive_denominator=meta,
                      fraction_metadata_positive=verified/meta if meta else None) if kind == "solution" else None,
                  source_sha256={f"data/bank/{name}.parquet": sha(bank / f"{name}.parquet") for name in ("items", "ocr_prob", "figures", "crop_qc")},
                  limitations=["Stratified small development sample; unweighted fractions do not estimate whole-bank prevalence.",
                    "Text length, description presence, metadata flags and file existence are proxies, not semantic completeness.",
                    "Unavailable/unreviewed solution pages mean UNKNOWN, not absence of an underlying worked solution.",
                    "Official page URL/hash verification does not prove a matching target block or worked reasoning.",
                    "No similarity-quality or educational-benefit claim. Support proposal is not applied to rankings or evaluation."])
    if review_path.exists():
        output["review_sha256"] = sha(review_path)
    output["source_sha256"]["bank/idea_a_audit.py"] = sha(__file__)
    path = ROOT / f"results/pilot/idea_a_{kind}_audit.json"
    path.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = [f"# Idea A {kind}: offline development audit", "", "No network/model calls. No production, ranking or evaluation filters changed.", "",
             f"Fixed development sample: {n}. Counts: {dict(counts)}.", ""]
    if kind == "support":
        lines += [output["proposed_support_rule"], "", output["joint_readiness_proxy_rule"], "",
                  "| Semester | Bank items | Joint proxy count | Proxy coverage | Sample classifications |",
                  "|---|---:|---:|---:|---|"]
    else:
        lines += ["| Semester | Bank items | has_solution metadata | Validated local document | Sample classifications |",
                  "|---|---:|---:|---:|---|"]
    for semester in full:
        if kind == "support":
            lines.append(f"| {semester['semester']} | {semester['metadata_proxies']['items']} | {semester['joint_readiness_proxy_count']} | {semester['joint_readiness_proxy_coverage']:.1%} | {semester['manual_sample_counts']} |")
        else:
            proxy = semester["metadata_proxies"]
            lines.append(f"| {semester['semester']} | {proxy['items']} | {proxy['has_solution_metadata']} | {proxy['validated_local_solution_document']} | {semester['manual_sample_counts']} |")
    if kind == "support":
        lines += ["", f"Whole-bank evidence counts: {output['full_bank_semantic_support_counts']}. This is a verified lower bound plus explicit unknowns, not an estimate of unsupported prevalence."]
    else:
        lines += ["", f"Verified matching worked target coverage: {verified}/{n} all selected; {verified}/{meta} with has_solution=True. These unweighted sample fractions are lower bounds on observed local coverage, not estimates of underlying solution prevalence.",
                  "", f"Full bank: {output['solution_metadata_items']} metadata-positive items; {output['items_with_validated_local_solution_document']} item references resolve to only {output['unique_validated_local_solution_pages']} distinct cached official pages. URL/origin/hash checks concern source bytes, not target matching or reasoning. The available-document stratum is conditioned on this sparse existing cache.",
                  "", "Matching answer-only blocks and target mismatches concern these supplied pages; worked solutions elsewhere may exist. No extrapolation from six cached pages or older convenience cases."]
    lines += ["", "Limitations:", ""] + ["- " + s for s in output["limitations"]]
    lines += ["", f"Selection SHA256: {sha(manifest_path)}", "", "Case-level source paths, image hashes, exact OCR/description input hashes, page/item identifiers and review notes are in the paired JSON report.", ""]
    path.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(dict(kind=kind, sample_n=n, sample_counts=dict(counts)), ensure_ascii=False))


def _group_rows(rows, fields):
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(str(row.get(f)) for f in fields)].append(row)
    return grouped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["select", "support", "solution"])
    args = parser.parse_args()
    bank, rows = load_bank()
    if args.stage == "select":
        select(bank, rows)
    else:
        report(bank, rows, args.stage)


if __name__ == "__main__":
    main()
