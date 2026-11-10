"""CPU prompt/packing contract; no model downloads or accelerator imports."""

import importlib
import json
from pathlib import Path
import subprocess
import sys

import pytest


def kernel():
    try:
        return importlib.import_module("bank.kernels.strictqwen")
    except ModuleNotFoundError as exc:
        if exc.name == "bank.kernels.strictqwen":
            pytest.fail("StrictQwen formatter has not been implemented")
        raise


class CharacterTokenizer:
    """Exact reversible characters; special yes/no handling tests label checks."""

    unk_token_id = -1

    def encode(self, text, add_special_tokens=False):
        assert add_special_tokens is False
        if text == "yes":
            return [1000001]
        if text == "no":
            return [1000002]
        return [ord(character) for character in text]

    def decode(self, ids, **kwargs):
        return "".join("yes" if token == 1000001 else "no" if token == 1000002 else chr(token) for token in ids)

    def convert_tokens_to_ids(self, token):
        return {"yes": 1000001, "no": 1000002}.get(token, -1)


def pair(index=0, qid="query-identifier-not-a-feature"):
    return {"pair_id": f"pair-{index}", "qid": qid, "cid": f"candidate-id-{index}",
            "query": {"statement": "Query statement x+1=2", "profile": "Query decisive move: substitute"},
            "candidate": {"statement": "Candidate statement y+2=5", "profile": "Candidate decisive move: substitute"}}


def job():
    return {"pairs": [pair()], "model_id": "Qwen/Qwen3-Reranker-4B", "model_revision": "a"*40,
            "max_length": 1536, "batch_size": 2, "budget_s": 1500,
            "modes": ["statement_profile", "profile_only"], "heads": ["strict", "method", "clone"]}


def test_official_prompt_wrapper_and_distinct_head_instructions_are_present():
    k, tok = kernel(), CharacterTokenizer()
    packed = k.pack_pair(tok, pair(), "statement_profile", 1536)
    for head in ("strict", "method", "clone"):
        text = tok.decode(packed[head]["input_ids"])
        assert text.startswith('<|im_start|>system\nJudge whether the Document meets the requirements')
        assert '<Instruct>: '+k.HEAD_INSTRUCTIONS[head] in text
        assert '\n<Query>: ' in text and '\n<Document>: ' in text
        assert text.endswith('<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n')
        assert pair()["qid"] not in text and pair()["cid"] not in text
    assert "NOT a copy" in k.HEAD_INSTRUCTIONS["strict"]
    assert "are allowed" in k.HEAD_INSTRUCTIONS["method"]
    assert "Merely sharing" in k.HEAD_INSTRUCTIONS["clone"]


def test_primary_contains_both_statement_and_profile_but_secondary_only_profile():
    k, tok, p = kernel(), CharacterTokenizer(), pair()
    primary = tok.decode(k.pack_pair(tok, p, "statement_profile", 1536)["method"]["input_ids"])
    secondary = tok.decode(k.pack_pair(tok, p, "profile_only", 1536)["method"]["input_ids"])
    for side in ("query", "candidate"):
        assert p[side]["statement"] in primary
        assert p[side]["profile"] in primary and p[side]["profile"] in secondary
        assert p[side]["statement"] not in secondary


def test_long_fields_preserve_both_sides_and_identical_features_across_heads():
    k, tok, p = kernel(), CharacterTokenizer(), pair()
    for side, tag in (("query", "Q"), ("candidate", "C")):
        p[side] = {"statement": f"{tag}STATSTART"+"s"*3000+f"{tag}STATEND",
                   "profile": f"{tag}PROFSTART"+"p"*3000+f"{tag}PROFEND"}
    packed = k.pack_pair(tok, p, "statement_profile", 1536)
    feature_texts = []
    for head in ("strict", "method", "clone"):
        row = packed[head]
        assert len(row["input_ids"]) <= 1536
        text = tok.decode(row["input_ids"])
        assert k.HEAD_INSTRUCTIONS[head] in text
        for tag in ("Q", "C"):
            for section in ("STAT", "PROF"):
                assert f"{tag}{section}START" in text and f"{tag}{section}END" in text
        assert all(field["truncated"] for field in row["packing"]["fields"].values())
        feature_texts.append(text.split("\n<Query>: ", 1)[1])
    assert feature_texts[0] == feature_texts[1] == feature_texts[2]


def test_short_query_budget_is_reassigned_to_long_candidate_without_silently_dropping_it():
    k, tok, p = kernel(), CharacterTokenizer(), pair()
    p["query"] = {"statement": "Q", "profile": "P"}
    p["candidate"] = {"statement": "CSTART"+"x"*5000+"CEND", "profile": "PROFILE"}
    packed = k.pack_pair(tok, p, "statement_profile", 1536)["strict"]
    fields = packed["packing"]["fields"]
    assert fields["query.statement"]["truncated"] is False
    assert fields["candidate.statement"]["allocated_tokens"] > fields["query.statement"]["allocated_tokens"]
    text = tok.decode(packed["input_ids"])
    assert "CSTART" in text and "CEND" in text


def test_too_small_budget_fails_instead_of_truncating_instruction_or_document():
    with pytest.raises(ValueError, match="budget"):
        kernel().pack_pair(CharacterTokenizer(), pair(), "statement_profile", 80)


def test_missing_features_are_flagged_and_not_filled_with_invented_math():
    k, p = kernel(), pair()
    p["candidate"]["statement"] = ""
    row = k.pack_pair(CharacterTokenizer(), p, "statement_profile", 1536)["strict"]
    assert row["packing"]["missing_fields"] == ["candidate.statement"]
    assert "[not provided]" in CharacterTokenizer().decode(row["input_ids"])


def test_official_yes_no_ids_are_verified_as_single_distinct_tokens():
    assert kernel().label_token_ids(CharacterTokenizer()) == {"yes": 1000001, "no": 1000002}
    broken = CharacterTokenizer()
    broken.convert_tokens_to_ids = lambda token: 7
    with pytest.raises(ValueError, match="yes/no"):
        kernel().label_token_ids(broken)


@pytest.mark.parametrize("mutate", [
    lambda j: j["pairs"][0].update(judge_grade=2),
    lambda j: j["pairs"][0]["candidate"].update(answer_ok=True),
    lambda j: j.update(batch_size=3),
    lambda j: j.update(max_length=4000),
    lambda j: j.update(budget_s=9999),
    lambda j: j.update(model_id="Qwen/Qwen3-Reranker-0.6B"),
    lambda j: j.update(model_revision="main"),
    lambda j: j.update(heads=["strict"]),
    lambda j: j.update(modes=["profile_only"]),
])
def test_job_rejects_label_features_and_unfrozen_or_unsafe_configuration(mutate):
    j = job()
    mutate(j)
    with pytest.raises(ValueError):
        kernel().validate_job(j)


def test_scheduler_yields_six_scores_per_pair_primary_first_and_query_balanced():
    k, j = kernel(), job()
    j["pairs"] = [pair(0, "a"), pair(1, "a"), pair(2, "b"), pair(3, "b")]
    k.validate_job(j)
    tasks = list(k.iter_packed_tasks(CharacterTokenizer(), j))
    assert len(tasks) == 24
    assert [tasks[index]["qid"] for index in (0, 3, 6, 9)] == ["a", "b", "a", "b"]
    assert all(task["mode"] == "statement_profile" for task in tasks[:12])
    assert all(task["mode"] == "profile_only" for task in tasks[12:])
    assert len({(task["pair_id"], task["mode"], task["head"]) for task in tasks}) == 24


def test_importing_kernel_does_not_import_torch_or_transformers():
    kernel()
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run([sys.executable, "-c",
        "import bank.kernels.strictqwen,sys; assert 'torch' not in sys.modules; assert 'transformers' not in sys.modules"],
        cwd=root, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
