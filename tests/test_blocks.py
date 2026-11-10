from pilot import blocks as B

URL = B.sol_url("I", "W", 5)


def _item(number="21", answer="[MCQ5]", sol=5):
    return dict(id="x", inst="I", workbookId="W", number=number, answer=answer, solPage=sol)


def test_mcq_circled_in_first_lines():
    assert B.verify("[MCQ5]", "21 ⑤ 15") == "mcq"
    assert B.verify("[MCQ5]", "21 ④ 15\n설명") == "none"
    assert B.verify("[MCQ2], [MCQ4]", "7 ② ④") == "mcq"
    assert B.verify("[MCQ2], [MCQ4]", "7 ②\n설명") == "none"


def test_strict_latex_roots():
    blk = r"12 $x = -2 \pm \sqrt{3}$ 이다."
    assert B.verify(r"$x=-2\pm\sqrt{3}$", blk) == "strict"


def test_tokens_multiple_roots():
    assert B.verify("x=7, 11", "5 x=7 또는 x=11") == "tokens"
    assert B.verify("x=7, 11", "5 x=7 이다") == "none"
    assert B.verify("3, 4", "5 3 그리고 4") == "none"  # no token of length >= 2


def test_two_same_number_blocks_one_verified_is_linked():
    ocr = {URL: {"L": "21 ④ 12\n풀이 x^2=4 이므로 x=2 이다 그래서 답은 다르다 길게 설명한다 설명 설명 설명", "R": "21 ⑤ 15\n"
                      "이차방정식의 근을 구하면 x=3\n판별식을 이용하여 D=b^2-4ac 를 계산한다\n따라서 답은 ⑤"}}
    row = B.link_item(_item(), ocr)
    assert row["status"] == "linked" and row["n_same_number"] == 2 and row["side"] == "R" and row["verify"] == "mcq"


def test_answer_only_block():
    ocr = {URL: {"L": "21 ⑤ 15\n", "R": ""}}
    row = B.link_item(_item(), ocr)
    assert row["status"] == "linked_answer_only" and row["answer_only"]


def test_ambiguous_missing_unverified():
    ocr = {URL: {"L": "21 ⑤ 1\n근의 공식으로 x=1 이므로 값은 1 이다 정답", "R": "21 ⑤ 2\n전혀 다른 풀이 x=2 이므로 값은 2 이다 정답"}}
    assert B.link_item(_item(), ocr)["status"] == "ambiguous"
    assert B.link_item(_item(number="99"), ocr)["status"] == "missing"
    assert B.link_item(_item(answer="[MCQ1]"), ocr)["status"] == "unverified"


def test_identical_verified_blocks_prefer_offset0():
    txt = "21 ⑤ 15\n풀이 x=3 이므로 근을 구하면 값이 정해진다\nx^2=9 이므로 양변에 근호를 씌운다"
    ocr = {URL: {"L": txt}, B.sol_url("I", "W", 6): {"L": txt}}
    row = B.link_item(_item(), ocr)
    assert row["status"] == "linked" and row["offset"] == 0


def test_rubric_steps():
    blk = "3 답\n① 근 구하기 2점\n② 식 세우기 3점\n③ x=2"
    assert B.rubric_steps(blk) == ["근 구하기 2점".rsplit(" ", 1)[0], "식 세우기 3점".rsplit(" ", 1)[0]]


def test_superscript_and_parent_fallback_and_mcq_tail():
    assert B.verify("$-5a^2+17ab$", "0457 = -5a²+17ab") == "strict"
    assert B.verify("[MCQ3]", "7 풀이\n따라서 ③") == "mcq"
    ocr = {URL: {"L": "12 (1) x=3\n(2) 답은 x=10 이므로 값을 구한다\n그러므로 계산하면 10 이다"}}
    row = B.link_item(_item(number="12-2", answer="10"), ocr)
    assert row["via_parent"] and row["status"] in ("linked", "linked_answer_only")
    assert not B.link_item(_item(number="12-2", answer="1"), ocr)["via_parent"]  # 1-char answers never use the parent


def test_four_digit_numbers_split():
    ocr = {URL: {"L": "0403 풀이 x=5\n더 쓴다\n0404 다음"}}
    assert B.link_item(_item(number="0403", answer="5"), ocr)["n_same_number"] == 1
