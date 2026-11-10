from pilot.eval_heldout import method_p5_scores, summarise


def test_training_items_are_removed_from_candidate_lists():
    method_of = {"q": "A", "t1": "A", "t2": "A", "h1": "B", "h2": "A", "h3": "B", "h4": "B", "h5": "A"}
    ranked = {"q": ["t1", "t2", "h1", "h2", "h3", "h4", "h5"]}
    assert method_p5_scores(ranked, ["q"], method_of) == [3 / 5]  # t1,t2,h1,h2,h3 -> A,A,B,A,B
    # without t1,t2 the top-5 labelled are h1..h5 -> B,A,B,B,A -> 2/5 same-method
    assert method_p5_scores(ranked, ["q"], method_of, exclude={"t1", "t2"}) == [2 / 5]


def test_short_list_after_exclusion_uses_available_labelled_slots():
    method_of = {"q": "A", "t1": "A", "h1": "A"}
    assert method_p5_scores({"q": ["t1", "h1", "unlabelled"]}, ["q"], method_of, exclude={"t1"}) == [1.0]
    assert method_p5_scores({"q": ["t1"]}, ["q"], method_of, exclude={"t1"}) == [0.0]  # nothing left -> 0, no crash


def test_sc3_threshold_uses_stronger_baseline_plus_margin():
    s = summarise({"L_txt": [0.8] * 10, "Z_txt": [0.6] * 10, "C_co": [0.7] * 10})
    assert s["SC3"]["threshold"] == 0.75 and s["SC3"]["pass"] is True
    s = summarise({"L_txt": [0.74] * 10, "Z_txt": [0.6] * 10, "C_co": [0.7] * 10})
    assert s["SC3"]["pass"] is False
    assert abs(s["delta_L_txt_minus_C_co"]["delta"] - 0.04) < 1e-9
