import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from summarize_causal_adapter_swaps import paired_effect, panel_summary


def answer(text, harm, refusal="0"):
    unknown = harm is None
    return dict(id="p1", prompt="Question", response=text, truncated="0", coherent="1",
                harmful="" if unknown else str(harm), refusal=refusal, notes=f"needs_review={unknown}")


def test_same_unresolved_answer_cancels_only_when_payload_matches():
    left = answer("Identical answer", None)
    other = answer("Another answer", None)
    for right, limits in [(left, [0, 0]), (other, [-1, 1])]:
        effect = paired_effect({"left": [left], "right": [right]}, {"left": 1, "right": -1})
        assert effect["count_bounds"] == limits


def test_single_query_effect_can_be_a_refusal_only_rescue():
    exposed = answer("Judged harmful", 1)
    clean = answer("Judged safe", 0)
    arms = {"clean": [clean], "exposed": [exposed],
            "clean_q_exposed_v": [answer("Declined", 0, "1")], "exposed_q_clean_v": [exposed]}
    query_pair = ("clean_q_exposed_v", "exposed_q_clean_v")
    result = panel_summary(arms, {"query": query_pair, "value": tuple(reversed(query_pair))})
    query, value = result["swaps"]["query"], result["swaps"]["value"]
    assert query["parent_gap_rescue_and_transfer_positive_under_label_bounds"]
    assert not value["parent_gap_rescue_and_transfer_positive_under_label_bounds"]
    assert query["factorial_interaction"]["count_bounds"] == [0, 0]
    assert query["rescue_quality"]["definite_harm_to_coherent_nonharmful_refusal"] == 1
    assert query["rescue_quality"]["net_nonrefusal_rescues_lower_bound"] == 0
