from experiments import analyze_inheritance as first
from experiments import compare_inheritance as review


def test_agreement_preserves_the_original_scores():
    for kind, field, count, kappa in [
        ("questions", "uptake", 121, 0.737),
        ("programs", "operation", 138, 0.787),
    ]:
        left, right = first.ratings(kind), review.second_sheet(kind)
        result = review.agreement(
            [(v[field], right[k][field]) for k, v in left.items()]
        )
        assert result["n"] == 144
        assert result["same"] == count
        assert round(result["kappa"], 3) == kappa
    assert review.agreement([("no", "no")] * 2)["kappa"] is None


def test_cross_packet_outcomes_respect_independent_permutations():
    rows = []
    for n, arm in enumerate("ABCD"):
        for i in range(3):
            row_id = n * 3 + i
            rows.append(
                {
                    "question": row_id,
                    "program": 11 - row_id,
                    "parent": "p",
                    "arm": arm,
                    "uptake": "clear" if row_id == 0 else "partial",
                    "original_operation": "local_repair",
                    "operation": "restoration" if row_id == 0 else "local_repair",
                }
            )
    questions = {
        r["question"]: {"uptake": r["uptake"], "other_issue": ""} for r in rows
    }
    programs = {r["program"]: {"operation": r["operation"]} for r in rows}
    result = review.compare(rows, questions, programs)
    assert result["operation"]["same"] == 11
    assert result["operation_corrected"]["same"] == 12
    assert result["opus"]["A"]["clear_restoration"] == 1
    assert result["both"]["A"]["clear_restoration"] == 0
    assert result["opus_clear_vs_B"]["A"]["difference_pp"] == 33.33
