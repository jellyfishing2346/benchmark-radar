"""RobotAgentBench rows are grouped by evaluation condition, not by document (#1945).

catalog_reports builds each comparable group from [record, instrument,
protocol], and shared_average only joins values in one group. Rows from the
paper's Table 1 and from the later leaderboard run under the same conditions,
so which document a row came from, and which model it scores, stay out of
protocol.
"""

from pathlib import Path

import yaml

SCORES = yaml.safe_load(
    (Path(__file__).parents[1] / "data/benchmark_scores.yml").read_text(encoding="utf-8")
)
ROWS = [row for row in SCORES["results"] if row["benchmark_id"].startswith("robotagentbench")]
PAPER = "robotagentbench_paper_2610_34649v1"
LEADERBOARD = "robotagentbench_leaderboard_14eb98c"


def _group(model, benchmark_id):
    [row] = [r for r in ROWS if r["model"] == model and r["benchmark_id"] == benchmark_id]
    return row["source_id"], (row["instrument"], row["protocol"])


def test_the_same_condition_from_paper_and_leaderboard_shares_a_group():
    # Codex, C/C/C: GPT-6 Astra from the paper, GPT-6.2 Astra from the
    # leaderboard. Same for the Claude Code and Antigravity CLI pairs.
    pairs = [
        ("GPT-6 Astra", "GPT-6.2 Astra"),
        ("Claude Opus 5.5", "Claude Fable 5.2"),
        ("Gemini 4 Argon", "Gemini 4 Carbon"),
    ]
    for benchmark_id in ("robotagentbench", "robotagentbench_open_ended"):
        for paper_model, leaderboard_model in pairs:
            paper_source, paper_group = _group(paper_model, benchmark_id)
            board_source, board_group = _group(leaderboard_model, benchmark_id)
            assert (paper_source, board_source) == (PAPER, LEADERBOARD)
            assert paper_group == board_group, (benchmark_id, paper_model, leaderboard_model)


def test_a_different_condition_keeps_its_own_group():
    # The RSI run and the learned-policy configurations changed what was run.
    _, plain = _group("GPT-6 Astra", "robotagentbench")
    _, rsi = _group("GPT-6 Astra (10 RSI rounds)", "robotagentbench")
    _, hybrid = _group("GPT-6 Astra + InternVLA-A1.5 (C/H/C)", "robotagentbench")
    assert len({plain, rsi, hybrid}) == 3


def test_no_protocol_names_its_model_or_its_document():
    # A learned policy inside a harness ("Codex with InternVLA-A1.5") is a
    # condition; the model the row scores is not.
    for row in ROWS:
        scored = row["model"].split(" (")[0].split(" + ")[0]
        assert scored not in row["protocol"], row["model"]
        assert "Table 1" not in row["protocol"] and "leaderboard" not in row["protocol"]
