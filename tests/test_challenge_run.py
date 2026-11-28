import json

import pytest

from ran_agent.challenge import run


@pytest.mark.parametrize(
    ("candidate_rows", "missing_row"),
    [
        ("C01_mean_Mbps,\nC01_status,\n", "C01_trace"),
        ("C01_mean_Mbps,\nC01_trace,\n", "C01_status"),
        ("C01_unexpected,\nC01_status,\nC01_trace,\n", "C01_mean_Mbps"),
    ],
)
def test_runner_rejects_incomplete_problem_template_before_simulating(
    tmp_path, monkeypatch, capsys, candidate_rows, missing_row,
):
    problems = tmp_path / "problems.json"
    problems.write_text(json.dumps([
        {"id": "C01", "question": "Run baseline.", "output_fields": ["mean_Mbps"], "max_runs": 1},
    ]))
    sample = tmp_path / "sample.csv"
    sample.write_text("ID,Value\n" + candidate_rows + "C02_mean_Mbps,\nC02_status,\nC02_trace,\n")
    workspaces = tmp_path / "workspaces.json"
    workspaces.write_text('{"C01":"mock-workspace"}')
    output = tmp_path / "submission.csv"
    monkeypatch.setenv("GIULIA_API_KEY", "mock-giulia-key")

    def unexpected_agent(*args, **kwargs):
        pytest.fail(f"Agent started before checking for {missing_row}")

    monkeypatch.setattr(run, "GiuliaAgent", unexpected_agent)
    with pytest.raises(SystemExit) as error:
        run.main([
            "--problems-file", str(problems), "--sample", str(sample),
            "--workspaces", str(workspaces), "--output", str(output),
        ])
    assert error.value.code == 2
    assert missing_row in capsys.readouterr().err
    assert not output.exists()
