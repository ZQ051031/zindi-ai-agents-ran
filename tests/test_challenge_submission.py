import csv

import pytest

from ran_agent.challenge.submission import write_submission


def test_interrupted_submission_write_preserves_checkpoint(tmp_path, monkeypatch):
    sample = tmp_path / "sample.csv"
    sample.write_text("ID,Value\nC01_mean_Mbps,\nC01_status,\nC01_trace,\n")
    output = tmp_path / "submission.csv"
    write_submission(sample, output, {})
    checkpoint = output.read_bytes()
    writer = csv.writer

    class InterruptingWriter:
        def __init__(self, handle):
            self.writerow = writer(handle).writerow

        def writerows(self, rows):
            self.writerow(next(rows))
            raise KeyboardInterrupt

    monkeypatch.setattr(csv, "writer", InterruptingWriter)
    with pytest.raises(KeyboardInterrupt):
        write_submission(sample, output, {})
    assert output.read_bytes() == checkpoint
    assert set(tmp_path.iterdir()) == {sample, output}
