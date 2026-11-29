from __future__ import annotations

from nba_prophet.console import ConsoleProgress, FanoutProgress


def test_console_progress_renders_bar_and_completion(capsys) -> None:
    reporter = ConsoleProgress("TEST", width=8)

    reporter("Fetched 2/4 games")
    reporter.done("Finished")

    output = capsys.readouterr().out
    assert "TEST: [####....]  50% Fetched 2/4 games" in output
    assert "TEST: Finished (" in output


def test_console_progress_throttles_ratio_updates(capsys) -> None:
    reporter = ConsoleProgress("TEST")

    reporter("Step 1/2")
    reporter("Step 2/2")
    reporter("Plain update")

    output = capsys.readouterr().out
    assert "Step 1/2" in output
    assert "Step 2/2" not in output
    assert "TEST: Plain update" in output


def test_fanout_progress_reaches_both_reporters(capsys) -> None:
    seen: list[str] = []
    reporter = FanoutProgress(ConsoleProgress("SYNC"), seen.append)

    reporter("Loading results...")
    reporter.done("Done")

    assert seen == ["Loading results...", "Done"]
    output = capsys.readouterr().out
    assert "SYNC: Loading results..." in output
    assert "SYNC: Done (" in output
