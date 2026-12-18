import sys

import pytest

from alphajudge import cli


def test_aggregate_requires_summary_before_scoring(monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(cli, "process_many", lambda *a, **kw: calls.append(kw))
    monkeypatch.setattr(sys, "argv", ["alphajudge", "run", "--aggregate_report", "out.pdf"])
    with pytest.raises(SystemExit) as error:
        cli.main()
    assert error.value.code == 2
    assert "--aggregate_report requires --summary" in capsys.readouterr().err
    assert calls == []


def test_cache_and_structure_options_reach_scoring(monkeypatch):
    calls = []
    monkeypatch.setattr(cli, "process_many", lambda *a, **kw: calls.append(kw))
    monkeypatch.setattr(sys, "argv", ["alphajudge", "run", "--no-report",
                                   "--cache_validation", "content", "--af2_structure", "unrelaxed"])
    cli.main()
    assert calls[0]["cache_validation"] == "content"
    assert calls[0]["af2_structure"] == "unrelaxed"
    assert calls[0]["metascore_prior"] == pytest.approx(0.01)


def test_metascore_prior_option_reaches_scoring_and_validates_bounds(monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(cli, "process_many", lambda *a, **kw: calls.append(kw))
    monkeypatch.setattr(sys, "argv", ["alphajudge", "run", "--no-report", "--metascore_prior", "0.05"])
    cli.main()
    assert calls[0]["metascore_prior"] == pytest.approx(0.05)

    for bad in ("0", "1", "-0.1", "1.2", "nan"):
        monkeypatch.setattr(sys, "argv", ["alphajudge", "run", "--metascore_prior", bad])
        with pytest.raises(SystemExit) as error:
            cli.main()
        assert error.value.code == 2
        assert "--metascore_prior must lie strictly between 0 and 1" in capsys.readouterr().err
