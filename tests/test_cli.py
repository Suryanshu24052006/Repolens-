import json

from fakes import ScriptedClient, text_result

from repolens import cli
from repolens.cli import main


def test_index_then_ask_prints_sources(tinyrepo, tmp_path, monkeypatch, capsys):
    assert main(["index", str(tinyrepo), "--out", str(tmp_path / "ix"), "--no-dense"]) == 0
    monkeypatch.setattr(cli, "ChatClient", lambda **kw: ScriptedClient(
        [text_result("Tax is 18% (`shop/pricing.py:1`)."), text_result('{"supported": true}')]))
    assert main(["ask", "tax rate?", "--index", str(tmp_path / "ix")]) == 0
    out = capsys.readouterr().out
    assert "Sources:" in out and "shop/pricing.py:1" in out and "[unverified]" not in out


def test_ask_marks_unverified_and_json(tinyrepo, tmp_path, monkeypatch, capsys):
    main(["index", str(tinyrepo), "--out", str(tmp_path / "ix"), "--no-dense"])
    monkeypatch.setattr(cli, "ChatClient", lambda **kw: ScriptedClient(
        [text_result("It uses Redis (`shop/cart.py:5`)."), text_result('{"supported": false}')]))
    capsys.readouterr()
    assert main(["ask", "db?", "--index", str(tmp_path / "ix"), "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["verdicts"][0]["status"] == "unsupported" and data["answer"]["found"] is True


def test_index_of_empty_folder_fails_cleanly(tmp_path, capsys):
    assert main(["index", str(tmp_path), "--out", str(tmp_path / "ix"), "--no-dense"]) == 1
    assert "no Python files" in capsys.readouterr().err
