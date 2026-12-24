from unittest.mock import patch

from app.run import main


def test_main_uses_cloud_run_port(monkeypatch):
    monkeypatch.setenv("PORT", "8080")
    with patch("app.run.uvicorn.run") as run:
        main()

    run.assert_called_once_with(
        "app.main:app",
        host="0.0.0.0",
        port=8080,
    )


def test_main_defaults_to_8080_when_port_unset(monkeypatch):
    monkeypatch.delenv("PORT", raising=False)
    with patch("app.run.uvicorn.run") as run:
        main()

    run.assert_called_once_with(
        "app.main:app",
        host="0.0.0.0",
        port=8080,
    )
