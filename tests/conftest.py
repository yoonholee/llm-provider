"""Every test gets its own store, caps file, and empty secrets file, so keys come from the environment."""

import pytest


@pytest.fixture(autouse=True)
def isolated_store(tmp_path, monkeypatch):
    secrets = tmp_path / "secrets.env"
    secrets.write_text("")
    caps = tmp_path / "caps.toml"
    caps.write_text(
        "".join(
            f"[keys.{name}]\ndaily_usd = 1000\n\n"
            for name in (
                "OPENAI_API_KEY",
                "GEMINI_API_KEY",
                "ANTHROPIC_API_KEY",
                "TOGETHER_API_KEY",
                "SAMBANOVA_API_KEY",
                "OPENROUTER_API_KEY",
                "XAI_API_KEY",
            )
        )
    )
    import os

    for name in list(os.environ):
        if name.endswith(("_API_KEY", "_KEYS")) or "_API_KEY_" in name:
            monkeypatch.delenv(name)
    monkeypatch.setenv("LLM_DB", str(tmp_path / "llm.db"))
    monkeypatch.setenv("LLM_CAPS", str(caps))
    monkeypatch.setenv("LLM_SECRETS_FILE", str(secrets))
    monkeypatch.setenv("LLM_RUN", "test")
    for name in (
        "OPENAI_API_KEY",
        "GEMINI_API_KEY",
        "ANTHROPIC_API_KEY",
        "TOGETHER_API_KEY",
    ):
        monkeypatch.setenv(name, f"test-{name.lower()}")
    return tmp_path
