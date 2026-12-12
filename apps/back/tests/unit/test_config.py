"""Hard constraint: per-step model settings fall back to the global AGENT_* / JUDGER_*."""

from app.core.config import Settings
from app.core.paths import ENV_PATH

STEPS = ["ARTICLE_EVENT_GROUPING", "EVENT_RESOLUTION", "EVENT_SUMMARY", "EVENT_KEYWORD_MATCHING"]


def _settings(**overrides) -> Settings:
    return Settings(_env_file=None, **overrides)


def test_steps_fall_back_to_global_agent_and_judger():
    s = _settings(AGENT_SOURCE="openai", AGENT_MODEL="agent-m", JUDGER_SOURCE="ollama", JUDGER_MODEL="judge-m")
    for step in STEPS:
        assert getattr(s, f"{step}_AGENT_SOURCE") == "openai"
        assert getattr(s, f"{step}_AGENT_MODEL") == "agent-m"
        assert getattr(s, f"{step}_JUDGER_SOURCE") == "ollama"
        assert getattr(s, f"{step}_JUDGER_MODEL") == "judge-m"


def test_step_override_wins_over_global():
    s = _settings(AGENT_SOURCE="deepseek", AGENT_MODEL="global", EVENT_SUMMARY_AGENT_MODEL="special")
    assert s.EVENT_SUMMARY_AGENT_MODEL == "special"
    assert s.EVENT_SUMMARY_AGENT_SOURCE == "deepseek"
    assert s.EVENT_RESOLUTION_AGENT_MODEL == "global"


def test_settings_load_from_apps_back_env():
    assert ENV_PATH.name == ".env"
    assert ENV_PATH.parent.name == "back"
    assert Settings.model_config["env_file"] == ENV_PATH


def test_chat_steps_fall_back_to_globals():
    s = Settings(_env_file=None, AGENT_SOURCE="deepseek", AGENT_MODEL="m", JUDGER_SOURCE="ollama", JUDGER_MODEL="j")
    assert (s.CHAT_AGENT_SOURCE, s.CHAT_AGENT_MODEL) == ("deepseek", "m")
    assert (s.CHAT_INTEREST_JUDGER_SOURCE, s.CHAT_JUDGER_MODEL) == ("ollama", "j")
    assert s.CHAT_BUILDS_PER_USER_PER_DAY == 3 and s.INTEREST_HALF_LIFE_DAYS == 30
    assert s.DIGEST_SERVICE_TOKEN is None and s.SMTP_PORT == 587
