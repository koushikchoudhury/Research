import numpy as np

from bangla_ott.experiments.ab import (cuped_adjust, diff_in_means, sample_size_mean, sample_size_proportion,
                                       simulate_reco_ab, srm_check)
from bangla_ott.genai.assistant import WatchAssistant, detect_language, parse_intent
from bangla_ott.genai.llm import LLM
from bangla_ott.recsys.models import ContentKNN, Interactions


def test_power_formulas():
    n = sample_size_proportion(0.10, 0.01)
    assert 13_000 < n < 16_000
    assert sample_size_mean(100, 5, variance_reduction=0.5) < sample_size_mean(100, 5)


def test_cuped_reduces_variance():
    rng = np.random.default_rng(0)
    x = rng.gamma(2, 50, 5000)
    y = 0.8 * x + rng.normal(0, 20, 5000)
    _, vr = cuped_adjust(y, x)
    assert vr > 0.5


def test_srm_and_diff():
    assert srm_check(5000, 5050) > 0.05 and srm_check(5000, 6000) < 1e-6
    rng = np.random.default_rng(1)
    y = np.r_[rng.normal(10, 1, 400), rng.normal(11, 1, 400)]
    t = np.r_[np.zeros(400, bool), np.ones(400, bool)]
    r = diff_in_means(y, t)
    assert r["ci_low"] < 1.0 < r["ci_high"] and r["p_value"] < 0.001


def test_simulated_reco_ab(tables):
    r = simulate_reco_ab(tables["events"], true_lift=0.1, seed=1)
    assert r["cuped_variance_reduction"] > 0
    assert r["cuped"]["ci_high"] - r["cuped"]["ci_low"] < r["raw"]["ci_high"] - r["raw"]["ci_low"]


def test_intent_parsing():
    i = parse_intent("Bangladesh-er kono thriller series bolo")
    assert "thriller" in i.genres and i.origin == "BD" and i.kind == "series" and i.language == "bn_roman"
    j = parse_intent("আজ রাতে একটা ভূতের সিনেমা")
    assert "horror" in j.genres and j.kind == "film" and j.language == "bn"
    assert detect_language("something funny please") == "en"


def test_assistant_template_is_grounded(tables):
    data = Interactions.from_events(tables["events"], tables["users"], tables["catalog"])
    content = ContentKNN().fit(data)
    bot = WatchAssistant(tables["catalog"], content, llm=LLM("none"))
    res = bot.answer("একটা গোয়েন্দা সিরিজ")
    assert not res["used_llm"]
    assert all(t in res["reply"] for t in res["candidates"]["title_bn"])
    assert (res["candidates"]["kind"] == "series").all()
    # always answers in Bengali, one markdown list item per title, even for a Banglish / English question
    for q in ["notun bd thriller", "something funny for the family"]:
        r = bot.answer(q)
        assert r["reply"].startswith("আপনার জন্য") and r["reply"].count("\n- ") == len(r["candidates"])
    assert parse_intent("notun bd thriller").recent and parse_intent("notun bd thriller").origin == "BD"


def test_llm_failure_is_logged_not_shown(tables, capsys, monkeypatch):
    import bangla_ott.genai.llm as llm_mod

    class Bad:
        ok, status_code, url, text = False, 401, "https://openrouter.ai/api/v1/chat/completions", "No auth"

    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    monkeypatch.setattr(llm_mod.requests, "post", lambda *a, **kw: Bad())
    data = Interactions.from_events(tables["events"], tables["users"], tables["catalog"])
    bot = WatchAssistant(tables["catalog"], ContentKNN().fit(data), llm=LLM("openrouter"))
    r = bot.answer("bd thriller")
    assert "LLM" not in r["reply"] and "HTTP 401" in r["llm_error"]
    assert "HTTP 401" in capsys.readouterr().err


def test_gemini_uses_openai_compatible_endpoint(monkeypatch):
    import bangla_ott.genai.llm as llm_mod

    calls = {}

    class Resp:
        ok = True

        def json(self):
            return {"choices": [{"message": {"content": "ok"}}]}

    def fake_post(url, headers, json, timeout):
        calls.update(url=url, auth=headers.get("authorization"), model=json["model"])
        return Resp()

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(llm_mod.requests, "post", fake_post)
    out = LLM("gemini").chat([{"role": "user", "content": "hi"}], system="be brief")
    assert out == "ok"
    assert calls["url"] == "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
    assert calls["auth"] == "Bearer test-key" and calls["model"].startswith("gemini")
    assert "gemini" in llm_mod.available_providers()


def test_openrouter_and_daily_cap(monkeypatch):
    import pytest

    import bangla_ott.genai.llm as llm_mod

    urls = []

    class Resp:
        ok = True

        def json(self):
            return {"choices": [{"message": {"content": "ok"}}]}

    monkeypatch.setattr(llm_mod.requests, "post", lambda url, **kw: urls.append(url) or Resp())
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    monkeypatch.setenv("LLM_DAILY_LIMIT", "2")
    monkeypatch.setitem(llm_mod._usage, "day", None)
    bot = LLM("openrouter")
    assert bot.model == "openrouter/free"
    assert bot.chat([{"role": "user", "content": "a"}]) == "ok"
    assert bot.chat([{"role": "user", "content": "b"}]) == "ok"
    assert llm_mod.calls_left_today() == 0
    with pytest.raises(llm_mod.DailyLimitReached):
        bot.chat([{"role": "user", "content": "c"}])
    assert urls == ["https://openrouter.ai/api/v1/chat/completions"] * 2


def test_empty_llm_reply_falls_back(tables, monkeypatch):
    import bangla_ott.genai.llm as llm_mod

    sent = {}

    class Resp:
        ok = True

        def json(self):
            return {"model": "some/free-model", "choices": [{"message": {"content": None}, "finish_reason": "length"}]}

    def fake_post(url, headers, timeout, json):
        sent.update(json)
        return Resp()

    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    monkeypatch.setattr(llm_mod.requests, "post", fake_post)
    data = Interactions.from_events(tables["events"], tables["users"], tables["catalog"])
    bot = WatchAssistant(tables["catalog"], ContentKNN().fit(data), llm=LLM("openrouter"))
    r = bot.answer("ekta BD thriller")
    assert r["reply"].startswith("আপনার জন্য") and not r["used_llm"]
    assert "empty reply" in r["llm_error"] and "length" in r["llm_error"]
    # second attempt switched reasoning off
    assert sent["reasoning"] == {"enabled": False}


def test_retry_without_reasoning_recovers(monkeypatch):
    import bangla_ott.genai.llm as llm_mod

    bodies = []

    class Resp:
        ok = True

        def __init__(self, content, reason):
            self.payload = {"choices": [{"message": {"content": content}, "finish_reason": reason}]}

        def json(self):
            return self.payload

    def fake_post(url, headers, timeout, json):
        bodies.append(dict(json["reasoning"]))
        return Resp(None, "length") if len(bodies) == 1 else Resp("ঠিক আছে", "stop")

    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    monkeypatch.setitem(llm_mod._usage, "day", None)
    monkeypatch.setattr(llm_mod.requests, "post", fake_post)
    assert LLM("openrouter").chat([{"role": "user", "content": "hi"}]) == "ঠিক আছে"
    assert bodies == [{"effort": "low", "exclude": True}, {"enabled": False}]
    assert llm_mod.calls_left_today() == 39  # the retry is not counted twice


def test_tidy_reply():
    from bangla_ott.genai.assistant import tidy_reply

    one_line = "১. বলি (Boli) — প্রতিশোধের থ্রিলার। ২. পুরনো গান — বিপজ্জনকषড়যন্ত্রে আটকে পড়ে। ৩. কাইজার — খুনের রহস্য।"
    out = tidy_reply(one_line)
    assert out.count("\n- ") + out.startswith("- ") == 3
    assert "ষড়যন্ত্রে" in out and "ष" not in out
    assert "।" in out and "\u09e4" not in out  # the shared danda is left alone
    assert tidy_reply("- ক\n- খ") == "- ক\n- খ"  # already a list: unchanged


def test_llm_reply_always_lists_all_titles(tables, monkeypatch, capsys):
    import bangla_ott.genai.llm as llm_mod

    data = Interactions.from_events(tables["events"], tables["users"], tables["catalog"])
    bot = WatchAssistant(tables["catalog"], ContentKNN().fit(data), llm=LLM("openrouter"))
    cands, _ = bot.retrieve("ekta thriller")
    titles = list(cands["title_bn"])

    class Resp:
        ok = True

        def __init__(self, text):
            self.text_ = text

        def json(self):
            return {"choices": [{"message": {"content": self.text_}, "finish_reason": "stop"}]}

    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    monkeypatch.setitem(llm_mod._usage, "day", None)
    # LLM writes only 3 of 5, out of order, one with a different vowel sign and one by English name
    variant = titles[0].replace("ি", "ী") if "ি" in titles[0] else titles[0]
    text = ("দারুণ কিছু বেছে দিলাম:\n"
            f"- **{titles[2]}** — টানটান গল্প\n"
            f"- **{variant}** — রহস্যে ভরা\n"
            f"- **{cands['title'].iloc[3]}** — শেষ পর্যন্ত ধরে রাখবে")
    monkeypatch.setattr(llm_mod.requests, "post", lambda *a, **kw: Resp(text))
    r = bot.answer("ekta thriller")
    assert r["used_llm"]
    lines = [ln for ln in r["reply"].splitlines() if ln.startswith("- ")]
    assert len(lines) == 5 and r["reply"].startswith("দারুণ কিছু বেছে দিলাম:")
    assert "টানটান গল্প" in lines[2] and "রহস্যে ভরা" in lines[0] and "শেষ পর্যন্ত" in lines[3]
    assert titles[1] in lines[1] and titles[4] in lines[4]  # filled in from the template
    assert "covered 3 of 5" in capsys.readouterr().err  # only in the log
