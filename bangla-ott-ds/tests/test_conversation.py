"""Multi-turn behaviour of the 'Ki dekhbo?' conversation layer (no LLM)."""
import pytest

from bangla_ott.genai.assistant import WatchAssistant, parse_intent
from bangla_ott.genai.conversation import ChatState, Conversation
from bangla_ott.genai.llm import LLM
from bangla_ott.recsys.models import ContentKNN, Interactions


@pytest.fixture(scope="module")
def conv(tables):
    data = Interactions.from_events(tables["events"], tables["users"], tables["catalog"])
    return Conversation(WatchAssistant(tables["catalog"], ContentKNN().fit(data), llm=LLM("none")))


def run(conv, *messages):
    state, out = ChatState(), []
    for m in messages:
        r = conv.turn(m, state)
        state = r["state"]
        out.append(r)
    return out


def test_negation_picks_the_other_option():
    assert parse_intent("series na, film").kind == "film"
    assert parse_intent("kolkata na, bangladesh er").origin == "BD"
    assert set(parse_intent("mon kharap").genres) >= {"comedy", "family"}


def test_smalltalk_and_vague_requests(conv):
    hi, vague, thanks = run(conv, "hi", "ki dekhbo?", "dhonnobad")
    assert hi["type"] == "smalltalk" and hi["chips"] and hi["candidates"].empty
    assert vague["type"] == "ask" and "মুড" in vague["reply"]
    assert thanks["type"] == "smalltalk"


def test_more_excludes_what_was_shown(conv):
    first, more = run(conv, "ekta thriller", "aro dao")
    assert more["type"] == "list" and len(more["candidates"]) == 5
    assert not set(first["candidates"]["item_id"]) & set(more["candidates"]["item_id"])
    assert more["reply"].startswith("আরও কয়েকটা")


def test_refinement_keeps_genre_and_changes_format(conv, tables):
    first, films = run(conv, "ekta thriller series", "series na, film")
    assert films["state"].intent.genres == first["state"].intent.genres
    kinds = tables["catalog"].set_index("item_id").loc[films["candidates"]["item_id"], "kind"]
    assert (kinds == "film").all()


def test_question_about_a_title(conv, tables):
    r, more = run(conv, "Byomkesh kemon?", "aro")
    byomkesh = int(tables["catalog"].query("title == 'Byomkesh'")["item_id"].iloc[0])
    assert r["type"] == "title" and r["focus"] == byomkesh and "ব্যোমকেশ" in r["reply"]
    assert len(r["candidates"]) == 5 and byomkesh not in set(r["candidates"]["item_id"])
    assert more["type"] == "title" and not set(more["candidates"]["item_id"]) & set(r["candidates"]["item_id"])


def test_greeting_vs_title_named_hello(conv):
    greet, show = run(conv, "hello kemon acho", "Hello kemon?")
    assert greet["type"] == "smalltalk"
    assert show["type"] == "title" and "হ্যালো" in show["reply"]


def test_mood_chip_gives_a_list(conv):
    ask, chip = run(conv, "ki dekhbo?", "পারিবারিক")
    assert chip["type"] == "list" and "family" in chip["state"].intent.genres
