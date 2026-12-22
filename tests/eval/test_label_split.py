"""split_topics: which topics are for choosing the settings (dev) and which are for the final numbers (test).

split_topics(queries, seed) -> None, it writes dev or test in the split of every question

From every four topics, in the order they were written, a random one is dev. A topic is never in both.
A question that has a split keeps it for ever, or the final numbers would come from questions we have already looked at.
"""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest

from rag_fs.eval.label import split_topics
from rag_fs.models import GoldSpan, Query


def query(topic, kind="prose", split=""):
    span = GoldSpan(Path("a.txt"), 0, 4, text="text", sha256="abc")
    return Query(f"q-{topic}-{kind}", topic, kind, split, f"{kind} of {topic}", [span], "maria")


def topics(first, last):
    return [query(f"t{i:02d}", kind) for i in range(first, last + 1) for kind in ("prose", "lexical", "structured")]


# topic -> its split; it fails when a topic is in both, or has a question without a split
def splits(queries):
    found = {}
    for q in queries:
        assert q.split in ("dev", "test"), q.qid
        assert found.setdefault(q.topic_id, q.split) == q.split, f"{q.topic_id} is in both"
    return found


def split(queries, seed=14):
    split_topics(queries, seed)
    return splits(queries)


@pytest.mark.parametrize("seed", range(20))
def test_one_topic_of_every_four_is_dev(seed):
    found = list(split(topics(1, 12), seed).values())
    assert [found[i:i + 4].count("dev") for i in (0, 4, 8)] == [1, 1, 1]


# 1, 2 or 3 topics are left at the end
@pytest.mark.parametrize("last", [5, 6, 7])
def test_the_topics_that_are_left(last):
    left = [list(split(topics(1, last), seed).values())[4:].count("dev") for seed in range(60)]
    assert set(left) == {0, 1}


# no place in the four is preferred: each topic is dev in about 100 of 400 seeds
def test_the_choice_is_random():
    times = dict.fromkeys([f"t{i:02d}" for i in range(1, 9)], 0)
    for seed in range(400):
        for topic, name in split(topics(1, 8), seed).items():
            times[topic] += name == "dev"
    assert all(60 < count < 140 for count in times.values()), times


# or the split would follow a pattern, for example always the third of the four
def test_every_four_has_its_own_choice():
    found = [list(split(topics(1, 8), seed).values()) for seed in range(30)]
    assert any(names[:4] != names[4:] for names in found)


def test_same_seed_same_split():
    assert split(topics(1, 40), 14) == split(topics(1, 40), 14)
    assert split(topics(1, 40), 14) != split(topics(1, 40), 15)


# a question can be written later for an older topic
def test_questions_of_a_topic_far_from_each_other():
    queries = topics(1, 8)
    queries = queries[::3] + queries[1::3] + queries[2::3]
    assert list(split(queries).values()).count("dev") == 2


# t100 is after t99, not after t10
def test_topics_are_in_the_order_they_were_written():
    found = list(split(topics(97, 104)).values())
    assert [found[:4].count("dev"), found[4:].count("dev")] == [1, 1]


def test_only_the_split_changes():
    queries = topics(1, 8)
    before = deepcopy(queries)
    split_topics(queries, 14)
    assert [replace(q, split="") for q in queries] == before


# ---------- there is a split already ----------

@pytest.mark.parametrize("seed", range(10))
def test_second_time_changes_nothing(seed):
    queries = topics(1, 10)
    first = split(queries, 14)
    assert split(queries, seed) == first


@pytest.mark.parametrize("name", ["dev", "test"])
@pytest.mark.parametrize("seed", range(5))
def test_new_question_goes_with_its_topic(name, seed):
    queries = [query("t01", split=name), query("t01", "lexical")]
    assert split(queries, seed) == {"t01": name}


@pytest.mark.parametrize("seed", range(10))
def test_new_topics_are_split_on_their_own(seed):
    queries = topics(1, 6)
    first = split(queries, 14)
    queries += topics(7, 14)
    found = split(queries, seed)
    assert {topic: found[topic] for topic in first} == first
    new = [name for topic, name in found.items() if topic not in first]
    assert [new[:4].count("dev"), new[4:].count("dev")] == [1, 1]


def test_no_questions():
    queries = []
    split_topics(queries, 14)
    assert queries == []
