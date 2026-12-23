"""How good one search was, from the chunks it found (best first) and the chunks that are right.

hit(found, relevant, k) -> bool              a right chunk is in the first k (on the pool this is the Recall@N)
reciprocal_rank(found, relevant, k) -> float 1 / the place of the first right chunk, 0 if it is not in the first k
ndcg(found, relevant, k) -> float            how high all the right chunks are, 1 is the best possible order

found is a list of chunk_id, relevant is a set of chunk_id. In the tests a and b and c are right, x and y and z are wrong.
"""
import itertools

import pytest

from helpers.cases import cases
from rag_fs.eval.metrics import hit, ndcg, reciprocal_rank

ABC = {"a", "b", "c"}


# ---------- hit ----------

@cases("found, k, expected", {
    "first": ("axy", 1, True),
    "last of the k": ("xya", 3, True),
    "just after the k": ("xya", 2, False),
    "many right": ("abx", 3, True),
    "nothing right": ("xyz", 3, False),
    "fewer results than k": ("xa", 5, True),
    "fewer results than k, all wrong": ("xy", 5, False),
    "no results": ("", 5, False),
})
def test_hit(found, k, expected):
    assert hit(list(found), ABC, k) is expected


# ---------- reciprocal rank ----------

@cases("found, k, expected", {
    "first": ("axy", 5, 1.0),
    "second": ("xay", 5, 1 / 2),
    "third": ("xya", 5, 1 / 3),
    "fifth, the last of the k": ("xyzwa", 5, 1 / 5),
    "after the k": ("xyzwva", 5, 0.0),
    "only the first right one counts": ("xabc", 5, 1 / 2),
    "nothing right": ("xyz", 5, 0.0),
    "fewer results than k": ("xa", 10, 1 / 2),
    "no results": ("", 5, 0.0),
})
def test_reciprocal_rank(found, k, expected):
    assert reciprocal_rank(list(found), ABC, k) == pytest.approx(expected)


# ---------- ndcg ----------

# worked out by hand: place 1 gives 1, place 2 gives 0.6309, place 3 gives 0.5, place 4 gives 0.4307
@cases("found, relevant, k, expected", {
    "the only right one is first": ("axy", "a", 3, 1.0),
    "the only right one is second": ("xay", "a", 3, 0.6309),
    "the only right one is third": ("xya", "a", 3, 0.5),
    "after the k": ("xya", "a", 2, 0.0),
    "two right, both on top": ("abx", "ab", 3, 1.0),
    "two right, second and fourth": ("xayb", "ab", 4, 0.6509),  # (0.6309 + 0.4307) / (1 + 0.6309)
    "two right, one was not found": ("axy", "ab", 3, 0.6131),  # 1 / (1 + 0.6309)
    "more right ones than k": ("ab", "abc", 2, 1.0),  # two places cannot hold three
    "more right ones than k, one is wrong": ("ax", "abc", 2, 0.6131),
    "fewer results than k": ("a", "ab", 5, 0.6131),
    "nothing right": ("xyz", "a", 3, 0.0),
    "no results": ("", "a", 3, 0.0),
})
def test_ndcg(found, relevant, k, expected):
    assert ndcg(list(found), set(relevant), k) == pytest.approx(expected, abs=1e-4)


def test_ndcg_is_1_only_for_the_best_order():
    for order in itertools.permutations("abxyz"):
        value = ndcg(list(order), {"a", "b"}, 5)
        assert 0 < value <= 1 + 1e-9
        assert (value == pytest.approx(1)) == (set(order[:2]) == {"a", "b"})


def test_ndcg_goes_up_when_a_right_one_goes_up():
    values = [ndcg(list("wxyz"[:place]) + ["a"] + list("wxyz"[place:]), {"a"}, 5) for place in range(5)]
    assert values == sorted(values, reverse=True) and len(set(values)) == 5


# ---------- all of them ----------

@pytest.mark.parametrize("metric", [hit, reciprocal_rank, ndcg])
def test_the_lists_are_not_changed(metric):
    found, relevant = ["x", "a", "b"], {"a", "b"}
    metric(found, relevant, 2)
    assert found == ["x", "a", "b"] and relevant == {"a", "b"}
