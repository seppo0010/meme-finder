import random

import numpy as np

from meme_finder import rank
from meme_finder.reddit import is_static_image
from meme_finder.sources import popularity


def emb(*xs):
    return np.array(xs, dtype=np.float32)


def test_cold_start_uses_popularity():
    model = rank.Model.from_votes([])
    items = [rank.Item(1, "r/a", 0.2), rank.Item(2, "r/b", 0.9)]
    ranked = rank.score(items, model, cold_start_votes=15)
    assert [i.id for i in ranked] == [2, 1]


def test_affinity_prefers_liked_neighbourhood():
    voted = [
        rank.Item(100 + i, "r/a", 0.5, ["programación"], emb(1, 0.1 * i, 0), vote=2)
        for i in range(10)
    ] + [
        rank.Item(200 + i, "r/b", 0.5, ["fútbol"], emb(0, 0.1 * i, 1), vote=-1)
        for i in range(10)
    ]
    model = rank.Model.from_votes(voted)
    code = rank.Item(1, "r/c", 0.3, ["programación"], emb(1, 0.05, 0))
    ball = rank.Item(2, "r/c", 0.9, ["fútbol"], emb(0, 0.05, 1))
    ranked = rank.score([ball, code], model, cold_start_votes=15)
    assert ranked[0].id == 1
    assert model.source_pref["r/a"] > 0 > model.source_pref["r/b"]


def test_pick_limits_source_and_adds_exploration():
    items = [rank.Item(i, "r/a", 1.0, [], score=1.0 - i / 100) for i in range(5)]
    items += [rank.Item(10 + i, "r/b", 0.5, [], score=0.5 - i / 100) for i in range(5)]
    best, explore = rank.pick(items, 4, 1, random.Random(0))
    assert len(best) == 3 and len(explore) == 1
    assert sum(i.source == "r/a" for i in best) == 2
    assert not set(i.id for i in best) & set(i.id for i in explore)


def test_static_image_filter():
    assert is_static_image("https://i.redd.it/abc.jpg")
    assert is_static_image("https://i.imgur.com/x.PNG")
    assert not is_static_image("https://i.imgur.com/x.gifv")
    assert not is_static_image("https://v.redd.it/abc")


def test_popularity_percentile():
    assert popularity([10, 1000, 100]) == [0.0, 1.0, 0.5]


def test_popularity_ties_use_midpoint():
    # Tres ceros empatados (índices 0, 1, 2 → medio 1 → 1/3) y un positivo (índice 3 → 1.0)
    got = popularity([0, 0, 0, 100])
    assert abs(got[0] - 1 / 3) < 1e-6 and got[0] == got[1] == got[2]
    assert got[3] == 1.0


def test_format_and_lang_preferences():
    voted = [
        rank.Item(i, "r/a", 0.5, format="historieta", lang="es", vote=1) for i in range(10)
    ] + [
        rank.Item(20 + i, "r/a", 0.5, format="solo texto", lang="sin texto", vote=-1) for i in range(10)
    ]
    model = rank.Model.from_votes(voted)
    good = rank.Item(1, "r/b", 0.5, format="historieta", lang="es")
    bad = rank.Item(2, "r/b", 0.5, format="solo texto", lang="sin texto")
    ranked = rank.score([bad, good], model, cold_start_votes=15)
    assert [i.id for i in ranked] == [1, 2]
    assert model.format_pref["historieta"] > 0 > model.format_pref["solo texto"]
    assert model.lang_pref["es"] > 0 > model.lang_pref["sin texto"]


def test_pop_weight_decays_when_mature():
    voted = [rank.Item(i, "r/a", 0.5, format="historieta", lang="es", vote=1) for i in range(55)]
    model = rank.Model.from_votes(voted)
    hi_pop = rank.Item(1, "r/b", 1.0)
    lo_pop = rank.Item(2, "r/b", 0.0)
    rank.score([hi_pop, lo_pop], model, cold_start_votes=15)
    assert abs((hi_pop.score - lo_pop.score) - 0.10) < 1e-6


def test_explore_falls_back_when_all_zero_pop():
    items = [rank.Item(i, f"r/{i}", 0.0, [f"t{i}"], score=0.5) for i in range(6)]
    best, explore = rank.pick(items, 3, 1, random.Random(0))
    assert len(best) == 2 and len(explore) == 1
