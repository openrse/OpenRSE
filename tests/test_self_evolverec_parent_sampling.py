"""Offline checks for the Self-EvolveRec parent policy."""
from openrse.evolution.methods.self_evolverec import sample_archived_parent


def test_sampling_is_repeatable_but_does_not_force_latest():
    history = {0: ("baseline", 1.0), 1: ("exp-001", 0.4)}
    results = [sample_archived_parent(history, seed, 2) for seed in range(100)]
    assert results == [sample_archived_parent(history, seed, 2) for seed in range(100)]
    assert {pair for pair, _ in results} == {"baseline", "exp-001"}
    assert {e["branch"] for _, e in results} == {"elite", "global", "island"}
    for name, e in results:
        assert name == e["pool"][e["selected_entry"]]
        assert e["branch"] == ("island" if e["draw"] < 0.2 else
                               "elite" if e["draw"] < 0.9 else "global")


def test_migration_tracks_generations_and_preserves_pair_identity():
    history = {0: ("baseline", 0.0), **{i: (f"exp-{i}", float(i)) for i in range(1, 9)}}
    del history[3]  # no complete pair published
    assert sample_archived_parent(history, 2024, 6)[1]["last_migration_generation"] == 0
    pairs = [sample_archived_parent(history, seed, 9) for seed in range(80)]
    assert all(e["island"] == 1 and e["last_migration_generation"] == 5 for _, e in pairs)
    assert any("_migrant_" in e["selected_entry"] for _, e in pairs)
    assert all(name in {row[0] for row in history.values()} for name, _ in pairs)
    assert all(set(e["elite"]) == {f"exp-{n}" for n in range(4, 9)} for _, e in pairs)


def test_long_run_local_elite_and_excess_population():
    history = {0: ("baseline", 0.0), **{i: (f"exp-{i}", float(i)) for i in range(1, 31)}}
    for seed in range(20):
        name, receipt = sample_archived_parent(history, seed, 12)
        if receipt["branch"] == "elite":
            assert name in ("exp-9", "exp-10", "exp-11")
        _, receipt = sample_archived_parent(history, seed, 31)
        assert len(receipt["pool"]) <= 25
        assert all(key.startswith("exp-") for key in receipt["elite"])
