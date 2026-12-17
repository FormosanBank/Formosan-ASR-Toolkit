from collections import Counter

from formosan_asr.data import BalancedBatchSampler, language_weights


def rows():
    return ([{"language": "ami", "duration": 5.0}] * 900) + ([{"language": "ssf", "duration": 5.0}] * 100)


def test_temperature_flattens_language_weights():
    assert abs(language_weights(rows(), 1.0)["ssf"] - 0.1) < 1e-9
    assert abs(language_weights(rows(), 0.0)["ssf"] - 0.5) < 1e-9


def test_batches_respect_padded_seconds_and_cover_the_plan():
    data = [{"language": "ami" if i % 3 else "ssf", "duration": 1.0 + (i % 17)} for i in range(3000)]
    sampler = BalancedBatchSampler(data, batch_seconds=60, max_batch_size=8, temperature=0.5,
                                   total_seconds=20_000, seed=1)
    batches = list(sampler)
    assert len(batches) == len(sampler)
    for batch in batches:
        assert len(batch) <= 8
        assert len(batch) == 1 or max(data[i]["duration"] for i in batch) * len(batch) <= 60
    drawn = sum(data[i]["duration"] for b in batches for i in b)
    assert drawn >= 20_000
    share = Counter(data[i]["language"] for b in batches for i in b)
    assert share["ssf"] > 0.3 * sum(share.values())


def test_plan_is_reproducible():
    data = rows()
    first = list(BalancedBatchSampler(data, 30, 4, 0.5, 2_000, seed=3))
    second = list(BalancedBatchSampler(data, 30, 4, 0.5, 2_000, seed=3))
    assert first == second
