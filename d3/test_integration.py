import numpy as np
from .integration import trial, summarize


def test_paired_updates():
    data = np.random.default_rng(42).integers(0, 17, size=(240, 64))
    rows = list(trial(data, 42))
    assert len(rows) == 4
    for case in ('random', 'hubs'):
        basic, fast = [r for r in rows if r['case'] == case]
        assert (basic['method'], fast['method']) == ('BASIC', 'FAST')
        for r in (basic, fast):
            assert 12 <= r['ilred_rank'] <= 20
            assert 6 <= r['dim_X'] <= r['dim_Z'] <= r['dim_X'] + 8
        for key in ('sin_max_X', 'sin_max_Z'):
            assert 0 <= basic[key] <= 1
            np.testing.assert_allclose(basic[key], fast[key], atol=1e-9)


def test_ratio_of_means():
    rows = [dict(method=m, case=c, sin_max_X=x, sin_max_Z=z)
            for m in ('BASIC', 'FAST') for c in ('random', 'hubs')
            for x,z in [(0.8,0.2),(0.2,0.3)]]
    for result in summarize(rows):
        assert result['improved'] == 1
        assert result['reduction_pct'] == 50
