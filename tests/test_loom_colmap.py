import loom
import loom_colmap

WARN = 'W20260101 12:00:01.0 1 levenberg_marquardt_strategy.cc:123] Linear solver failure. Failed to compute a step: '
LOG = [
    'I20260101 12:00:00.0 1 incremental_pipeline.cc:618] Registering image #7 (num_reg_frames=3)\n',
    WARN + '\n',
    'CHOLMOD warning: Matrix not positive definite.\n',
    WARN + 'Eigen failure. Unable to perform dense Cholesky factorization.\n',
    'E20260101 12:00:03.0 1 other.cc:1] something else failed\n',
]


def test_solver_warnings_are_said_once_and_the_rest_is_kept(monkeypatch):
    seen = []
    monkeypatch.setattr(loom, 'progress', lambda done, total, label='': seen.append((done, total)))
    out = list(loom_colmap.mapper_log(LOG, 5))
    assert not [x for x in out if 'Linear solver' in x or 'positive definite' in x]
    assert out[0].endswith('(num_reg_frames=3)') and out[1].startswith('note: ')
    assert out[2].endswith('something else failed') and out[3] == 'COLMAP repeated 2 solver steps'
    assert seen == [(3, 5)]


def test_a_log_without_warnings_is_unchanged():
    assert list(loom_colmap.mapper_log(['a\n', 'Matrix not positive definite\n'], 5)) == ['a', 'Matrix not positive definite']
