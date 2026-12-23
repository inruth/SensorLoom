"""lib/loom.py: the @loom lines entry scripts print for the runner."""

import shutil
import loom


def test_stage_and_metric(capsys):
    loom.stage('matching')
    loom.metric('psnr', 27.4)
    assert capsys.readouterr().out.splitlines() == ['@loom stage matching', '@loom metric psnr 27.4']


def test_track_reports_first_and_last(capsys):
    loom._last = 0.0
    assert list(loom.track([1, 2, 3], label='images')) == [1, 2, 3]
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == '@loom progress 0 3 images'  # throttled in between
    assert lines[-1] == '@loom progress 3 3 images'


def test_progress_throttle(capsys):
    loom._last = 0.0
    for i in range(100):
        loom.progress(i, 100)
    assert len(capsys.readouterr().out.splitlines()) == 1


def test_link_and_removing_links_keeps_the_original(tmp_path):
    src, out = tmp_path / 'src', tmp_path / 'out'
    src.mkdir()
    out.mkdir()
    (src / 'a.jpg').write_text('x')
    loom.link(str(src), str(out / 'images'))
    loom.link(str(src / 'a.jpg'), str(out / 'a.jpg'))
    assert (out / 'images/a.jpg').samefile(src / 'a.jpg') and (out / 'a.jpg').samefile(src / 'a.jpg')
    shutil.rmtree(out)  # what a rerun of a step does
    assert not out.exists() and (src / 'a.jpg').read_text() == 'x'
