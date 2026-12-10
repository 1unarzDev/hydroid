from lab.data.boat_bags import drop_covered


def test_overlapping_recordings_enter_once():
    cov = []
    assert drop_covered([(0, 100)], cov) == [(0, 100)]
    assert drop_covered([(50, 200), (300, 305)], cov) == [(100, 200)]     # overlap trimmed; short piece dropped
    assert drop_covered([(10, 20)], cov) == []                            # fully covered
    assert drop_covered([(150, 400)], cov) == [(200, 400)]
