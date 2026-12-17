from formosan_asr.prepare import segment_bounds


def test_clip_that_matches_its_offsets_is_used_whole():
    assert segment_bounds(9.4, 2.147, 11.529) == (0.0, 9.4)
    assert segment_bounds(4.77, 0.0, 4.77) == (0.0, 4.77)


def test_offsets_inside_a_long_recording_select_a_segment():
    assert segment_bounds(120.0, 10.0, 14.5) == (10.0, 14.5)


def test_missing_offsets_use_the_whole_file_and_bad_offsets_fail():
    assert segment_bounds(3.0, None, None) == (0.0, 3.0)
    assert segment_bounds(3.0, 10.0, 20.0) is None
