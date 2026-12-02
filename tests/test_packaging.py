"""Clip timing anchored on the audio peak, and the gameplay band crop."""
from clipfarm.audio import anchor_on_peak
from clipfarm.craft.reel import gameplay_crop

C = {"min_length_s": 15, "max_length_s": 30,
     "anchor": {"pre_s": 4, "post_s": 7, "fade_ratio": 0.5, "fade_gap_s": 2}}


def levels(seconds: float, loud: dict[float, float]) -> list[float]:
    """0.05 background at 4 windows/s, with {second: level} for each loud 250 ms."""
    out = [0.05] * int(seconds * 4)
    for t, v in loud.items():
        out[int(t * 4)] = v
    return out


def test_clip_starts_4s_before_the_loudest_moment():
    # chat peaked ~25 s into the old window; the scream was at 18 s
    start, end, peak = anchor_on_peak(levels(45, {18: 0.9, 30: 0.3}), 0.25, 0, C)
    assert (start, peak) == (14.0, 18.0)
    assert end - start == 15                       # short reaction: padded to min length


def test_clip_ends_7s_after_the_reaction_fades():
    lv = levels(60, {10 + i / 4: 0.6 for i in range(36)})   # 9 s of yelling from 10 s
    lv[int(12 * 4)] = 0.9
    start, end, peak = anchor_on_peak(lv, 0.25, 0, C)
    assert (start, peak) == (8.0, 12.0)
    assert end == 19.0 + 7                         # yelling ends at 19 s


def test_long_reactions_are_capped_at_max_length():
    lv = levels(80, {5 + i / 4: 0.6 for i in range(240)})
    start, end, _ = anchor_on_peak(lv, 0.25, 0, C)
    assert end - start == 30


def test_search_starts_at_lo_and_short_files_give_up():
    start, _, peak = anchor_on_peak(levels(40, {2: 1.0, 20: 0.5}), 0.25, 5, C)
    assert peak == 20.0
    assert anchor_on_peak([0.1], 0.25, 0, C) is None


def test_gameplay_crop_slides_off_a_left_facecam():
    crop, mask = gameplay_crop({"x": 0.0, "y": 0.355, "w": 0.225, "h": 0.28}, 1080, 752, 1.25)
    x = float(crop.split(":")[2].split("*")[1])
    assert x >= 0.225 and mask is None


def test_gameplay_crop_masks_a_facecam_it_cannot_avoid():
    centre = {"x": 0.4, "y": 0.4, "w": 0.2, "h": 0.2}
    assert gameplay_crop(centre, 1080, 752, 1.25)[1] == [0.4, 0.4, 0.2, 0.2]


def test_local_settings_override_this_pc_only(tmp_path):
    from clipfarm.config import load_settings
    (tmp_path / "settings.yaml").write_text("data_dir: ./data\nclip: {pre_roll_s: 12, max_length_s: 30}\n")
    assert load_settings(tmp_path / "settings.yaml")["data_dir"] == "./data"
    (tmp_path / "settings.local.yaml").write_text("data_dir: D:/clipbros/data\nclip: {pre_roll_s: 10}\n")
    s = load_settings(tmp_path / "settings.yaml")
    assert s["data_dir"] == "D:/clipbros/data" and s["clip"] == {"pre_roll_s": 10, "max_length_s": 30}


def test_short_file_takes_more_setup_to_reach_min_length():
    # peak 3 s before the file ends: the start moves back instead of a 7 s reel
    start, end, peak = anchor_on_peak(levels(30, {27: 0.9}), 0.25, 0, {**C, "min_length_s": 20})
    assert (end, peak) == (30.0, 27.0) and end - start == 20


def test_story_still_running_extends_past_max_length():
    lv = levels(70, {10: 0.9})
    talk = [(t, t + 0.5) for t in range(14, 50)]           # talking non-stop until 50 s
    start, end, _ = anchor_on_peak(lv, 0.25, 0, {**C, "anchor": {**C["anchor"], "story_max_s": 40}},
                                   talk)
    assert start == 6.0 and end == 46.0                    # capped at story_max_s
    quiet = [(14, 14.5), (40, 41)]                         # a pause before the end: no extension
    assert anchor_on_peak(lv, 0.25, 0, C, quiet)[1] == 21.0


# ---------------------------------------------------------------- sharper cuts (2026-12-02)
SHARP = {"min_length_s": 15, "max_length_s": 30,
         "anchor": {"pre_s": 2.5, "post_s": 3, "onset_ratio": 0.3, "onset_max_s": 4,
                    "max_setup_s": 4, "fade_ratio": 0.5, "fade_gap_s": 2}}


def test_cut_opens_on_what_caused_the_scream():
    # a crash at 16 s gets louder until the scream at 18 s
    lv = levels(45, {16: 0.5, 16.25: 0.5, 16.5: 0.6, 16.75: 0.6, 17: 0.7, 17.25: 0.7,
                     17.5: 0.8, 17.75: 0.8, 18: 1.0})
    from clipfarm.audio import anchor_cut
    a = anchor_cut(lv, 0.25, 0, SHARP)
    assert a["peak"] == 18.0 and a["onset"] == 16.0
    assert a["start"] == 13.5                          # 2.5 s before the crash, not the scream
    assert a["end"] - a["start"] == 15.0               # quick payoff: padded at the end only
    # the old setting (onset off) anchors on the scream
    assert anchor_cut(lv, 0.25, 0, C)["start"] == 14.0


def test_onset_never_reaches_further_back_than_onset_max():
    lv = levels(45, {t / 4: 0.6 for t in range(40, 72)} | {18: 1.0})   # 10 s of loud talk
    from clipfarm.audio import anchor_cut
    a = anchor_cut(lv, 0.25, 0, SHARP)
    assert a["onset"] == 14.0 and a["start"] == 11.5


def test_short_file_takes_a_shorter_reel_not_a_late_moment():
    # the peak is near the end of the file: the old rule moved the start back for min length
    from clipfarm.audio import anchor_cut
    lv = levels(30, {27: 0.9})
    old = anchor_cut(lv, 0.25, 0, {**C, "min_length_s": 20})
    assert old["peak"] - old["start"] == 17.0          # moment 17 s in: everyone has left
    a = anchor_cut(lv, 0.25, 0, {**SHARP, "min_length_s": 20})
    assert a["peak"] - a["start"] <= 4.0 and a["end"] == 30.0
