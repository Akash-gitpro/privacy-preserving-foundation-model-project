"""Each parser is tested on a tiny fake copy of the dataset's real folder layout."""

import zipfile

import cv2
import numpy as np

from falldet.data.datasets import caucafall, custom, gmdcsa24, kinetics_negatives, le2i, upfall, urfall
from falldet.data.datasets._common import merge_segments, runs_to_segments

from .conftest import write_video


def test_runs_to_segments_and_merge():
    assert runs_to_segments([0, 1, 1, 0, 1], 10.0) == [[0.1, 0.3], [0.4, 0.5]]
    assert runs_to_segments([0, 0], 10.0) == []
    assert merge_segments([[3, 4], [0, 1], [1.05, 2]], gap=0.1) == [[0, 2], [3, 4]]


def _png_zip(path, n=5):
    with zipfile.ZipFile(path, "w") as z:
        for i in range(1, n + 1):
            ok, buf = cv2.imencode(".png", np.full((8, 8, 3), i, np.uint8))
            z.writestr(f"x/{path.stem}-{i:03d}.png", buf.tobytes())


def test_urfall(tmp_path):
    (tmp_path / "urfall-cam0-falls.csv").write_text("fall-01,1,-1\nfall-01,2,0\nfall-01,3,1\nfall-01,4,1\nfall-01,5,-1\n")
    (tmp_path / "urfall-cam0-adls.csv").write_text("adl-01,1,-1\nadl-01,2,1\n")
    _png_zip(tmp_path / "fall-01-cam0-rgb.zip")
    _png_zip(tmp_path / "adl-01-cam0-rgb.zip")
    recs = {r.video_id: r for r in urfall.parse(tmp_path)}
    assert recs["fall-01"].has_fall and recs["fall-01"].fall_segments == [[round(1 / 30, 4), round(4 / 30, 4)]]
    assert not recs["adl-01"].has_fall and recs["adl-01"].hard_negative


def test_le2i(tmp_path):
    scene = tmp_path / "Coffee_room_01"
    write_video(scene / "Videos" / "video (1).avi", 10)
    write_video(scene / "Videos" / "video (2).avi", 10)
    write_video(scene / "Videos" / "video (3).avi", 10)  # no annotation -> skipped
    (scene / "Annotation_files").mkdir()
    (scene / "Annotation_files" / "video (1).txt").write_text("51\n75\n1,1,1,10,10\n")
    (scene / "Annotation_files" / "video (2).txt").write_text("0\n0\n")
    recs = {r.video_id: r for r in le2i.parse(tmp_path)}
    assert set(recs) == {"Coffee_room_01/video_(1)", "Coffee_room_01/video_(2)"}
    r = recs["Coffee_room_01/video_(1)"]
    assert r.has_fall and r.subject == "Coffee_room_01"
    assert r.fall_segments == [[2.0, 3.0 + le2i.POST_FALL_S]]
    assert not recs["Coffee_room_01/video_(2)"].has_fall


def test_upfall(tmp_path):
    d = tmp_path / "Subject1"
    d.mkdir()
    _png_zip(d / "Subject1Activity1Trial1Camera1.zip")
    _png_zip(d / "Subject1Activity11Trial1Camera2.zip")
    (d / "Subject1Activity1Trial1.csv").write_text(
        "TimeStamps,Tag\nTimestamp,Tag\n"
        "2018-07-04T12:04:17.000000,7\n2018-07-04T12:04:18.000000,1\n2018-07-04T12:04:19.000000,1\n2018-07-04T12:04:20.000000,7\n"
    )
    recs = {r.video_id: r for r in upfall.parse(tmp_path)}
    fall = recs["S01A01T1C1"]
    assert fall.has_fall and fall.subject == "S01" and fall.view == "cam1"
    assert fall.fall_segments[0][0] == 1.0 and 2.9 < fall.fall_segments[0][1] < 3.1
    lay = recs["S01A11T1C2"]
    assert not lay.has_fall and lay.hard_negative


def test_caucafall(tmp_path):
    (tmp_path / "classes.txt").write_text("nofall\nfall\n")
    a = tmp_path / "Subject.1" / "Fall forward"
    a.mkdir(parents=True)
    write_video(a / "ff.avi", 6)
    for i, c in enumerate([0, 0, 1, 1, 1, 0]):
        (a / f"img{i}.txt").write_text(f"{c} 0.5 0.5 0.2 0.4\n")
    k = tmp_path / "Subject.1" / "Kneel"
    k.mkdir(parents=True)
    for i in range(3):
        (k / f"img{i}.txt").write_text("0 0.5 0.5 0.2 0.4\n")
        cv2.imwrite(str(k / f"img{i}.png"), np.zeros((8, 8, 3), np.uint8))
    recs = {r.video_id: r for r in caucafall.parse(tmp_path)}
    f = recs["Subject.1/Fall_forward"]
    assert f.has_fall and f.source.endswith("ff.avi") and f.fall_segments == [[round(2 / 23, 4), round(5 / 23, 4)]]
    kn = recs["Subject.1/Kneel"]
    assert not kn.has_fall and kn.hard_negative and kn.source == "Subject.1/Kneel"


def test_gmdcsa24(tmp_path):
    s = tmp_path / "Subject 1"
    write_video(s / "Fall" / "01.mp4", 5)
    write_video(s / "ADL" / "01.mp4", 5)
    (s / "Fall.csv").write_text(
        'File Name,Length (seconds),Time of Recording,Attire,Description,Classes\n'
        '01.mp4,8,Day,Casual,desc,"BW[2.0 to 3.0]; Lying[3.2 to 8.0]; Standing[0 to 2.0]"\n'
    )
    (s / "ADL.csv").write_text(
        'File Name,Length (seconds),Time of Recording,Attire,Description,Classes\n'
        '01.mp4,8,Day,Casual,desc,"Sitting[0 to 1]; Sleeping[2 to 8]"\n'
    )
    assert gmdcsa24.parse_classes("Standing[2.4 to 3.6; 6.6 to 7.9]") == {"standing": [[2.4, 3.6], [6.6, 7.9]]}
    recs = {r.video_id: r for r in gmdcsa24.parse(tmp_path)}
    assert recs["Subject_1/Fall/01"].fall_segments == [[2.0, 8.0]]
    adl = recs["Subject_1/ADL/01"]
    assert not adl.has_fall and adl.hard_negative


def test_gmdcsa24_zenodo_csv_uses_bundled_labels(tmp_path):
    # the Zenodo zip's CSVs have no Classes column: fall times come from the bundled v2 copies
    s = tmp_path / "Subject 1"
    write_video(s / "Fall" / "01.mp4", 5)
    write_video(s / "ADL" / "01.mp4", 5)
    (s / "Fall.csv").write_text("File Name,Length,Description\n01.mp4,06 sec,Falling from sitting on the chair.\n")
    (s / "ADL.csv").write_text("File Name,Length,Description\n01.mp4,08 sec,Sitting to sleeping.\n")
    recs = {r.video_id: r for r in gmdcsa24.parse(tmp_path)}
    assert recs["Subject_1/Fall/01"].fall_segments == [[3.4, 6.0]]
    assert recs["Subject_1/ADL/01"].hard_negative   # bundled ADL row: Sitting; Sleeping
    for n in range(1, 5):
        assert len(gmdcsa24._read_csv(gmdcsa24.BUNDLED_LABELS / f"Subject_{n}_Fall.csv")) > 0


def test_gmdcsa24_real_csv_format(tmp_path):
    # rows as written in the published GMDCSA24 files (unquoted, "Falling (SW)", a missing "to", an untimed fall)
    s = tmp_path / "Subject 4"
    for i in ("01", "09", "15", "16"):
        write_video(s / "Fall" / f"{i}.mp4", 5)
    (s / "Fall.csv").write_text(
        "File Name,Length (seconds),Time of Recording,Attire,Description, Classes\n"
        "01.mp4,06, Day (Light On),Full T-shirt & Trousers, Left side Fall, Falling (SW)[3.4 to 6]; Sitting[0 to 3.4]\n"
        "09.mp4,06,Day,Shirt,desc, Falling (BW)[2.3 6]; Sitting[0 to 2]\n"
        "15.mp4,04,Day,Shirt,desc, Falling (FW); Sitting[0 to 1.7]\n"
        "16.mp4,05,Day,Shirt,desc, Fall (FW)[1 to 2]; Falling (BW[3 to 4]\n"
    )
    assert gmdcsa24.parse_classes("Falling (SW)[3.4 to 6]; Sitting[0 to 3.4]") == {"sw": [[3.4, 6.0]], "sitting": [[0.0, 3.4]]}
    recs = {r.video_id: r for r in gmdcsa24.parse(tmp_path)}
    assert recs["Subject_4/Fall/01"].fall_segments == [[3.4, 6.0]]
    assert recs["Subject_4/Fall/09"].fall_segments == [[2.3, 6.0]]
    assert recs["Subject_4/Fall/15"].fall_segments == [[1.7, 4.0]]
    assert recs["Subject_4/Fall/16"].fall_segments == [[1.0, 4.0]]   # gaps under 1 s are merged
    assert all(r.has_fall for r in recs.values())


def test_kinetics_and_custom(tmp_path):
    k = tmp_path / "k"
    write_video(k / "clips" / "yoga" / f"{kinetics_negatives.clip_filename('abc_DEF', 5, 15)}", 5)
    (rec,) = kinetics_negatives.parse(k)
    assert rec.subject == "abc_DEF" and rec.hard_negative and not rec.has_fall

    c = tmp_path / "c"
    write_video(c / "fall_01.mp4", 5)
    write_video(c / "prayer_1.mp4", 5)
    write_video(c / "walk_1.mp4", 5)
    write_video(c / "clipX.mp4", 5)
    (c / "labels.csv").write_text("file,start_s,end_s\nclipX.mp4,1.0,2.5\n")
    recs = {r.video_id: r for r in custom.parse(c)}
    assert recs["fall_01"].has_fall and recs["clipX"].fall_segments == [[1.0, 2.5]]
    assert recs["prayer_1"].hard_negative and not recs["walk_1"].hard_negative
