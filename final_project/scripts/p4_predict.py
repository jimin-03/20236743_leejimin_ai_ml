
from pathlib import Path
import sys
import json

import numpy as np
import pandas as pd
import torch
import os

ROOT = Path(__file__).resolve().parent.parent

# 프로젝트 루트와 scripts 폴더 등록
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from importlib import import_module

# Korean / emoji file names: print them safely in the Windows console
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# Import the same model used during training
p3 = import_module("p3_train_mlp")
ActionMLP = p3.ActionMLP

# [Final] the same preprocessing as training (imported from p2, not copied,
# so training and test can never use different steps)
p2 = import_module("p2_create_dataset")

MODEL_PATH = ROOT / "checkpoints" / "best_mlp.pth"
LABEL_PATH = ROOT / "data" / "dataset" / "labels.json"

# [Final] test videos: never used for training or validation
TEST_KEYPOINT_DIR = ROOT / "data" / "test_keypoints"   # <class>/<name>.npz (uploaded to GitHub)
TEST_VIDEO_DIR = ROOT / "data" / "test_videos"         # downloaded YouTube videos (NOT uploaded)
OUTPUT_DIR = ROOT / "data" / "output"                  # Unity CSV + demo videos (NOT uploaded)
RESULT_DIR = ROOT / "results"

# Videos I filmed myself (class -> files). They stay outside the repo.
MY_VIDEO_DIR = ROOT.parent.parent                       # ...\AI_Machine_Learning
TEST_VIDEOS = {
    "front_kick": [MY_VIDEO_DIR / "태권도_앞차기1.mp4"],
    "side_kick": [MY_VIDEO_DIR / "태권도_옆차기1.mp4"],
    "roundhouse_kick": [],          # add a self-filmed roundhouse kick here
}
# YouTube test videos (not in p1's url_list, different channels from the training videos)
TEST_URLS = {
    "front_kick": ["https://www.youtube.com/shorts/Psnh8ok9oMc"],
    "side_kick": ["https://www.youtube.com/shorts/JQVJLFRtoY0"],
    "roundhouse_kick": ["https://www.youtube.com/shorts/4GOuk_QSC28",
                        "https://www.youtube.com/shorts/GFLzacfEmpM"],
}

MAKE_VIDEO = True     # demo video with TRUE / PREDICTION / confidence -> data/output/*_pred.mp4
SHOW_VISER = False    # template 3D viewer (runs until Ctrl+C, so OFF by default)

SEQ_LENGTH = 30
STRIDE = 15


def load_raw_keypoints(path):
    if path.suffix == ".npy":
        # Processed keypoints: (T, 33, 3)
        motion = np.load(path)

        if motion.ndim == 3 and motion.shape[1:] == (33, 3):
            return motion

        raise ValueError(f"Invalid processed data shape: {motion.shape}")

    elif path.suffix == ".npz":
        # Raw keypoints: (T * 33, 6)
        data = np.load(path, allow_pickle=True)["data"]

        df = pd.DataFrame(
            data,
            columns=["frame", "landmark", "x", "y", "z", "visibility"]
        )

        pts_seq = []

        for _, group in df.groupby("frame"):
            group = group.sort_values("landmark")
            pts = group[["x", "y", "z"]].values
            pts_seq.append(pts)

        return np.array(pts_seq)


def load_frame_numbers(path):
    """[Final] original video frame number of every row of load_raw_keypoints
    (frames where MediaPipe found no person are missing), used to draw the demo video."""
    data = np.load(path, allow_pickle=True)["data"]
    return np.unique(data[:, 0].astype(int))


def create_sequences(motion):
    """Convert (T, 33, 3) to (N, 30, 99) with the same preprocessing as p2 (E3).
    Returns the windows, their start index and whether a foot is lifted (kick window)."""
    raw = motion.astype(np.float32)
    feat = p2.normalize_body(raw) if p2.NORMALIZE else raw          # [E2]
    if p2.VELOCITY:                                                  # [E4]
        feat = p2.add_velocity(feat)
    n_feat = feat.shape[1] * feat.shape[2]

    sequences, starts, active = [], [], []

    for start in range(0, len(motion) - SEQ_LENGTH + 1, STRIDE):
        clip = feat[start:start + SEQ_LENGTH]
        sequences.append(clip.reshape(SEQ_LENGTH, n_feat))
        starts.append(start)
        # [E3] window without a lifted foot = "no kick" (not used for the prediction)
        active.append(p2.is_active(raw[start:start + SEQ_LENGTH]) if p2.ACTIVE_ONLY else True)

    if not sequences:
        raise ValueError("Video is shorter than 30 detected frames.")

    return np.asarray(sequences, dtype=np.float32), starts, active


def export_unity_csv(motion, output_path):
    """
    motion: (T, 33, 3)
    output: Unity-compatible CSV
    """
    rows = []

    T, n_bones, _ = motion.shape

    for t in range(T):
        for b in range(n_bones):
            x, y, z = motion[t, b]
            rows.append([t, b, x, y, z, 1.0])

    df = pd.DataFrame(
        rows,
        columns=[
            "frame", "landmark",
            "x", "y", "z", "visibility"
        ]
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    print(f"Unity CSV saved: {output_path}")


# ---------------------------------------------------------------------------
# [Final] test videos -> keypoints (same MediaPipe settings as the training data)
# ---------------------------------------------------------------------------
def download_test_urls():
    """Download TEST_URLS with pytubefix (same tool as p1) into data/test_videos/."""
    from pytubefix import YouTube
    for cls, urls in TEST_URLS.items():
        for url in urls:
            yt = YouTube(url)
            path = TEST_VIDEO_DIR / f"yt_{yt.video_id}.mp4"
            done = (TEST_KEYPOINT_DIR / cls / f"{path.stem}.npz").exists()
            if not path.exists() and not done:
                TEST_VIDEO_DIR.mkdir(parents=True, exist_ok=True)
                try:
                    yt.streams.filter(file_extension="mp4").first().download(
                        output_path=str(TEST_VIDEO_DIR), filename=path.name)
                    print(f"Downloaded: {url} -> {path.name} (channel: {yt.author})")
                except Exception as e:
                    print(f"[skip] download failed: {url} ({type(e).__name__})")
                    continue
            TEST_VIDEOS.setdefault(cls, []).append(path)


def video_rotation(video_path):
    """Phone videos are often saved sideways with a 'rotate 90' tag. Read the tag."""
    import cv2
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
    rot = int(cap.get(cv2.CAP_PROP_ORIENTATION_META)) % 360
    cap.release()
    return rot


def upright(frame, rot):
    import cv2
    code = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180,
            270: cv2.ROTATE_90_COUNTERCLOCKWISE}.get(rot)
    return frame if code is None else cv2.rotate(frame, code)


def make_upright_copy(video_path):
    """If the video has a rotation tag, write an upright copy so MediaPipe sees a standing person."""
    import cv2
    rot = video_rotation(video_path)
    if rot == 0:
        return Path(video_path)
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUTPUT_DIR / f"upright_{Path(video_path).stem}.mp4"
    writer = None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = upright(frame, rot)
        if writer is None:
            writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                     (frame.shape[1], frame.shape[0]))
        writer.write(frame)
    cap.release()
    writer.release()
    print(f"  rotated {rot} deg -> {out.name}")
    return out


def extract_test_keypoints():
    """Videos without a keypoint file yet -> p1's extract_3d_keypoints (p1 is not modified)."""
    todo = [(cls, Path(v)) for cls, vs in TEST_VIDEOS.items() for v in vs
            if not (TEST_KEYPOINT_DIR / cls / f"{Path(v).stem}.npz").exists()]
    if not todo:
        return
    from p1_create_raw_keypoints import extract_3d_keypoints
    for cls, video in todo:
        if not video.exists():
            print(f"[skip] video not found: {video}")
            continue
        (TEST_KEYPOINT_DIR / cls).mkdir(parents=True, exist_ok=True)
        print(f"Extracting keypoints: {video.name} -> test_keypoints/{cls}/")
        extract_3d_keypoints(str(make_upright_copy(video)), str(TEST_KEYPOINT_DIR / cls), video.stem)


# ---------------------------------------------------------------------------
# [Final] demo video: video + TRUE / PREDICTION / CORRECT-WRONG / confidence bars
# ---------------------------------------------------------------------------
def render_video(video_path, frame_probs, class_names, true_name, out_path):
    import cv2
    rot = video_rotation(video_path)
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if rot in (90, 270):
        W, H = H, W
    scale = 720 / max(W, H)
    w, h = int(W * scale) // 2 * 2, int(H * scale) // 2 * 2
    panel = 300
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w + panel, h))
    font = cv2.FONT_HERSHEY_SIMPLEX
    GREEN, RED, GRAY, WHITE = (60, 180, 60), (50, 50, 220), (150, 150, 150), (255, 255, 255)

    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.resize(upright(frame, rot), (w, h))
        side = np.full((h, panel, 3), 30, np.uint8)
        cv2.putText(side, "TRUE", (15, 35), font, 0.6, GRAY, 1, cv2.LINE_AA)
        cv2.putText(side, true_name, (15, 65), font, 0.75, WHITE, 2, cv2.LINE_AA)
        cv2.putText(side, "PREDICTION", (15, 115), font, 0.6, GRAY, 1, cv2.LINE_AA)
        p = frame_probs.get(i)
        if p is None:                                   # no kick window covers this frame
            cv2.putText(side, "no kick", (15, 150), font, 0.85, GRAY, 2, cv2.LINE_AA)
            cv2.rectangle(frame, (0, 0), (w - 1, h - 1), GRAY, 4)
        else:
            k = int(np.argmax(p))
            color = GREEN if class_names[k] == true_name else RED
            cv2.putText(side, class_names[k], (15, 150), font, 0.85, color, 2, cv2.LINE_AA)
            cv2.putText(side, "CORRECT" if color == GREEN else "WRONG", (15, 180), font, 0.6,
                        color, 2, cv2.LINE_AA)
            for j, name in enumerate(class_names):      # confidence bars
                y0 = 225 + j * 50
                cv2.putText(side, f"{name} {p[j] * 100:.0f}%", (15, y0), font, 0.5, WHITE, 1,
                            cv2.LINE_AA)
                cv2.rectangle(side, (15, y0 + 8), (15 + int(260 * p[j]), y0 + 24),
                              color if j == k else GRAY, -1)
            cv2.rectangle(frame, (0, 0), (w - 1, h - 1), color, 6)
        cv2.putText(side, f"frame {i}", (15, h - 15), font, 0.45, GRAY, 1, cv2.LINE_AA)
        writer.write(np.hstack([frame, side]))
        i += 1

    cap.release()
    writer.release()
    print(f"Demo video saved: {out_path}")


def main():
    from sklearn.metrics import classification_report
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # Load class labels
    with open(LABEL_PATH, "r", encoding="utf-8") as f:
        labels = json.load(f)

    id_to_label = {v: k for k, v in labels.items()}
    class_names = [id_to_label[i] for i in range(len(labels))]

    # Load trained model (final model = E3, MLP)
    n_feat = 33 * (6 if p2.VELOCITY else 3)
    model = ActionMLP(input_size=SEQ_LENGTH * n_feat, num_classes=len(labels)).to(device)
    model.load_state_dict(
        torch.load(MODEL_PATH, map_location=device, weights_only=True)
    )
    model.eval()

    # [Final] test videos -> keypoints
    download_test_urls()
    extract_test_keypoints()
    video_of = {Path(v).stem: Path(v) for vs in TEST_VIDEOS.values() for v in vs}

    rows, win_true, win_pred, vid_true, vid_pred = [], [], [], [], []

    for true_name in class_names:
        for input_path in sorted((TEST_KEYPOINT_DIR / true_name).glob("*.npz")):
            true_id = labels[true_name]

            # Load and prepare input
            motion = load_raw_keypoints(input_path)
            frames = load_frame_numbers(input_path)
            sequences, starts, active = create_sequences(motion)

            X = torch.from_numpy(sequences).to(device)

            # Predict
            with torch.no_grad():
                logits = model(X)
                probabilities = torch.softmax(logits, dim=1).cpu().numpy()

            # Average probabilities across all (kick) windows  (template: mean of windows)
            kick = np.array(active)
            if not kick.any():
                print(f"\n[{true_name}] {input_path.stem}: no kick window found")
                continue
            avg_probabilities = probabilities[kick].mean(axis=0)

            predicted_id = int(avg_probabilities.argmax())
            predicted_label = id_to_label[predicted_id]

            print(f"\nInput: {input_path.name}  (true: {true_name})")
            print(f"Frames: {len(motion)}")
            print(f"Sequences: {len(sequences)} (kick windows: {int(kick.sum())})")

            print("Prediction probabilities:")
            for i, probability in enumerate(avg_probabilities):
                print(f"  {id_to_label[i]}: {probability:.4f}")

            print(f"Predicted action: {predicted_label} "
                  f"({'correct' if predicted_id == true_id else 'WRONG'})")

            # results per window (failure analysis) and per video
            vid_true.append(true_id)
            vid_pred.append(predicted_id)
            for s, a, p in zip(starts, active, probabilities):
                k = int(p.argmax())
                rows.append([true_name, input_path.stem, int(frames[s]),
                             int(frames[s + SEQ_LENGTH - 1]), bool(a),
                             id_to_label[k] if a else "no_kick", *np.round(p, 4)])
                if a:
                    win_true.append(true_id)
                    win_pred.append(k)

            # Export keypoints for Unity
            OUTPUT_PATH = (
                OUTPUT_DIR /
                f"{input_path.stem}_{predicted_label}.csv"
            )

            export_unity_csv(motion, OUTPUT_PATH)

            # [Final] demo video
            video = video_of.get(input_path.stem)
            if MAKE_VIDEO and video is not None and video.exists():
                frame_probs = {}
                for s, a, p in zip(starts, active, probabilities):
                    if a:
                        for f in range(int(frames[s]), int(frames[s + SEQ_LENGTH - 1]) + 1):
                            frame_probs.setdefault(f, []).append(p)
                frame_probs = {f: np.mean(ps, axis=0) for f, ps in frame_probs.items()}
                render_video(video, frame_probs, class_names, true_name,
                             OUTPUT_DIR / f"{input_path.stem}_pred.mp4")

            if SHOW_VISER:
                from utils.viser_test import PoseViser
                vis = PoseViser(fps=30)

                vis.server.gui.add_text(
                    "Predicted Action",
                    initial_value=predicted_label,
                    disabled=True
                )

                vis.server.gui.add_number(
                    "Confidence",
                    initial_value=float(avg_probabilities[predicted_id]),
                    disabled=True
                )

                vis.play_sequence(motion)

    if not vid_true:
        print("No test keypoints found in", TEST_KEYPOINT_DIR)
        return

    # [Final] test evaluation (Week 14)
    RESULT_DIR.mkdir(exist_ok=True)
    pd.DataFrame(rows, columns=["true", "video", "start_frame", "end_frame", "kick_window",
                                "pred", *[f"p_{c}" for c in class_names]]
                 ).to_csv(RESULT_DIR / "test_windows.csv", index=False, encoding="utf-8-sig")
    p3.save_confusion_matrix(win_true, win_pred, class_names,
                             RESULT_DIR / "test_window_confusion_matrix.png",
                             "Test (kick windows)")
    p3.save_confusion_matrix(vid_true, vid_pred, class_names,
                             RESULT_DIR / "test_video_confusion_matrix.png",
                             "Test (videos)")
    ids = list(range(len(class_names)))
    report = classification_report(win_true, win_pred, labels=ids, target_names=class_names,
                                   digits=3, zero_division=0)
    win_acc = float(np.mean(np.array(win_true) == np.array(win_pred)))
    vid_acc = float(np.mean(np.array(vid_true) == np.array(vid_pred)))
    summary = (f"Test window accuracy: {win_acc:.3f} ({len(win_true)} kick windows)\n"
               f"Test video accuracy : {vid_acc:.3f} ({len(vid_true)} videos)\n\n{report}")
    with open(RESULT_DIR / "test_report.txt", "w", encoding="utf-8") as f:
        f.write(summary)
    print("\n" + summary)


if __name__ == "__main__":
    main()
