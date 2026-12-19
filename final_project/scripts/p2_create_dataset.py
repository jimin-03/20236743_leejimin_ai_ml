
from pathlib import Path
import json
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
INPUT_DIR = ROOT / "data" / "raw_keypoints"
OUTPUT_DIR = ROOT / "data" / "dataset"

SEQ_LENGTH = 30
STRIDE = 15
VAL_RATIO = 0.2
SEED = 42

NORMALIZE = True   # [E2] body normalization (False = E0/E1)

ACTIVE_ONLY = True        # [E3] keep only windows with a lifted foot
ACTIVE_THRESHOLD = -0.25  # ankle height relative to hip (m). standing ≈ -0.8
L_ANK, R_ANK = 27, 28

VELOCITY = False  # [E4] add joint velocity (position[t] - position[t-1])


def add_velocity(motion):
    """[E4] (T,33,3) -> (T,33,6) = position + velocity"""
    vel = np.zeros_like(motion)
    vel[1:] = motion[1:] - motion[:-1]
    return np.concatenate([motion, vel], axis=2)


def is_active(raw_clip):
    """[E3] True if a foot is lifted close to hip height in this window.
    Checked on the raw (un-normalized) coordinates because the threshold is in metres."""
    ankle_y = np.maximum(raw_clip[:, L_ANK, 1], raw_clip[:, R_ANK, 1])
    return ankle_y.max() >= ACTIVE_THRESHOLD

L_SHO, R_SHO, L_HIP, R_HIP = 11, 12, 23, 24   # MediaPipe joint indices


def normalize_body(motion):
    """[E2] remove camera angle, position and body size.
    1) hip center -> (0,0,0)
    2) rotate around the vertical (y) axis so left hip -> right hip points along +x
       (one angle per video = median, so the kick itself is not undone)
    3) divide by torso length (hip center -> shoulder center)"""
    m = motion.astype(np.float32).copy()
    hip_c = (m[:, L_HIP] + m[:, R_HIP]) / 2
    m = m - hip_c[:, None, :]
    hip_vec = m[:, R_HIP] - m[:, L_HIP]
    ang = np.arctan2(np.median(hip_vec[:, 2]), np.median(hip_vec[:, 0]))
    c, s = np.cos(ang), np.sin(ang)
    rot_y = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float32)
    m = m @ rot_y.T
    sho_c = (m[:, L_SHO] + m[:, R_SHO]) / 2
    torso = np.median(np.linalg.norm(sho_c, axis=1))
    return m / max(torso, 1e-6)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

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

def create_sequences(motion, raw=None):
    """
    motion: (T, 33, 3)
    return: (N, SEQ_LENGTH, 99)
    """
    if motion.ndim != 3 or motion.shape[1:] != (33, 3):
        raise ValueError(f"Invalid motion shape: {motion.shape}")

    if not np.isfinite(motion).all():
        raise ValueError("Motion contains NaN or Inf")

    feat = add_velocity(motion) if VELOCITY else motion   # [E4] velocity over the whole video
    n_feat = feat.shape[1] * feat.shape[2]                # 99 or 198

    sequences = []

    for start in range(0, len(motion) - SEQ_LENGTH + 1, STRIDE):
        # [E3] skip windows where no foot is lifted
        if ACTIVE_ONLY and raw is not None and not is_active(raw[start:start + SEQ_LENGTH]):
            continue
        clip = feat[start:start + SEQ_LENGTH]
        sequences.append(clip.reshape(SEQ_LENGTH, n_feat))

    return sequences


def split_video_paths(paths, rng):
    """
    Split by video, not by individual sequence.
    """
    paths = list(paths)
    rng.shuffle(paths)

    if len(paths) < 2:
        raise ValueError(
            "Each class needs at least two videos "
            "for train/validation splitting."
        )

    n_val = max(1, round(len(paths) * VAL_RATIO))
    n_val = min(n_val, len(paths) - 1)

    return paths[n_val:], paths[:n_val]


def build_dataset():
    rng = np.random.default_rng(SEED)

    class_dirs = sorted(
        p for p in INPUT_DIR.iterdir() if p.is_dir()
    )

    if not class_dirs:
        raise RuntimeError(f"No class folders found: {INPUT_DIR}")

    labels = {
        class_dir.name: i
        for i, class_dir in enumerate(class_dirs)
    }

    X_train, y_train = [], []
    X_val, y_val = [], []

    # [E1] every window + which video it came from (p3 re-splits by video with other seeds)
    all_X, all_y, all_video = [], [], []
    videos = []

    for class_dir in class_dirs:
        label = labels[class_dir.name]
        # paths = sorted(class_dir.glob("*.npy"))
        paths = sorted(list(class_dir.glob("*.npz")) +
    list(class_dir.glob("*.npy")))

        train_paths, val_paths = split_video_paths(paths, rng)

        print(f"\nClass: {class_dir.name}")
        print(f"  Train videos: {len(train_paths)}")
        print(f"  Val videos:   {len(val_paths)}")

        for split, selected_paths in [
            ("train", train_paths),
            ("val", val_paths),
        ]:
            for path in selected_paths:
                motion = load_raw_keypoints(path)
                raw = motion.copy()

                if NORMALIZE:
                    motion = normalize_body(motion)
                
                # TODO (Optional):
                # 1. Design custom input features from motion data
                #    (e.g., joint angles, distances, or velocities).
                #
                # 2. Generate labels directly from motion data
                #    instead of using folder names.
                
                sequences = create_sequences(motion, raw)

                if not sequences:
                    print(f"  Skipped (too short): {path.name}")
                    continue

                # [E1] remember the video of each window
                video_id = len(videos)
                videos.append({
                    "id": video_id,
                    "class": class_dir.name,
                    "name": path.stem,
                    "order": paths.index(path),   # position in the sorted list (template order)
                    "windows": len(sequences),
                })
                all_X.extend(sequences)
                all_y.extend([label] * len(sequences))
                all_video.extend([video_id] * len(sequences))

                if split == "train":
                    X_train.extend(sequences)
                    y_train.extend([label] * len(sequences))
                else:
                    X_val.extend(sequences)
                    y_val.extend([label] * len(sequences))

    if not X_train or not X_val:
        raise RuntimeError(
            "No valid training or validation sequences were created."
        )

    X_train = np.asarray(X_train, dtype=np.float32)
    X_val = np.asarray(X_val, dtype=np.float32)
    y_train = np.asarray(y_train, dtype=np.int64)
    y_val = np.asarray(y_val, dtype=np.int64)

    np.save(OUTPUT_DIR / "X_train.npy", X_train)
    np.save(OUTPUT_DIR / "y_train.npy", y_train)
    np.save(OUTPUT_DIR / "X_val.npy", X_val)
    np.save(OUTPUT_DIR / "y_val.npy", y_val)

    with open(OUTPUT_DIR / "labels.json", "w", encoding="utf-8") as f:
        json.dump(labels, f, indent=2, ensure_ascii=False)

    # [E1] all windows with their video id + the list of videos
    np.savez(
        OUTPUT_DIR / "windows.npz",
        X=np.asarray(all_X, dtype=np.float32),
        y=np.asarray(all_y, dtype=np.int64),
        video=np.asarray(all_video, dtype=np.int64),
    )
    with open(OUTPUT_DIR / "videos.json", "w", encoding="utf-8") as f:
        json.dump(videos, f, indent=2, ensure_ascii=False)

    print("\nDataset created successfully!")
    print("X_train:", X_train.shape)
    print("y_train:", y_train.shape)
    print("X_val:  ", X_val.shape)
    print("y_val:  ", y_val.shape)
    print("Labels: ", labels)


if __name__ == "__main__":
    build_dataset()
