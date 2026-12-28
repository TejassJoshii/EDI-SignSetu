"""
Admin utilities for dataset analytics, adding labeled ISL video clips,
and managing background model training from the SignSetu Streamlit Admin Studio.
"""
import csv
import hashlib
import hmac
import json
import os
import re
import secrets
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import signsetu_isl_inference as isl
from signsetu_isl_prepare_v3_splits import normalize_gloss_text
from signsetu_isl_train_v3_cpu import CHECKPOINT_DIR

TRAIN_LOG_PATH = os.path.join(CHECKPOINT_DIR, "admin_train.log")
TRAIN_PID_PATH = os.path.join(CHECKPOINT_DIR, "admin_train.pid")
ADMIN_CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".admin_config.json")


def _hash_password(password: str, salt_hex: str) -> str:
    dk = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        bytes.fromhex(salt_hex),
        120_000,
    )
    return dk.hex()


def set_admin_credentials(username: str, new_password: str, config_path: str = ADMIN_CONFIG_PATH):
    """Store admin username and a salted PBKDF2-HMAC-SHA256 password hash locally."""
    user = (username or "").strip()
    pw = (new_password or "").strip()
    if not user:
        raise ValueError("Admin username cannot be empty.")
    if len(pw) < 6:
        raise ValueError("Admin password must be at least 6 characters.")
    salt_hex = secrets.token_hex(16)
    payload = {"username": user, "salt": salt_hex, "hash": _hash_password(pw, salt_hex)}
    tmp = f"{config_path}.tmp"
    with open(tmp, "w") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, config_path)


def is_admin_configured(config_path: str = ADMIN_CONFIG_PATH) -> bool:
    """Return True if either SIGNSETU_ADMIN_PIN env var or local .admin_config.json exists."""
    if os.environ.get("SIGNSETU_ADMIN_PIN", "").strip():
        return True
    return os.path.exists(config_path)


def verify_admin_credentials(username: str, password: str, config_path: str = ADMIN_CONFIG_PATH) -> bool:
    """Verify admin username and password in constant time against env override or local hash config."""
    u_in = (username or "").strip()
    p_in = password or ""
    env_pin = os.environ.get("SIGNSETU_ADMIN_PIN", "").strip()
    env_user = os.environ.get("SIGNSETU_ADMIN_USER", "admin").strip()
    if env_pin:
        return hmac.compare_digest(u_in, env_user) and hmac.compare_digest(p_in, env_pin)
    if not os.path.exists(config_path):
        return False
    try:
        with open(config_path, "r") as f:
            data = json.load(f)
        expected_user = str(data.get("username", "admin")).strip()
        salt_hex = data.get("salt", "")
        expected_hash = data.get("hash", "")
        if not expected_user or not salt_hex or not expected_hash:
            return False
        cand_hash = _hash_password(p_in, salt_hex)
        return hmac.compare_digest(u_in, expected_user) and hmac.compare_digest(cand_hash, expected_hash)
    except Exception:
        return False


def load_corpus_tables(base_dir: str = isl.BASE):
    """Load metadata, split DataFrames, and vocabulary dictionary cleanly."""
    base = Path(base_dir)
    meta_df = pd.read_csv(base / "metadata.csv") if (base / "metadata.csv").exists() else pd.DataFrame()
    splits = {}
    for s in ("train", "validation", "test"):
        p = base / f"{s}.csv"
        splits[s] = pd.read_csv(p) if p.exists() else pd.DataFrame()

    vocab_path = base / "gloss_vocabulary.json"
    vocab = {}
    if vocab_path.exists():
        with open(vocab_path, "r") as f:
            vocab = json.load(f).get("token_to_id", {})
    return meta_df, splits, vocab


def compute_source_summary(meta_df: pd.DataFrame, splits: dict) -> list[dict]:
    """Summarize clips, classes, frames, and hand detection rates per dataset source."""
    if meta_df.empty:
        return []
    split_counts = {}
    for s_name, sdf in splits.items():
        if not sdf.empty and "source" in sdf.columns:
            split_counts[s_name] = sdf["source"].value_counts().to_dict()
        else:
            split_counts[s_name] = {}

    rows = []
    for src, grp in meta_df.groupby("source", sort=True):
        rows.append(
            {
                "Source": src,
                "Total Clips": int(len(grp)),
                "Classes / Sents": int(grp["gloss"].nunique()),
                "Train": int(split_counts["train"].get(src, 0)),
                "Validation": int(split_counts["validation"].get(src, 0)),
                "Test": int(split_counts["test"].get(src, 0)),
                "Avg Frames": round(float(grp["frames"].mean()), 1),
                "Left Hand %": round(float(grp["left_hand_detection"].mean()) * 100.0, 1),
                "Right Hand %": round(float(grp["right_hand_detection"].mean()) * 100.0, 1),
            }
        )
    return rows


def compute_class_summary(meta_df: pd.DataFrame, splits: dict) -> pd.DataFrame:
    """Build per-gloss class breakdown across train/validation/test splits."""
    if meta_df.empty:
        return pd.DataFrame()

    split_maps = {}
    for s_name, sdf in splits.items():
        split_maps[s_name] = sdf["gloss"].value_counts().to_dict() if not sdf.empty else {}

    records = []
    for gloss, grp in meta_df.groupby("gloss", sort=True):
        eng = str(grp["english"].dropna().iloc[0]) if grp["english"].notna().any() else gloss
        mar_series = grp["marathi"].dropna().astype(str)
        mar_vals = [m for m in mar_series if m and m.lower() != "nan"]
        mar = mar_vals[0] if mar_vals else ""
        sources = ", ".join(sorted(grp["source"].astype(str).unique()))
        records.append(
            {
                "Gloss": gloss,
                "English": eng,
                "Marathi": mar,
                "Sources": sources,
                "Total": int(len(grp)),
                "Train": int(split_maps["train"].get(gloss, 0)),
                "Val": int(split_maps["validation"].get(gloss, 0)),
                "Test": int(split_maps["test"].get(gloss, 0)),
            }
        )
    return pd.DataFrame(records)


def rebuild_gloss_vocabulary(base_dir: str = isl.BASE):
    """Rebuild gloss_vocabulary.json cleanly from train.csv tokens."""
    base = Path(base_dir)
    train_df = pd.read_csv(base / "train.csv")
    vocab_tokens = sorted({tok for g in train_df["gloss"] for tok in str(g).split()})
    token_to_id = {"<PAD>": 0, "<UNK>": 1}
    for i, tok in enumerate(vocab_tokens, start=2):
        token_to_id[tok] = i
    id_to_token = {str(v): k for k, v in token_to_id.items()}
    tmp = base / ".tmp_gloss_vocabulary.json"
    with open(tmp, "w") as f:
        json.dump({"token_to_id": token_to_id, "id_to_token": id_to_token}, f, indent=2)
    os.replace(tmp, base / "gloss_vocabulary.json")
    return len(token_to_id)


def _next_custom_filename(seq_dir: Path) -> str:
    existing = sorted(seq_dir.glob("custom_*.npy"))
    max_num = 0
    for p in existing:
        m = re.match(r"custom_(\d+)\.npy$", p.name)
        if m:
            max_num = max(max_num, int(m.group(1)))
    return f"custom_{max_num + 1:04d}.npy"


def _register_sequence_sample(
    seq: np.ndarray,
    video_label: str,
    gloss_text: str,
    english_text: str,
    marathi_text: str = "",
    split_name: str = "train",
    base_dir: str = isl.BASE,
) -> dict:
    """Validate a (T, 1633) sequence, save custom_XXXX.npy, and register CSV + vocab."""
    if split_name not in ("train", "validation", "test"):
        raise ValueError(f"Unsupported split: {split_name}")

    gloss_clean = normalize_gloss_text(gloss_text)
    if not gloss_clean:
        raise ValueError("Gloss text cannot be empty.")
    english_clean = (english_text or gloss_clean).strip()
    marathi_clean = (marathi_text or "").strip()

    seq_arr = np.asarray(seq, dtype=np.float32)
    if seq_arr.ndim != 2 or seq_arr.shape[1] != 1633:
        raise ValueError(f"Expected (T, 1633) landmarks, got {seq_arr.shape}.")
    if len(seq_arr) < 8:
        raise ValueError(f"Clip too short ({len(seq_arr)} frames). Need at least 8 frames.")
    pose_rate = float(seq_arr[:, 1629].mean())
    if pose_rate < 0.15:
        raise ValueError(f"Upper-body pose barely detected ({pose_rate:.0%}).")

    base = Path(base_dir)
    seq_dir = base / "sequences"
    seq_dir.mkdir(parents=True, exist_ok=True)
    dst_name = _next_custom_filename(seq_dir)
    tmp_npy = seq_dir / f".tmp_{dst_name}"
    np.save(tmp_npy, seq_arr)
    os.replace(tmp_npy, seq_dir / dst_name)

    row = {
        "filename": dst_name,
        "source": "custom",
        "video": video_label,
        "sentence_id": f"custom_{gloss_clean.replace(' ', '_')[:32]}",
        "english": english_clean,
        "marathi": marathi_clean,
        "gloss": gloss_clean,
        "frames": int(len(seq_arr)),
        "features": int(seq_arr.shape[1]),
        "left_hand_detection": round(float(seq_arr[:, 1631].mean()), 4),
        "right_hand_detection": round(float(seq_arr[:, 1632].mean()), 4),
    }

    for target_csv in ("metadata.csv", f"{split_name}.csv"):
        csv_path = base / target_csv
        df = pd.read_csv(csv_path) if csv_path.exists() else pd.DataFrame(columns=list(row.keys()))
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
        tmp_csv = base / f".tmp_{target_csv}"
        df.to_csv(tmp_csv, index=False)
        os.replace(tmp_csv, csv_path)

    vocab_size = rebuild_gloss_vocabulary(base_dir)
    row["vocab_size"] = vocab_size
    return row


def add_labeled_video_sample(
    video_path: str,
    original_name: str,
    gloss_text: str,
    english_text: str,
    marathi_text: str = "",
    split_name: str = "train",
    base_dir: str = isl.BASE,
) -> dict:
    """Extract landmarks from an uploaded video, validate, save .npy, and register CSV rows."""
    seq = isl.extract_landmarks_from_video(video_path, normalize_fps=True)
    return _register_sequence_sample(
        seq=seq,
        video_label=f"custom/{original_name}",
        gloss_text=gloss_text,
        english_text=english_text,
        marathi_text=marathi_text,
        split_name=split_name,
        base_dir=base_dir,
    )


def add_labeled_raw_sequence(
    seq: np.ndarray,
    timestamps: list[float] | None,
    source_label: str,
    gloss_text: str,
    english_text: str,
    marathi_text: str = "",
    split_name: str = "train",
    base_dir: str = isl.BASE,
) -> dict:
    """Resample a live webcam raw (T, 1633) sequence to ~30 FPS and register it for training."""
    seq_arr = np.asarray(seq, dtype=np.float32)
    if timestamps is not None and len(timestamps) == len(seq_arr) and len(seq_arr) >= 8:
        seq_arr = isl.resample_raw_sequence(seq_arr, timestamps=timestamps, target_fps=30.0)
    return _register_sequence_sample(
        seq=seq_arr,
        video_label=f"webcam/{source_label}",
        gloss_text=gloss_text,
        english_text=english_text,
        marathi_text=marathi_text,
        split_name=split_name,
        base_dir=base_dir,
    )


def delete_custom_sample(filename: str, base_dir: str = isl.BASE) -> bool:
    """Delete a custom_* sample cleanly from CSVs and sequences folder."""
    if not filename.startswith("custom_") or not filename.endswith(".npy"):
        raise ValueError("Only custom_* samples can be removed from the Admin panel.")
    base = Path(base_dir)
    removed = False
    for name in ("metadata.csv", "train.csv", "validation.csv", "test.csv"):
        csv_path = base / name
        if not csv_path.exists():
            continue
        df = pd.read_csv(csv_path)
        before = len(df)
        df = df[df["filename"] != filename]
        if len(df) != before:
            removed = True
            tmp_csv = base / f".tmp_{name}"
            df.to_csv(tmp_csv, index=False)
            os.replace(tmp_csv, csv_path)

    seq_path = base / "sequences" / filename
    if seq_path.exists():
        seq_path.unlink()
        removed = True

    if removed:
        rebuild_gloss_vocabulary(base_dir)
    return removed


def get_running_train_pid() -> int | None:
    """Return active background training PID if still alive (reaping finished child zombies)."""
    if not os.path.exists(TRAIN_PID_PATH):
        return None
    try:
        pid = int(Path(TRAIN_PID_PATH).read_text().strip())
        try:
            waited_pid, _ = os.waitpid(pid, os.WNOHANG)
            if waited_pid == pid:
                raise ProcessLookupError("Child process exited")
        except ChildProcessError:
            pass
        os.kill(pid, 0)
        # Guard against zombie processes spawned elsewhere that still answer signal 0
        stat = subprocess.run(
            ["ps", "-p", str(pid), "-o", "stat="],
            capture_output=True,
            text=True,
            timeout=2,
        ).stdout.strip()
        if not stat or stat.startswith("Z"):
            raise ProcessLookupError("Process is dead or zombie")
        return pid
    except (ValueError, ProcessLookupError, PermissionError, OSError, subprocess.SubprocessError):
        try:
            os.remove(TRAIN_PID_PATH)
        except OSError:
            pass
        return None


def start_training_job(
    epochs: int = 70,
    batch_size: int = 16,
    lr: float = 0.0025,
    patience: int = 22,
    dataset_dir: str = isl.BASE,
    resume_from_best: bool = True,
) -> int:
    """Launch signsetu_isl_train_v3_cpu.py in the background and return its PID."""
    existing = get_running_train_pid()
    if existing is not None:
        raise RuntimeError(f"Training is already running (PID {existing}).")

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    log_f = open(TRAIN_LOG_PATH, "w", encoding="utf-8")
    log_f.write(
        f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] Starting training: "
        f"dataset={dataset_dir}, epochs={epochs}, batch_size={batch_size}, lr={lr}, "
        f"patience={patience}, resume={resume_from_best}\n"
    )
    log_f.flush()

    cmd = [
        sys.executable,
        "-u",
        "signsetu_isl_train_v3_cpu.py",
        "--dataset",
        str(dataset_dir),
        "--epochs",
        str(int(epochs)),
        "--batch-size",
        str(int(batch_size)),
        "--lr",
        str(float(lr)),
        "--patience",
        str(int(patience)),
    ]
    if resume_from_best:
        cmd.append("--resume")
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=os.path.dirname(os.path.abspath(__file__)),
            stdout=log_f,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    finally:
        log_f.close()
    Path(TRAIN_PID_PATH).write_text(str(proc.pid))
    return proc.pid


def stop_training_job() -> bool:
    """Terminate the running background training process if active."""
    pid = get_running_train_pid()
    if pid is None:
        return False
    try:
        os.kill(pid, signal.SIGTERM)
    except OSError:
        pass
    try:
        os.remove(TRAIN_PID_PATH)
    except OSError:
        pass
    return True


def read_training_status(max_lines: int = 80) -> dict:
    """Parse training progress, epoch history, and recent log lines from admin_train.log."""
    pid = get_running_train_pid()
    if not os.path.exists(TRAIN_LOG_PATH):
        return {
            "running": pid is not None,
            "pid": pid,
            "epochs": [],
            "latest_epoch": 0,
            "max_epochs": 0,
            "tail": "",
        }

    text = Path(TRAIN_LOG_PATH).read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    epoch_rows = []
    max_ep = 0
    for line in lines:
        m = re.search(
            r"Epoch\s+(\d+)/(\d+)\s*\|\s*Train Loss:\s*([\d.]+)\s*\|\s*Val CTC:\s*([\d.]+)\s*\|\s*"
            r"Val WER:\s*([\d.]+)%\s*\|\s*SentHead:\s*(\d+)/(\d+)\s*\|\s*Hybrid:\s*(\d+)/(\d+)",
            line,
        )
        if m:
            ep, tot_ep = int(m.group(1)), int(m.group(2))
            max_ep = tot_ep
            val_tot = max(int(m.group(9)), 1)
            epoch_rows.append(
                {
                    "Epoch": ep,
                    "Train Loss": float(m.group(3)),
                    "Val CTC Loss": float(m.group(4)),
                    "Val WER (%)": float(m.group(5)),
                    "SentHead Exact": f"{m.group(6)}/{m.group(7)}",
                    "Hybrid Exact": f"{m.group(8)}/{m.group(9)}",
                    "Hybrid Acc (%)": round(100.0 * int(m.group(8)) / val_tot, 1),
                    "Best": "*" in line,
                }
            )

    return {
        "running": pid is not None,
        "pid": pid,
        "epochs": epoch_rows,
        "latest_epoch": epoch_rows[-1]["Epoch"] if epoch_rows else 0,
        "max_epochs": max_ep,
        "tail": "\n".join(lines[-max_lines:]),
    }


def get_checkpoint_info() -> dict:
    """Return metadata for the active best checkpoint."""
    ckpt = isl.BEST_CHECKPOINT_PATH
    if not os.path.exists(ckpt):
        return {"exists": False, "path": ckpt, "size_mb": 0.0, "updated": "Missing"}
    st = os.stat(ckpt)
    return {
        "exists": True,
        "path": ckpt,
        "size_mb": round(st.st_size / (1024 * 1024), 2),
        "updated": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(st.st_mtime)),
    }
