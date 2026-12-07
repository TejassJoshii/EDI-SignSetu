"""
SignSetu: sign language -> English text (+ optional speech)

Setup:  pip install mediapipe opencv-python numpy tensorflow scikit-learn pyttsx3 streamlit

Commands
source ~/signsetu_metal_test/bin/activate
  python signsetu.py collect                       record your own samples with the webcam
  python signsetu.py import DATASET_DIR            add samples from a video dataset laid out as DATASET_DIR/<label>/*.mp4
  python signsetu.py train                         train the model and print per-sign accuracy
  python signsetu.py live [--speak] [--words]      real-time webcam; builds sentences (--words speaks each word instead)
  python signsetu.py video FILE [--speak|--text]   decode an uploaded video into English text
  streamlit run app.py                             web app: upload a video, choose text or text + speech

Edit LABELS to match your signs. Always keep the same order for train, live and video.
"""
import sys, os, glob, time, threading, queue, subprocess
from collections import deque, Counter
import numpy as np
import cv2
import mediapipe as mp

LABELS = [str(n) for n in range(11)]
SEQ = 30                  # frames per sample (about 1 second)
DATA_DIR, MODEL_PATH = "data", "signsetu_model.keras"
CONF_MIN = 0.85           # only show predictions above this confidence
SENT_GAP = 2.5            # seconds without a new sign that ends a sentence
VIDEO_EXT = (".mp4", ".avi", ".mov", ".mkv", ".webm")

hands = mp.solutions.hands.Hands(max_num_hands=2, min_detection_confidence=0.6, min_tracking_confidence=0.6)
draw = mp.solutions.drawing_utils


def new_hands():
    return mp.solutions.hands.Hands(max_num_hands=2, min_detection_confidence=0.6, min_tracking_confidence=0.6)


def frame_features(res):
    """126 values: 2 hand slots x 21 landmarks x (x, y, z), wrist-relative and scale-normalised."""
    out = np.zeros((2, 21, 3), np.float32)
    if res.multi_hand_landmarks:
        hs = sorted(res.multi_hand_landmarks, key=lambda h: h.landmark[0].x)[:2]
        for i, h in enumerate(hs):
            pts = np.array([[p.x, p.y, p.z] for p in h.landmark], np.float32)
            pts -= pts[0]
            out[i] = pts / (np.abs(pts).max() + 1e-6)
    return out.reshape(-1)


def augment(x):
    """Turns one real sample into many: rotation, scale, jitter, time shift."""
    a = x.reshape(SEQ, 2, 21, 3).copy()
    t = np.radians(np.random.uniform(-15, 15))
    r = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]], np.float32)
    a[..., :2] = a[..., :2] @ r
    a *= np.random.uniform(0.9, 1.1)
    a += np.random.normal(0, 0.01, a.shape)
    a = np.roll(a, np.random.randint(-3, 4), axis=0)
    return a.reshape(SEQ, 126)


# ---------------------------------------------------------------- shared helpers
def load_model():
    import tensorflow as tf
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"No trained model found ({MODEL_PATH}). Run: python signsetu.py train")
    model = tf.keras.models.load_model(MODEL_PATH)
    if model.output_shape[-1] != len(LABELS):
        raise ValueError(f"Model has {model.output_shape[-1]} outputs but LABELS has {len(LABELS)}. "
                         "Use the same LABELS list you trained with, or retrain.")
    return model


class Speaker:
    """Speaks text on a background thread ('say' on macOS, pyttsx3 elsewhere)."""
    def __init__(self):
        self.q = queue.Queue()
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def _run(self):
        engine = None
        if sys.platform != "darwin":
            import pyttsx3
            engine = pyttsx3.init()
        while True:
            text = self.q.get()
            if text is None:
                break
            try:
                if engine:
                    engine.say(text); engine.runAndWait()
                else:
                    subprocess.run(["say", text])
            except Exception as e:
                print("speech error:", e)

    def say(self, text):
        self.q.put(text)

    def close(self):
        self.q.put(None); self.t.join()


class Recognizer:
    """Sliding window + smoothing. Feed one MediaPipe result per frame; returns a word when confident."""
    def __init__(self, model, cooldown=4.0, switch_gap=0.6):
        self.model, self.cooldown, self.switch_gap = model, cooldown, switch_gap
        self.window, self.votes = deque(maxlen=SEQ), deque(maxlen=8)
        self.last_t, self.last_word, self.miss = -1e9, None, 0

    def step(self, res, t):
        has = bool(res.multi_hand_landmarks)
        self.miss = 0 if has else self.miss + 1
        if self.miss > 5:                       # hand gone for a while: start fresh
            self.window.clear(); self.votes.clear(); self.last_word = None
            return None
        if not has and not self.window:
            return None
        self.window.append(frame_features(res))
        if len(self.window) < SEQ:
            return None
        p = self.model(np.array(self.window)[None], training=False).numpy()[0]
        self.votes.append(int(p.argmax()) if p.max() >= CONF_MIN else -1)
        top, cnt = Counter(self.votes).most_common(1)[0]
        if top == -1 or cnt < 6:                # the same label must win 6 of the last 8 frames
            return None
        label = LABELS[top]
        if label == "idle":                     # resting hand: lets the same word be signed again
            self.last_word = None
            return None
        gap = t - self.last_t
        # a different word may follow quickly; the same word needs a longer pause (stops repeats)
        if (label != self.last_word and gap > self.switch_gap) or gap > self.cooldown:
            self.last_t, self.last_word = t, label
            return label.replace("_", " ")
        return None


FIXES = {("water", "need"): ["i", "need", "water"]}   # optional word-order fixes; edit or delete
QUESTION_WORDS = {"what", "where", "who", "when", "why", "how", "which"}


def make_sentence(words):
    """['i','need','water'] -> 'I need water.'  (applies FIXES, capital letter, full stop or question mark)"""
    ws = [w.lower() for w in words]
    for pat, rep_ in FIXES.items():
        for i in range(len(ws) - len(pat) + 1):
            if tuple(ws[i:i + len(pat)]) == pat:
                ws[i:i + len(pat)] = rep_
                break
    text = " ".join("I" if w == "i" else w for w in ws)
    return text[0].upper() + text[1:] + ("?" if ws[0] in QUESTION_WORDS else ".")


class SentenceBuilder:
    """Collects words; a sentence ends after `end_gap` seconds with no new word."""
    def __init__(self, end_gap=SENT_GAP):
        self.end_gap, self.words, self.sentences, self.last_t = end_gap, [], [], 0.0

    def update(self, word, t):
        """Call on every frame (word may be None). Returns a finished sentence or None."""
        done = self.flush() if self.words and t - self.last_t > self.end_gap else None
        if word:
            self.words.append(word); self.last_t = t
        return done

    def flush(self):
        if not self.words:
            return None
        s = make_sentence(self.words)
        self.sentences.append(s); self.words = []
        return s


def iter_frames(path, flip=True):
    """Yield (seconds, frame) resampled to ~30 fps so video timing matches the webcam training data.
    Frames are mirrored by default because the webcam samples were recorded in mirror view."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise OSError(f"Cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    n, next_t = 0, 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = n / fps
        n += 1
        if t + 1e-6 < next_t:
            continue
        next_t += 1 / 30
        yield t, (cv2.flip(frame, 1) if flip else frame)
    cap.release()


def video_duration(path):
    cap = cv2.VideoCapture(path)
    d = (cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1) / (cap.get(cv2.CAP_PROP_FPS) or 30)
    cap.release()
    return max(d, 0.1)


# ---------------------------------------------------------------- video -> text
def transcribe_video(path, model, flip=True, show=False, progress=None, end_gap=SENT_GAP):
    """Run a video file through the model. Returns (words, sentences); words = [(seconds, word), ...]."""
    rec, sb, out = Recognizer(model), SentenceBuilder(end_gap), []
    shown, shown_until, dur, last_p = "", 0, video_duration(path), 0
    with new_hands() as h:
        for t, frame in iter_frames(path, flip):
            res = h.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            word = rec.step(res, t)
            sb.update(word, t)
            if word:
                out.append((round(t, 1), word)); shown, shown_until = word, t + 1.5
            if progress and t - last_p > 0.5:
                progress(min(t / dur, 1.0)); last_p = t
            if show:
                if res.multi_hand_landmarks:
                    for hl in res.multi_hand_landmarks:
                        draw.draw_landmarks(frame, hl, mp.solutions.hands.HAND_CONNECTIONS)
                if t > shown_until:
                    shown = ""
                cv2.putText(frame, shown, (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 255, 0), 3)
                line = " ".join(sb.sentences + [" ".join(sb.words)])[-60:]
                cv2.putText(frame, line, (20, frame.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                cv2.imshow("SignSetu video (Q to stop)", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    sb.flush()
    if show:
        cv2.destroyAllWindows()
    if progress:
        progress(1.0)
    return out, sb.sentences


def video_cmd(argv):
    path = argv[2]
    speak = "--speak" in argv
    if not speak and "--text" not in argv:
        speak = input("Output: [1] text on screen   [2] text + speech  > ").strip() == "2"
    words, sentences = transcribe_video(path, load_model(), flip="--no-flip" not in argv, show="--no-window" not in argv)
    for t, w in words:
        print(f"{t:6.1f}s  {w}")
    text = " ".join(sentences)
    print("\nSentences:", text or "(no signs recognised)")
    with open(os.path.splitext(path)[0] + "_transcript.txt", "w") as f:
        f.write(text)
    if speak and sentences:
        sp = Speaker()
        for s in sentences:
            sp.say(s)
        sp.close()


# ---------------------------------------------------------------- dataset import
def import_dataset(folder, flip=True, stride=10):
    """Turn a video dataset laid out as folder/<label>/*.mp4 into training samples in data/<label>/."""
    labels = [d for d in sorted(os.listdir(folder)) if os.path.isdir(os.path.join(folder, d))]
    unknown = [d for d in labels if d not in LABELS]
    if unknown:
        print("Skipping folders that are not in LABELS (add them to the end of LABELS to use them):", unknown)
    with new_hands() as h:
        for lab in [d for d in labels if d in LABELS]:
            os.makedirs(f"{DATA_DIR}/{lab}", exist_ok=True)
            saved = 0
            for f in sorted(glob.glob(os.path.join(folder, lab, "*"))):
                if not f.lower().endswith(VIDEO_EXT):
                    continue
                feats = [frame_features(h.process(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)))
                         for _, fr in iter_frames(f, flip)]
                if not feats:
                    continue
                name = os.path.splitext(os.path.basename(f))[0]
                for s in range(0, max(1, len(feats) - SEQ + 1), stride):
                    w = feats[s:s + SEQ]
                    w = w + [w[-1]] * (SEQ - len(w))                 # pad short clips
                    w = np.array(w, np.float32)
                    if (np.abs(w).sum(axis=1) > 0).mean() < 0.6:     # mostly no hand visible: skip
                        continue
                    np.save(f"{DATA_DIR}/{lab}/ds_{name}_{s}.npy", w); saved += 1
            print(f"{lab}: +{saved} samples")


# ---------------------------------------------------------------- webcam collect / train / live
def collect():
    cap, label_i, rec, buf = cv2.VideoCapture(0), 0, False, []
    for l in LABELS:
        os.makedirs(f"{DATA_DIR}/{l}", exist_ok=True)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        res = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if res.multi_hand_landmarks:
            for h in res.multi_hand_landmarks:
                draw.draw_landmarks(frame, h, mp.solutions.hands.HAND_CONNECTIONS)
        lab = LABELS[label_i]
        n = len(glob.glob(f"{DATA_DIR}/{lab}/*.npy"))
        if rec:
            buf.append(frame_features(res))
            if len(buf) == SEQ:
                np.save(f"{DATA_DIR}/{lab}/{int(time.time()*1000)}.npy", np.array(buf))
                buf, rec = [], False
        cv2.putText(frame, f"[{lab}] samples: {n}   S=record  N/P=next/prev label  Q=quit", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.imshow("SignSetu collect", frame)
        k = cv2.waitKey(1) & 0xFF
        if k == ord("s"): rec, buf = True, []
        elif k == ord("n"): label_i = (label_i + 1) % len(LABELS)
        elif k == ord("p"): label_i = (label_i - 1) % len(LABELS)
        elif k == ord("q"): break
    cap.release(); cv2.destroyAllWindows()


def train():
    import tensorflow as tf
    from sklearn.model_selection import GroupShuffleSplit
    from sklearn.metrics import classification_report
    X, y, groups = [], [], []
    for i, l in enumerate(LABELS):
        for f in glob.glob(f"{DATA_DIR}/{l}/*.npy"):
            name = os.path.basename(f)
            # windows cut from the same dataset video share a group, so they never land in both train and test
            groups.append(f"{l}/{name.rsplit('_', 1)[0]}" if name.startswith("ds_") else f"{l}/{name}")
            X.append(np.load(f)); y.append(i)
    X, y = np.array(X, np.float32), np.array(y)
    print("Real samples:", {LABELS[i]: c for i, c in sorted(Counter(y.tolist()).items())})
    tr, va = next(GroupShuffleSplit(test_size=0.2, random_state=1).split(X, y, groups))
    Xtr, Xva, ytr, yva = X[tr], X[va], y[tr], y[va]
    missing = [LABELS[i] for i in set(y.tolist()) - set(yva.tolist())]
    if missing:
        print("Not in the validation set (too few samples to test):", missing)
    # expand training set with augmentation (validation stays real and untouched)
    AUG = max(2, min(20, 40000 // max(1, len(Xtr))))
    Xtr = np.concatenate([Xtr] + [np.array([augment(s) for s in Xtr]) for _ in range(AUG)])
    ytr = np.tile(ytr, AUG + 1)
    print("Training samples after augmentation:", len(Xtr))
    m = tf.keras.Sequential([
        tf.keras.layers.Input((SEQ, 126)),
        tf.keras.layers.Conv1D(64, 3, activation="relu", padding="same"),
        tf.keras.layers.GRU(96),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dense(len(LABELS), activation="softmax"),
    ])
    m.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])
    m.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=60, batch_size=64,
          callbacks=[tf.keras.callbacks.EarlyStopping(patience=8, restore_best_weights=True)])
    m.save(MODEL_PATH)  # save first so a report problem can never lose the model
    present = sorted(set(yva.tolist()))
    print(classification_report(yva, m.predict(Xva).argmax(1), labels=present,
          target_names=[LABELS[i] for i in present], zero_division=0))


def live(speak, words_mode=False):
    rec, sb = Recognizer(load_model()), SentenceBuilder()
    sp, cap = (Speaker() if speak else None), cv2.VideoCapture(0)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        res = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if res.multi_hand_landmarks:
            for h in res.multi_hand_landmarks:
                draw.draw_landmarks(frame, h, mp.solutions.hands.HAND_CONNECTIONS)
        now = time.time()
        word = rec.step(res, now)
        done = sb.update(word, now)
        spoken = word if words_mode else done
        if sp and spoken:
            sp.say(spoken)
        cv2.putText(frame, " ".join(sb.words)[-40:], (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
        if sb.sentences:
            cv2.putText(frame, sb.sentences[-1][-60:], (20, frame.shape[0] - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        cv2.imshow("SignSetu", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release(); cv2.destroyAllWindows()
    if sp: sp.close()


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    try:
        if cmd == "collect": collect()
        elif cmd == "import" and len(sys.argv) > 2: import_dataset(sys.argv[2], flip="--no-flip" not in sys.argv)
        elif cmd == "train": train()
        elif cmd == "live": live("--speak" in sys.argv, "--words" in sys.argv)
        elif cmd == "video" and len(sys.argv) > 2: video_cmd(sys.argv)
        else: print(__doc__)
    except (OSError, ValueError) as e:
        sys.exit(f"Error: {e}")
        