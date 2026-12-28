import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model, regularizers

FEATURE_DIM = 272
TEMPORAL_STRIDE = 4
TRAINING_SCALE = 0.17409
POSE_Z_SCALE = 0.38


def get_output_length(input_frames: int) -> int:
    return (int(input_frames) + TEMPORAL_STRIDE - 1) // TEMPORAL_STRIDE


def _finger_curl_cosines(rel: np.ndarray) -> np.ndarray:
    """Compute camera-invariant finger bend cosines at PIP/IP joints for all 5 fingers."""
    chains = [
        (1, 2, 4),
        (5, 6, 8),
        (9, 10, 12),
        (13, 14, 16),
        (17, 18, 20),
    ]
    cosines = []
    for a, b, c in chains:
        v1 = rel[:, b, :] - rel[:, a, :]
        v2 = rel[:, c, :] - rel[:, b, :]
        n1 = np.maximum(np.linalg.norm(v1, axis=-1), 1e-5)
        n2 = np.maximum(np.linalg.norm(v2, axis=-1), 1e-5)
        cosines.append(np.sum(v1 * v2, axis=-1) / (n1 * n2))
    return np.stack(cosines, axis=-1)


def extract_view_invariant_features(
    seq: np.ndarray,
    already_v3_scaled: bool = False,
    yaw_jitter_rad: float = 0.0,
) -> np.ndarray:
    """
    Convert raw or V3-centered (T, 1633) MediaPipe Holistic features into
    272 camera-yaw-aligned, torso-scaled, wrist-relative invariant features.
    """
    seq = np.asarray(seq, dtype=np.float32)
    T = len(seq)
    p = seq[:, :99].reshape(T, 33, 3).copy()
    lh = seq[:, 1503:1566].reshape(T, 21, 3).copy()
    rh = seq[:, 1566:1629].reshape(T, 21, 3).copy()
    flags = seq[:, 1629:1633].astype(np.float32).copy()

    pose_ok = flags[:, 0] > 0.5
    lh_ok = flags[:, 2] > 0.5
    rh_ok = flags[:, 3] > 0.5

    if already_v3_scaled:
        p[:, :, :2] *= TRAINING_SCALE
        lh[:, :, :2] *= TRAINING_SCALE
        rh[:, :, :2] *= TRAINING_SCALE

    if np.any(pose_ok):
        sh_mid = (p[pose_ok, 11, :2] + p[pose_ok, 12, :2]) / 2.0
        mid_xy = np.median(sh_mid, axis=0)
        mid_z = np.median((p[pose_ok, 11, 2] + p[pose_ok, 12, 2]) / 2.0) * POSE_Z_SCALE

        # Scale strictly by head-to-shoulder height so laptop webcams without visible hips match training.
        head_y = float(np.median(np.abs(sh_mid[:, 1] - p[pose_ok, 0, 1])))
        dy = max(head_y * 0.92, 0.07)

        sv = np.median(p[pose_ok, 11, :] - p[pose_ok, 12, :], axis=0)
        vx, vz = float(sv[0]), float(sv[2]) * POSE_Z_SCALE
    else:
        mid_xy = np.zeros(2, dtype=np.float32)
        mid_z = 0.0
        dy = 0.23
        vx, vz = 0.25, 0.0

    norm_xz = max(float(np.hypot(vx, vz)), 0.12)
    c, s = vx / norm_xz, vz / norm_xz
    if yaw_jitter_rad != 0.0:
        cj, sj = np.cos(yaw_jitter_rad), np.sin(yaw_jitter_rad)
        c, s = c * cj - s * sj, s * cj + c * sj

    def canon_pose(pts, ok):
        px = pts[:, :, 0] - mid_xy[0]
        py = (pts[:, :, 1] - mid_xy[1]) / dy
        pz = pts[:, :, 2] * POSE_Z_SCALE - mid_z
        cx = (px * c + pz * s) / norm_xz
        cz = (-px * s + pz * c) / norm_xz
        out = np.stack([cx, py, cz], axis=-1)
        out[~ok] = 0.0
        return out

    pc = canon_pose(p[:, :25, :], pose_ok)

    def hand_features(h, wrist_pose_3d, ok):
        hx = h[:, 0, 0] - mid_xy[0]
        hy = (h[:, 0, 1] - mid_xy[1]) / dy
        hz = wrist_pose_3d[:, 2] * POSE_Z_SCALE - mid_z
        wpos = np.stack([(hx * c + hz * s) / norm_xz, hy, (-hx * s + hz * c) / norm_xz], axis=-1)
        wpos[~ok] = 0.0

        rel = h - h[:, 0:1, :]
        if np.any(ok):
            palm = max(float(np.median(np.linalg.norm(rel[ok, 9, :], axis=-1))), 0.02)
        else:
            palm = 0.05
        rel_n = rel / palm

        tips = [4, 8, 12, 16, 20]
        pips = [3, 6, 10, 14, 18]
        tip_w = np.linalg.norm(rel_n[:, tips, :], axis=-1)
        pip_w = np.linalg.norm(rel_n[:, pips, :], axis=-1)
        pinch = np.stack(
            [
                np.linalg.norm(rel_n[:, 4, :] - rel_n[:, 8, :], axis=-1),
                np.linalg.norm(rel_n[:, 4, :] - rel_n[:, 12, :], axis=-1),
                np.linalg.norm(rel_n[:, 8, :] - rel_n[:, 12, :], axis=-1),
                np.linalg.norm(rel_n[:, 8, :] - rel_n[:, 20, :], axis=-1),
            ],
            axis=-1,
        )
        curls = _finger_curl_cosines(rel_n)
        rel_y = rel_n[:, 1:, 1]
        inv = np.concatenate([tip_w, pip_w, pinch, curls, rel_y], axis=-1)
        inv[~ok] = 0.0
        return wpos, inv

    lwpos, lh_inv = hand_features(lh, p[:, 15, :], lh_ok)
    rwpos, rh_inv = hand_features(rh, p[:, 16, :], rh_ok)

    nose, mouth = pc[:, 0, :], (pc[:, 9, :] + pc[:, 10, :]) / 2.0
    lsh, rsh = pc[:, 11, :], pc[:, 12, :]
    lel, rel_p = pc[:, 13, :], pc[:, 14, :]
    lwr, rwr = pc[:, 15, :], pc[:, 16, :]
    sh_c = (lsh + rsh) / 2.0

    dists = np.stack(
        [
            np.linalg.norm(lwr - nose, axis=-1),
            np.linalg.norm(rwr - nose, axis=-1),
            np.linalg.norm(lwr - mouth, axis=-1),
            np.linalg.norm(rwr - mouth, axis=-1),
            np.linalg.norm(lwr - lsh, axis=-1),
            np.linalg.norm(rwr - rsh, axis=-1),
            np.linalg.norm(lwr - rwr, axis=-1),
            np.linalg.norm(lel - rel_p, axis=-1),
            np.linalg.norm(lwr - sh_c, axis=-1),
            np.linalg.norm(rwr - sh_c, axis=-1),
            np.linalg.norm(lwr[:, :2] - nose[:, :2], axis=-1),
            np.linalg.norm(rwr[:, :2] - nose[:, :2], axis=-1),
            lwr[:, 1] - nose[:, 1],
            rwr[:, 1] - nose[:, 1],
            lwr[:, 1] - lsh[:, 1],
            rwr[:, 1] - rsh[:, 1],
            lwr[:, 2] - rwr[:, 2],
        ],
        axis=-1,
    )
    dists[~pose_ok] = 0.0

    pose_sel = pc[:, [0, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20], :].reshape(T, -1)
    core = np.concatenate([pose_sel, lwpos, rwpos, lh_inv, rh_inv, dists], axis=-1).astype(
        np.float32
    )
    vel = np.zeros_like(core)
    if T > 1:
        vel[1:] = core[1:] - core[:-1]
    return np.concatenate([core, vel, flags], axis=-1).astype(np.float32)


_POSE_MIRROR_PAIRS = (
    (1, 4), (2, 5), (3, 6), (7, 8), (9, 10),
    (11, 12), (13, 14), (15, 16), (17, 18), (19, 20), (21, 22),
    (23, 24), (25, 26), (27, 28), (29, 30), (31, 32),
)


def mirror_raw_sequence(seq: np.ndarray) -> np.ndarray:
    """Horizontally mirror a (T, 1633) MediaPipe Holistic sequence (x -> 1 - x, swap L/R)."""
    if len(seq) == 0:
        return seq.copy()
    out = np.asarray(seq, dtype=np.float32).copy()

    pose_ok = out[:, 1629] > 0.5
    if np.any(pose_ok):
        pose = out[pose_ok, :99].reshape(-1, 33, 3)
        pose[:, :, 0] = 1.0 - pose[:, :, 0]
        for l_idx, r_idx in _POSE_MIRROR_PAIRS:
            tmp = pose[:, l_idx, :].copy()
            pose[:, l_idx, :] = pose[:, r_idx, :]
            pose[:, r_idx, :] = tmp
        out[pose_ok, :99] = pose.reshape(-1, 99)

    face_ok = out[:, 1630] > 0.5
    if np.any(face_ok):
        out[face_ok, 99:1503:3] = 1.0 - out[face_ok, 99:1503:3]

    lh = out[:, 1503:1566].copy()
    rh = out[:, 1566:1629].copy()
    lh_ok = out[:, 1631] > 0.5
    rh_ok = out[:, 1632] > 0.5
    if np.any(lh_ok):
        lh[lh_ok, 0::3] = 1.0 - lh[lh_ok, 0::3]
    if np.any(rh_ok):
        rh[rh_ok, 0::3] = 1.0 - rh[rh_ok, 0::3]

    out[:, 1503:1566] = rh
    out[:, 1566:1629] = lh
    out[:, 1631] = rh_ok.astype(np.float32)
    out[:, 1632] = lh_ok.astype(np.float32)
    return out


def _build_backbone(inputs, reg):
    frame_mask = layers.Lambda(
        lambda x: tf.reduce_any(tf.not_equal(x, 0.0), axis=-1),
        output_shape=lambda s: (s[0], s[1]),
        name="frame_mask",
    )(inputs)

    x = layers.SpatialDropout1D(0.08, name="input_spatial_dropout")(inputs)
    x = layers.Dense(160, activation="relu", kernel_regularizer=reg, name="fusion")(x)
    x = layers.LayerNormalization(name="fusion_norm")(x)
    x = layers.Dropout(0.15, name="fusion_dropout")(x)

    x = layers.Lambda(
        lambda args: args[0] * tf.cast(args[1], args[0].dtype)[:, :, None],
        output_shape=lambda s: s[0],
        name="apply_frame_mask",
    )([x, frame_mask])

    x = layers.Conv1D(
        160,
        kernel_size=5,
        strides=2,
        padding="same",
        activation="relu",
        kernel_regularizer=reg,
        name="temporal_convolution_1",
    )(x)
    x = layers.LayerNormalization(name="conv1_norm")(x)
    x = layers.Dropout(0.15, name="conv1_dropout")(x)

    x = layers.Conv1D(
        160,
        kernel_size=3,
        strides=2,
        padding="same",
        activation="relu",
        kernel_regularizer=reg,
        name="temporal_convolution_2",
    )(x)
    x = layers.LayerNormalization(name="conv2_norm")(x)

    conv_mask = layers.Lambda(
        lambda m: m[:, ::TEMPORAL_STRIDE],
        output_shape=lambda s: (
            s[0],
            None if s[1] is None else (s[1] + TEMPORAL_STRIDE - 1) // TEMPORAL_STRIDE,
        ),
        name="conv_mask",
    )(frame_mask)

    gru_out = layers.Bidirectional(
        layers.GRU(112, return_sequences=True, dropout=0.15, kernel_regularizer=reg),
        name="bidirectional_gru",
    )(x, mask=conv_mask)
    return gru_out, conv_mask


def build_isl_model(num_classes=176, input_dim=FEATURE_DIM):
    """Single-output CTC ISL gloss model."""
    inputs = layers.Input(shape=(None, input_dim), name="landmark_sequence")
    reg = regularizers.l2(1e-4)
    gru_out, _ = _build_backbone(inputs, reg)
    x = layers.Dropout(0.2, name="head_dropout")(gru_out)
    logits = layers.Dense(num_classes, kernel_regularizer=reg, name="ctc_logits")(x)
    return Model(inputs=inputs, outputs=logits, name="SignSetu_ISL_CTC")


def build_isl_multitask_model(num_classes=176, num_sentences=78, input_dim=FEATURE_DIM):
    """Joint CTC gloss + attention-pooled sentence classifier sharing the BiGRU backbone."""
    inputs = layers.Input(shape=(None, input_dim), name="landmark_sequence")
    reg = regularizers.l2(1e-4)
    gru_out, conv_mask = _build_backbone(inputs, reg)

    ctc_feat = layers.Dropout(0.2, name="head_dropout")(gru_out)
    ctc_logits = layers.Dense(num_classes, kernel_regularizer=reg, name="ctc_logits")(ctc_feat)

    # Global attention + mean pooling over valid sequence steps for sentence discrimination.
    attn_scores = layers.Dense(1, name="sentence_attn_score")(gru_out)

    def _masked_pool(args):
        feats, scores, mask = args
        m_bool = tf.expand_dims(mask, axis=-1)
        m_float = tf.cast(m_bool, feats.dtype)
        masked_scores = tf.where(m_bool, scores, tf.fill(tf.shape(scores), -1e9))
        weights = tf.nn.softmax(masked_scores, axis=1)
        attn_pool = tf.reduce_sum(feats * weights, axis=1)
        mean_pool = tf.reduce_sum(feats * m_float, axis=1) / tf.maximum(
            tf.reduce_sum(m_float, axis=1), 1.0
        )
        return tf.concat([attn_pool, mean_pool], axis=-1)

    pooled = layers.Lambda(
        _masked_pool,
        output_shape=lambda s: (s[0][0], s[0][2] * 2),
        name="sentence_masked_pool",
    )([gru_out, attn_scores, conv_mask])

    sent_h = layers.Dense(160, activation="relu", kernel_regularizer=reg, name="sentence_proj")(pooled)
    sent_h = layers.LayerNormalization(name="sentence_norm")(sent_h)
    sent_h = layers.Dropout(0.3, name="sentence_dropout")(sent_h)
    sentence_logits = layers.Dense(
        num_sentences, kernel_regularizer=reg, name="sentence_logits"
    )(sent_h)

    return Model(
        inputs=inputs,
        outputs={"ctc_logits": ctc_logits, "sentence_logits": sentence_logits},
        name="SignSetu_ISL_MultiTask",
    )


if __name__ == "__main__":
    model = build_isl_multitask_model()

    print("=" * 55)
    print("SIGNSETU ISL MULTI-TASK MODEL")
    print("=" * 55)
    print("Input shape:", model.input_shape)
    print("Output shapes:", {k: v.shape for k, v in model.output.items()})
    print("Parameters:", f"{model.count_params():,}")

    sample = tf.random.normal((2, 180, FEATURE_DIM))
    output = model(sample, training=False)

    print("CTC output:", output["ctc_logits"].shape)
    print("Sentence output:", output["sentence_logits"].shape)
    print("Model test: Working")
