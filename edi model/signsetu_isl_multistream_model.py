
import tensorflow as tf
from tensorflow.keras import layers, Model


def build_isl_multistream_model(num_classes=145):
    """
    Experimental multi-stream ISL gloss recognition model.

    Input: 1633 MediaPipe features per frame.
    Output: CTC logits over the gloss vocabulary.
    """

    inputs = layers.Input(
        shape=(None, 1633),
        name="landmark_sequence"
    )

    # Split the four landmark streams.
    pose = layers.Lambda(
        lambda x: x[:, :, 0:99],
        name="pose_features"
    )(inputs)

    face = layers.Lambda(
        lambda x: x[:, :, 99:1503],
        name="face_features"
    )(inputs)

    left_hand = layers.Lambda(
        lambda x: x[:, :, 1503:1566],
        name="left_hand_features"
    )(inputs)

    right_hand = layers.Lambda(
        lambda x: x[:, :, 1566:1629],
        name="right_hand_features"
    )(inputs)

    flags = layers.Lambda(
        lambda x: x[:, :, 1629:1633],
        name="detection_flags"
    )(inputs)

    # Independent temporal encoders.
    def temporal_stream(x, name, units):
        x = layers.Dense(
            units,
            activation="relu",
            name=f"{name}_projection"
        )(x)

        x = layers.Conv1D(
            units,
            kernel_size=3,
            strides=2,
            padding="same",
            activation="relu",
            name=f"{name}_convolution"
        )(x)

        x = layers.Bidirectional(
            layers.GRU(
                units // 2,
                return_sequences=True,
                dropout=0.1
            ),
            name=f"{name}_gru"
        )(x)

        return x

    pose_encoded = temporal_stream(pose, "pose", 64)
    face_encoded = temporal_stream(face, "face", 32)
    left_encoded = temporal_stream(left_hand, "left_hand", 32)
    right_encoded = temporal_stream(right_hand, "right_hand", 32)

    # Match the temporal resolution of the detection flags.
    flags = layers.Conv1D(
        4,
        kernel_size=3,
        strides=2,
        padding="same",
        activation="relu",
        name="flag_convolution"
    )(flags)

    # Late fusion after independent temporal learning.
    x = layers.Concatenate(
        name="late_stream_fusion"
    )([
        pose_encoded,
        face_encoded,
        left_encoded,
        right_encoded,
        flags
    ])

    x = layers.Dense(
        128,
        activation="relu",
        name="fusion_dense"
    )(x)

    x = layers.Dropout(0.25)(x)

    x = layers.Bidirectional(
        layers.LSTM(
            64,
            return_sequences=True,
            dropout=0.2
        ),
        name="shared_decoder_encoder"
    )(x)

    x = layers.Dropout(0.25)(x)

    logits = layers.Dense(
        num_classes,
        name="ctc_logits"
    )(x)

    return Model(
        inputs=inputs,
        outputs=logits,
        name="SignSetu_ISL_MultiStream"
    )


if __name__ == "__main__":
    model = build_isl_multistream_model()

    print("=" * 55)
    print("SIGNSETU ISL MULTI-STREAM MODEL")
    print("=" * 55)

    print("Input:", model.input_shape)
    print("Output:", model.output_shape)
    print("Parameters:", f"{model.count_params():,}")

    sample = tf.random.normal((1, 180, 1633))
    output = model(sample, training=False)

    print("Test output:", output.shape)
    print("Architecture test: PASSED")

