
import tensorflow as tf

# ==========================================
# SIGNSETU MULTI-STREAM MODEL
# ==========================================

VOCAB_SIZE = 800

BODY_FEATURES = 75
FACE_FEATURES = 210
HAND_FEATURES = 126

STREAM_UNITS = 32
DECODER_UNITS = 128
EMBEDDING_DIM = 128
DROPOUT = 0.2


class SignSetuMultiStream(tf.keras.Model):

    def __init__(self):
        super().__init__()

        # Separate temporal encoders
        self.body_encoder = tf.keras.layers.Bidirectional(
            tf.keras.layers.LSTM(
                STREAM_UNITS,
                return_sequences=True,
                dropout=DROPOUT
            )
        )

        self.face_encoder = tf.keras.layers.Bidirectional(
            tf.keras.layers.LSTM(
                STREAM_UNITS,
                return_sequences=True,
                dropout=DROPOUT
            )
        )

        self.hand_encoder = tf.keras.layers.Bidirectional(
            tf.keras.layers.LSTM(
                STREAM_UNITS,
                return_sequences=True,
                dropout=DROPOUT
            )
        )

        # Fuse the three representations
        self.fusion = tf.keras.layers.Dense(
            DECODER_UNITS,
            activation="tanh"
        )

        self.encoder_projection = tf.keras.layers.Dense(
            DECODER_UNITS,
            activation="tanh"
        )

        # Decoder
        self.embedding = tf.keras.layers.Embedding(
            VOCAB_SIZE,
            EMBEDDING_DIM,
            mask_zero=True
        )

        self.decoder = tf.keras.layers.GRU(
            DECODER_UNITS,
            return_sequences=True,
            return_state=True,
            dropout=DROPOUT
        )

        # Attention
        self.attention = tf.keras.layers.AdditiveAttention(
            use_scale=True
        )

        self.output_projection = tf.keras.layers.Dense(
            DECODER_UNITS,
            activation="relu"
        )

        self.output_layer = tf.keras.layers.Dense(
            VOCAB_SIZE
        )

    def call(self, inputs, training=False):

        keypoints, decoder_tokens = inputs

        # Input feature groups
        body = keypoints[:, :, :BODY_FEATURES]
        face = keypoints[:, :, BODY_FEATURES:
                          BODY_FEATURES + FACE_FEATURES]
        hands = keypoints[:, :, BODY_FEATURES + FACE_FEATURES:]

        # Padding mask based on complete input frames
        frame_mask = tf.reduce_any(
            tf.not_equal(keypoints, 0.0),
            axis=-1
        )

        # Encode each stream
        body_features = self.body_encoder(
            body, mask=frame_mask, training=training
        )

        face_features = self.face_encoder(
            face, mask=frame_mask, training=training
        )

        hand_features = self.hand_encoder(
            hands, mask=frame_mask, training=training
        )

        # Combine streams
        fused = tf.concat(
            [body_features, face_features, hand_features],
            axis=-1
        )

        encoder_outputs = self.fusion(fused)

        # Initial decoder state from masked mean
        mask_float = tf.cast(frame_mask, tf.float32)

        pooled = tf.reduce_sum(
            encoder_outputs * mask_float[:, :, None],
            axis=1
        ) / tf.maximum(
            tf.reduce_sum(mask_float, axis=1, keepdims=True),
            1.0
        )

        initial_state = self.encoder_projection(pooled)

        # Decoder
        decoder_embeddings = self.embedding(decoder_tokens)

        decoder_mask = tf.not_equal(decoder_tokens, 0)

        decoder_outputs, _ = self.decoder(
            decoder_embeddings,
            initial_state=initial_state,
            mask=decoder_mask,
            training=training
        )

        # Attention
        context = self.attention(
            [decoder_outputs, encoder_outputs],
            mask=[decoder_mask, frame_mask],
            training=training
        )

        combined = tf.concat(
            [decoder_outputs, context],
            axis=-1
        )

        combined = self.output_projection(combined)

        return self.output_layer(combined)


if __name__ == "__main__":

    model = SignSetuMultiStream()

    dummy_keypoints = tf.random.normal((2, 40, 411))
    dummy_tokens = tf.ones((2, 10), dtype=tf.int32)

    output = model(
        [dummy_keypoints, dummy_tokens],
        training=False
    )

    print("Output shape:", output.shape)
    print("Expected:", (2, 10, VOCAB_SIZE))
    print("Parameters:", model.count_params())
    print(
        "Finite output:",
        bool(tf.reduce_all(tf.math.is_finite(output)).numpy())
    )
