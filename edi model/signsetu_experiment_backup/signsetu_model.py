
import tensorflow as tf

# ==========================================
# SIGNSETU MODEL CONFIGURATION
# ==========================================

INPUT_FEATURES = 411
VOCAB_SIZE = 800

ENCODER_UNITS = 64
DECODER_UNITS = 128
EMBEDDING_DIM = 128

DROPOUT = 0.2


# ==========================================
# SIGNSETU SEQUENCE-TO-SEQUENCE MODEL
# ==========================================

class SignSetuModel(tf.keras.Model):

    def __init__(self):
        super().__init__()

        # ----------------------------------
        # ENCODER: BiLSTM
        # ----------------------------------
        self.encoder = tf.keras.layers.Bidirectional(
            tf.keras.layers.LSTM(
                ENCODER_UNITS,
                return_sequences=True,
                return_state=True,
                dropout=DROPOUT
            )
        )

        # Combine encoder forward and backward hidden states
        self.initial_state_layer = tf.keras.layers.Dense(
            DECODER_UNITS,
            activation="tanh"
        )

        # ----------------------------------
        # TOKEN EMBEDDING
        # ----------------------------------
        self.embedding = tf.keras.layers.Embedding(
            input_dim=VOCAB_SIZE,
            output_dim=EMBEDDING_DIM,
            mask_zero=True
        )

        # ----------------------------------
        # DECODER: GRU
        # ----------------------------------
        self.decoder = tf.keras.layers.GRU(
            DECODER_UNITS,
            return_sequences=True,
            return_state=True,
            dropout=DROPOUT
        )

        # ----------------------------------
        # ATTENTION
        # ----------------------------------
        self.attention = tf.keras.layers.AdditiveAttention(
            use_scale=True
        )

        # ----------------------------------
        # OUTPUT LAYERS
        # ----------------------------------
        self.output_projection = tf.keras.layers.Dense(
            DECODER_UNITS,
            activation="relu"
        )

        self.output_layer = tf.keras.layers.Dense(
            VOCAB_SIZE
        )

    # ======================================
    # FORWARD PASS
    # ======================================

    def call(self, inputs, training=False):

        keypoints, decoder_tokens = inputs

        # Mask padded frames
        frame_mask = tf.reduce_any(
            tf.not_equal(keypoints, 0.0),
            axis=-1
        )

        # ----------------------------------
        # ENCODE SIGNING SEQUENCE
        # ----------------------------------

        (
            encoder_outputs,
            forward_h,
            forward_c,
            backward_h,
            backward_c
        ) = self.encoder(
            keypoints,
            mask=frame_mask,
            training=training
        )

        # Combine forward and backward hidden states
        combined_state = tf.concat(
            [forward_h, backward_h],
            axis=-1
        )

        # Convert encoder state to decoder state
        decoder_initial_state = self.initial_state_layer(
            combined_state
        )

        # ----------------------------------
        # EMBED ENGLISH TOKENS
        # ----------------------------------

        decoder_embeddings = self.embedding(
            decoder_tokens
        )

        decoder_mask = tf.not_equal(
            decoder_tokens,
            0
        )

        # ----------------------------------
        # DECODE
        # ----------------------------------

        (
            decoder_outputs,
            decoder_state
        ) = self.decoder(
            decoder_embeddings,
            initial_state=decoder_initial_state,
            mask=decoder_mask,
            training=training
        )

        # ----------------------------------
        # ATTENTION OVER SIGNING FRAMES
        # ----------------------------------

        context = self.attention(
            [decoder_outputs, encoder_outputs],
            mask=[decoder_mask, frame_mask],
            training=training
        )

        # ----------------------------------
        # COMBINE DECODER + CONTEXT
        # ----------------------------------

        combined = tf.concat(
            [decoder_outputs, context],
            axis=-1
        )

        combined = self.output_projection(
            combined
        )

        # ----------------------------------
        # PREDICT VOCABULARY TOKENS
        # ----------------------------------

        logits = self.output_layer(
            combined
        )

        return logits


# ==========================================
# MODEL ARCHITECTURE TEST
# ==========================================

def main():

    print("=" * 50)
    print("SIGNSETU MODEL ARCHITECTURE TEST")
    print("=" * 50)

    print("TensorFlow:", tf.__version__)
    print("GPU devices:", tf.config.list_physical_devices("GPU"))

    model = SignSetuModel()

    # Dummy keypoint input
    dummy_keypoints = tf.random.normal(
        shape=(4, 120, INPUT_FEATURES)
    )

    # Dummy decoder input tokens
    dummy_tokens = tf.random.uniform(
        shape=(4, 30),
        minval=4,
        maxval=VOCAB_SIZE,
        dtype=tf.int32
    )

    print("\nRunning forward pass...")

    output = model(
        [dummy_keypoints, dummy_tokens],
        training=False
    )

    # --------------------------------------
    # RESULTS
    # --------------------------------------

    print("\nMODEL TEST RESULTS")
    print("-" * 40)

    print("Input keypoints:", dummy_keypoints.shape)
    print("Input tokens:", dummy_tokens.shape)
    print("Output logits:", output.shape)
    print("Expected output:", (4, 30, VOCAB_SIZE))
    print("Total parameters:", model.count_params())

    finite_check = tf.reduce_all(
        tf.math.is_finite(output)
    )

    print(
        "Output contains only finite values:",
        bool(finite_check.numpy())
    )

    # --------------------------------------
    # MODEL SUMMARY
    # --------------------------------------

    print("\nModel architecture:")
    model.summary()

    print("\nSIGNSETU MODEL TEST COMPLETED!")


if __name__ == "__main__":
    main()
