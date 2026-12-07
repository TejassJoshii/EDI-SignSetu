import json
import os
import streamlit as st
import streamlit.components.v1 as components
import pandas as pd

import how2sign_data as data
import signsetu_inference as inference


st.set_page_config(
    page_title="SignSetu - How2Sign",
    page_icon="🤟",
    layout="centered"
)


@st.cache_resource
def get_model():
    return inference.load_model()


@st.cache_data
def get_test_data():
    return pd.read_csv(
        os.path.join(data.SPLIT_DIR, "test.csv")
    )


st.title("🤟 SignSetu")
st.subheader("How2Sign Continuous Sign Language Translator")

st.markdown(
    "Translate preprocessed American Sign Language sequences "
    "into English using the experimental How2Sign Seq2Seq model."
)

st.warning(
    "Experimental checkpoint notice: per `how2sign_eval_results.txt`, this How2Sign "
    "Seq2Seq checkpoint exhibits mode collapse (0/195 exact matches). For the active "
    "ISL sentence translator and live sign recognizer, run `app.py`."
)

try:
    with st.spinner("Loading trained SignSetu model..."):
        model = get_model()

    st.success("Model loaded successfully!")

except Exception as e:
    st.error(f"Could not load model: {e}")
    st.stop()


try:
    df = get_test_data()
except Exception as e:
    st.error(f"Could not load test dataset: {e}")
    st.stop()


st.divider()

st.header("1. Select a signing clip")

selected_index = st.selectbox(
    "Choose a test example",
    range(len(df)),
    format_func=lambda i: (
        f"{df.iloc[i]['filename']} — "
        f"{str(df.iloc[i]['sentence'])[:65]}"
    )
)

selected_row = df.iloc[selected_index]

st.caption(f"Selected clip: {selected_row['filename']}")

if st.button("Translate Sign Language", type="primary"):
    try:
        with st.spinner("Preparing signing sequence..."):
            sequence = data.prepare_sequence(
                selected_row["filename"]
            )

        if sequence is None:
            st.error("This clip does not contain enough valid frames.")
            st.stop()

        with st.spinner("Generating English translation..."):
            prediction = inference.generate_translation(
                model,
                sequence
            )

        st.session_state["prediction"] = prediction
        st.session_state["reference"] = str(
            selected_row["sentence"]
        )
        st.session_state["clip"] = str(
            selected_row["filename"]
        )

    except Exception as e:
        st.error(f"Translation failed: {e}")


if "prediction" in st.session_state:

    st.divider()
    st.header("2. Translation result")

    prediction = st.session_state["prediction"]

    st.markdown("**Predicted English translation**")

    if prediction.strip():
        st.success(prediction)
    else:
        st.warning("The model returned an empty translation.")

    st.markdown("**Reference English sentence**")
    st.info(st.session_state["reference"])

    st.caption(
        "The reference is the dataset's English annotation. "
        "It is shown for comparison, not used as model input."
    )

    if prediction.strip():
        if st.button("🔊 Speak translation"):
            speech_text = json.dumps(prediction)

            components.html(
                f"""
                <script>
                const text = {speech_text};
                window.speechSynthesis.cancel();
                const utterance =
                    new SpeechSynthesisUtterance(text);
                utterance.lang = "en-US";
                window.speechSynthesis.speak(utterance);
                </script>
                <p>Speaking translation...</p>
                """,
                height=45
            )

st.divider()

st.caption(
    "SignSetu | ASL to English | "
    "BiLSTM Encoder + GRU Decoder + Attention"
)
