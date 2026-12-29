# EDI - SignSetu

**Live Web Portal (Vercel):** [https://signsetu-indol.vercel.app](https://signsetu-indol.vercel.app)

SignSetu is an end-to-end Sign Language Recognition and Translation project supporting **Indian Sign Language (ISL)** sentence translation (CTC + multi-task sentence model), **American Sign Language (How2Sign)** sequence-to-sequence experiments, and **real-time quick-sign / digit recognition** via a Next.js Vercel portal + Streamlit ML backend.

## Project Structure

- `web/` — Next.js 16 frontend deployed on Vercel ([`signsetu-indol.vercel.app`](https://signsetu-indol.vercel.app)) featuring React Bits `<DarkVeil />`, left-docked `<StaggeredMenu />`, live Hugging Face Space embedding, webcam framing preview, and a searchable 238-class bilingual ISL dictionary.
- `Dockerfile`, `streamlit_app.py`, `requirements.txt`, `packages.txt` — Root deployment configuration for hosting the TensorFlow + MediaPipe + Streamlit backend on Hugging Face Spaces or Streamlit Cloud.
- `edi model/app.py` — Unified Streamlit web app supporting:
  1. **ISL Sentence Translator (v3/v4)**: Test held-out dataset clips or upload `.mp4`/`.mov`/`.avi`/`.mkv`/`.webm` videos to get predicted ISL gloss, English translation, Marathi translation (for ISLVT sentences), and browser speech output.
  2. **Quick Signs & Live Camera (0–10)**: Video upload and live WebRTC camera recognition (`signsetu.py` + `signsetu_model.keras`).
- `edi model/signsetu_isl_model.py` — 272-dim camera-yaw-aligned, torso-scaled, wrist-relative MediaPipe feature extractor (`extract_view_invariant_features`) and multi-task `Conv1D + Bidirectional(GRU)` backbone (`build_isl_model`, `build_isl_multitask_model`).
- `edi model/signsetu_isl_prepare_combined.py` — Extracts MediaPipe Holistic `(T, 1633)` landmarks from `ISL_CSLRT_Corpus`, merges with `isl_dataset` (ISLVT), and builds leak-free recording-level splits in `isl_combined_v4/` (`612` train / `114` validation / `113` test, `308` gloss tokens, `177` unique sentences, `0` OOV tokens).
- `edi model/signsetu_isl_prepare_v3_splits.py` — Rebuilds leak-free splits and normalized gloss vocabulary for `isl_dataset_v3/`.
- `edi model/signsetu_isl_train_v3_cpu.py` — CPU-safe joint CTC + attention-pooled sentence classifier training script with `CosineDecay`, augmentation, and hybrid lexicon rescoring.
- `edi model/signsetu_isl_inference.py` — Video landmark extraction + hybrid CTC/sentence inference (`load_isl_v3_bundle`, `predict_from_video`, `predict_from_v3_sequence`).
- `edi model/signsetu_isl_checkpoints_v3/` — Trained weights (`isl_ctc_v3_cpu_best.weights.h5`), normalization statistics (`isl_v3_norm_stats.npz`), and sentence catalog (`isl_v3_sentences.json`).
- `edi model/signsetu_how2sign_app.py`, `edi model/signsetu_model.py`, `edi model/signsetu_train.py`, `edi model/signsetu_inference.py` — How2Sign ASL BiLSTM+GRU seq2seq experiments.
- `research papers/`, `EDI_05_new_updated.pdf`, `EDI1_MidSem_SignSetu.pptx` — Project reports, slides, and reference papers.

## Running the Streamlit App

> **Note:** Raw video corpora (`ISLVT`, `ISL_CSLRT_Corpus`), extracted `.npy` sequence folders, and local virtual environments are excluded via `.gitignore`. All metadata CSVs, vocabularies, and trained model checkpoints are included so inference works out of the box.

```bash
cd "edi model"
python -m streamlit run app.py
```

Key Python dependencies: `tensorflow`, `mediapipe`, `opencv-python`, `numpy`, `pandas`, `streamlit`, `streamlit-webrtc`, `av`, `sentencepiece`, `scikit-learn`, `openpyxl`.

## Retraining on the Combined ISL Dataset

1. Place the raw `isl_dataset/` and `ISL_CSLRT_Corpus/Videos_Sentence_Level/` folders inside `edi model/`.
2. Build the unified dataset and splits:
   ```bash
   cd "edi model"
   python signsetu_isl_prepare_combined.py --workers 6
   ```
3. Train the multi-task ISL model:
   ```bash
   python signsetu_isl_train_v3_cpu.py --dataset isl_combined_v4 --epochs 55 --batch-size 16 --lr 0.0025
   ```
