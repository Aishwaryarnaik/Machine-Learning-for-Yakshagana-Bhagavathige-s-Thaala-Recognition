import streamlit as st
import librosa
import numpy as np
import pandas as pd
import joblib
import base64
from collections import Counter
from scipy.signal import butter, lfilter

# === Load models ===
clf = joblib.load('thala_classifier.pkl')
scaler = joblib.load('scaler.pkl')
le = joblib.load('label_encoder.pkl')

# === Highpass Filter ===
def highpass_filter(y, sr, cutoff=100, order=5):
    nyq = 0.5 * sr
    normal_cutoff = cutoff / nyq
    b, a = butter(order, normal_cutoff, btype='high', analog=False)
    return lfilter(b, a, y)

# === Feature Extraction ===
def extract_features(segment, sr):
    segment = highpass_filter(segment, sr)
    spectral_centroid = np.mean(librosa.feature.spectral_centroid(y=segment, sr=sr))
    flatness = np.mean(librosa.feature.spectral_flatness(y=segment))
    rms = np.mean(librosa.feature.rms(y=segment))
    rolloff = np.mean(librosa.feature.spectral_rolloff(y=segment, sr=sr))
    mfccs = librosa.feature.mfcc(y=segment, sr=sr, n_mfcc=1)
    mfcc1 = np.mean(mfccs[0]) if mfccs.shape[0] > 0 else 0
    return [rms, spectral_centroid, flatness, rolloff, mfcc1]

# === Background and UI Alignment Styling ===
def set_custom_style(image_file):
    with open(image_file, "rb") as img_file:
        encoded = base64.b64encode(img_file.read()).decode()
    st.markdown(f"""
        <style>
        .stApp {{
            background-image: url("data:image/jpg;base64,{encoded}");
            background-size: cover;
background-position: center;

            background-repeat: no-repeat;
            background-attachment: fixed;
        }}
        .container {{
            display: flex;
    justify-content: flex-end;
    padding: 2rem;
    width: 100%;
    box-sizing: border-box;
        }}
        
        .title {{
            font-size: 1.8rem;
            font-weight: bold;
            text-align: center;
            margin-bottom: 1.5rem;
            color: #222;
        }}
        </style>
    """, unsafe_allow_html=True)

# === Apply Styles ===
set_custom_style("b5.jpg")

# === UI Container ===
st.markdown('<div class="container"><div class="content">', unsafe_allow_html=True)

# === UI Content ===
st.markdown('<div class="title">🎶 Yakshagana Thala Detection</div>', unsafe_allow_html=True)

uploaded_file = st.file_uploader("Upload a WAV file", type=["wav"])

if uploaded_file is not None:
    st.audio(uploaded_file, format='audio/wav')
    try:
        y, sr = librosa.load(uploaded_file, sr=None)
        y = highpass_filter(y, sr)
        onset_env = librosa.onset.onset_strength(y=y, sr=sr)
        onset_frames = librosa.onset.onset_detect(onset_envelope=onset_env, sr=sr)
        onset_times = librosa.frames_to_time(onset_frames, sr=sr)

        all_votes = []
        feature_cols = ['RMS', 'SpectralCentroid', 'Flatness', 'Rolloff', 'MFCC1']
        cycle_beats_list = [3, 5, 10]

        for cycle_beats in cycle_beats_list:
            total_cycles = len(onset_times) // cycle_beats
            for i in range(total_cycles):
                start_idx = i * cycle_beats
                end_idx = start_idx + cycle_beats
                if end_idx > len(onset_times):
                    continue
                start_time = onset_times[start_idx]
                end_time = onset_times[end_idx - 1]
                segment = y[int(start_time * sr): int(end_time * sr)]

                if len(segment) < sr * 0.3:
                    continue

                features = extract_features(segment, sr)
                features_df = pd.DataFrame([features], columns=feature_cols)
                features_scaled = scaler.transform(features_df)
                features_scaled_df = pd.DataFrame(features_scaled, columns=features_df.columns)

                pred_encoded = clf.predict(features_scaled_df)
                pred_label = le.inverse_transform(pred_encoded)[0]
                all_votes.append(pred_label)

        if all_votes:
            final_label, _ = Counter(all_votes).most_common(1)[0]
            st.success(f"✅ Final Detected Thala: **'{final_label}'**")
        else:
            st.warning("⚠️ No valid prediction made.")
    except Exception as e:
        st.error(f"❌ Error: {e}")

# === End Container ===
st.markdown('</div></div>', unsafe_allow_html=True)
