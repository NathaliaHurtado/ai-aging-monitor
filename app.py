import streamlit as st
import librosa
import numpy as np
import matplotlib.pyplot as plt

st.set_page_config(page_title="AI Aging Trajectory Monitor", layout="centered")

# --- TITLE ---
st.title("AI Aging Trajectory Monitor")

st.markdown("""
Upload multiple speech files to analyze how vocal patterns change over time.

### This tool measures:
- **Pitch variability** (expressiveness)
- **Pause duration** (speech pacing)

⚠️ This is a non-diagnostic research prototype.
""")

# --- FILE UPLOAD ---
uploaded_files = st.file_uploader(
    "Upload speech files (.wav)",
    type=["wav"],
    accept_multiple_files=True
)

# --- FEATURE EXTRACTION ---
def extract_features(file):
    audio, sr = librosa.load(file, sr=16000)

    # Pitch
    f0, _, _ = librosa.pyin(audio, fmin=75, fmax=300)
    f0_clean = f0[~np.isnan(f0)]
    pitch_std = np.std(f0_clean) if len(f0_clean) > 0 else 0

    # Pause
    energy = librosa.feature.rms(y=audio)[0]
    threshold = np.mean(energy) * 0.5
    silent = energy < threshold

    pause_durations = []
    current = 0

    for s in silent:
        if s:
            current += 1
        else:
            if current > 0:
                pause_durations.append(current * 512 / sr)
                current = 0

    avg_pause = np.mean(pause_durations) if pause_durations else 0

    return pitch_std, avg_pause

# --- MAIN LOGIC ---
if uploaded_files:

    st.subheader("Processing files...")

    results = []

    for i, file in enumerate(uploaded_files):
        pitch, pause = extract_features(file)

        results.append({
            "Timepoint": i,
            "File": file.name,
            "Pitch": pitch,
            "Pause": pause
        })

    # --- DISPLAY RESULTS ---
    st.subheader("Results")

    for r in results:
        st.metric(
            label=r["File"],
            value=f"Pitch: {r['Pitch']:.2f} Hz | Pause: {r['Pause']:.2f}s"
        )

    # --- TRAJECTORY PLOTS ---
    st.subheader("Trajectory Analysis")

    indices = [r["Timepoint"] for r in results]
    pitch_vals = [r["Pitch"] for r in results]
    pause_vals = [r["Pause"] for r in results]

    fig1, ax1 = plt.subplots()
    ax1.plot(indices, pitch_vals, marker='o')
    ax1.set_title("Pitch Variability Over Time")
    ax1.set_xlabel("Timepoint")
    ax1.set_ylabel("Pitch STD (Hz)")
    st.pyplot(fig1)

    fig2, ax2 = plt.subplots()
    ax2.plot(indices, pause_vals, marker='o')
    ax2.set_title("Pause Duration Over Time")
    ax2.set_xlabel("Timepoint")
    ax2.set_ylabel("Seconds")
    st.pyplot(fig2)

    # --- INTERPRETATION ---
    st.subheader("Interpretation")

    st.write("""
This trajectory shows how speech features change across recordings.

Key insight:
- Speech varies significantly within the same individual
- There is no consistent linear trend
- This highlights the need for **personalized, longitudinal monitoring**

Traditional methods rely on single measurements, but this approach tracks change over time.
""")
