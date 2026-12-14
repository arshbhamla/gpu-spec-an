import os
import re
import time
import tempfile
import subprocess
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from scipy.signal import find_peaks


# config
st.set_page_config(
    page_title="Spectrum Analyzer Website ECE641",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded"

)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CUDA_EXECUTABLE = os.path.join(
    BASE_DIR, "bin", "spectrum_analyzer"
)
WINDOWS_EXECUTABLE = CUDA_EXECUTABLE + ".exe"


# design
st.markdown("""
<style>

/* Main background */

.stApp {
    background-color: #000000;
    color: #FFFFFF;
}

.main .block-container {
    padding-top: 2.5rem;
    padding-bottom: 3rem;
    max-width: 1500px;
}

/* Sidebar */

[data-testid="stSidebar"] {
    background-color: #080808;
    border-right: 1px solid #262626;
}

/* Headings */

h1, h2, h3, h4 {
    color: #FFFFFF !important;
    font-weight: 600 !important;
    letter-spacing: -0.8px;
}

/* Text */

.stMarkdown p {
    color: #999999;
}

/* Dividers */

hr {
    border-color: #262626 !important;
}

/* Metrics */

[data-testid="stMetric"] {
    background-color: #080808;
    border: 1px solid #262626;
    padding: 20px;
    border-radius: 0px;
}

[data-testid="stMetricLabel"] {
    color: #888888 !important;
    font-size: 12px;
    text-transform: uppercase;
    letter-spacing: 1px;
}

[data-testid="stMetricValue"] {
    color: #FFFFFF !important;
    font-size: 26px;
    font-weight: 600;
}

/* Buttons */

.stButton > button {
    background-color: #FFFFFF;
    color: #000000;
    border: 1px solid #FFFFFF;
    border-radius: 0px;
    height: 48px;
    width: 100%;
    font-weight: 700;
    letter-spacing: 1px;
}

.stButton > button:hover {
    background-color: #000000;
    color: #FFFFFF;
    border: 1px solid #FFFFFF;
}

/* Download button */

.stDownloadButton > button {
    background-color: #FFFFFF;
    color: #000000;
    border: 1px solid #FFFFFF;
    border-radius: 0px;
    font-weight: 600;
    width: 100%;
}

.stDownloadButton > button:hover {
    background-color: #000000;
    color: #FFFFFF;
    border: 1px solid #FFFFFF;
}

/* Inputs */

.stSelectbox > div > div,
.stNumberInput input {
    background-color: #080808 !important;
    color: #FFFFFF !important;
    border-radius: 0px !important;
}

/* Sliders */

.stSlider [data-baseweb="slider"] {
    color: #FFFFFF;
}

/* Dataframes */

[data-testid="stDataFrame"] {
    border: 1px solid #262626;
}

/* Expanders */

[data-testid="stExpander"] {
    border: 1px solid #262626;
    border-radius: 0px;
}

/* Status messages */

.stAlert {
    background-color: #080808;
    border: 1px solid #333333;
    border-radius: 0px;
}

/* Captions */

.stCaption {
    color: #777777 !important;
}

/* Sidebar labels */

[data-testid="stSidebar"] label {
    color: #CCCCCC !important;
}

</style>
""", unsafe_allow_html=True)

# signal generator 
def generate_signal(waveform, n, sample_rate, frequency, amplitude, noise_level, second_frequency, second_amplitude, phase):

    t = np.arange(n, dtype=np.float64) / sample_rate

    angle = (
        2 * np.pi * frequency * t
        + np.deg2rad(phase)
    )

    # generates the waveform based on what was instructed
    if waveform == "Sine":
        signal = amplitude * np.sin(angle)
    elif waveform == "Square":
        signal = amplitude * np.sign(np.sin(angle))
    elif waveform == "Triangle":
        signal = amplitude * (2 / np.pi* np.arcsin(np.sin(angle)))
    elif waveform == "Sawtooth":
        signal = amplitude * (2 * (frequency * t - np.floor(frequency * t + 0.5)))
    elif waveform == "Chirp (FM)":
        duration = n / sample_rate
        end_frequency = second_frequency
        k = (end_frequency - frequency) / duration
        signal = amplitude * np.sin(2 * np.pi * (frequency * t + 0.5 * k * t**2))
    elif waveform == "White Noise":
        signal = amplitude * np.random.normal(0, 1, n)
    elif waveform == "2 tone":
        signal = (
            amplitude * np.sin(angle)
            + second_amplitude * np.sin(
                2 * np.pi * second_frequency * t
            )
        )
    else:
        signal = np.zeros(n)

    # adds the noise onto the signal
    if noise_level > 0:
        signal += np.random.normal(0, noise_level, n)

    return (signal).astype(np.float32)


# plotting the waveform
def waveform_plot(signal, sample_rate):
    preview_size = min(len(signal), 5000)

    t = (np.arange(preview_size)/ sample_rate* 1e6)
    fig = go.Figure()
    fig.add_trace(
        go.Scattergl(
            x=t,
            y=signal[:preview_size],
            mode="lines",
            line=dict(
                color="#FFFFFFFF",
                width=1.5
            ),
            name="Input waveform"
        )
    )

    fig.update_layout(
        title="INPUT SIGNAL",
        template="plotly_dark",
        paper_bgcolor="#080808",
        plot_bgcolor="#000000",
        font=dict(color="#FFFFFF"),
        height=280,
        margin=dict(l=20, r=20, t=50, b=30),
        xaxis_title="Time (µs)",
        yaxis_title="Amplitude",
        showlegend=False
    )
    return fig


# running cuda
def run_cuda(signal, sample_rate, window, n):
    if os.name == "nt":
        executable = WINDOWS_EXECUTABLE
    else:
        executable = CUDA_EXECUTABLE

    # make sure the cuda file exists
    if not os.path.isfile(executable):
        raise FileNotFoundError(f"Couldn't find this executable file: {executable}")

    # convert real samples to complex64
    complex_signal = np.asarray(signal, dtype=np.float32).astype(np.complex64)

    # temp folder for cuda to run the executable and get results
    with tempfile.TemporaryDirectory() as temp_dir:
        input_path = os.path.join(temp_dir, "input.bin")
        output_path = os.path.join(temp_dir, "spectrum.csv")
        complex_signal.tofile(input_path)

        command = [executable, input_path, output_path, str(n), str(sample_rate), window.lower()]
        start = time.perf_counter()

        # maybe to make this not hard-coded in the future
        cuda_path = (r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5")
        env = os.environ.copy()
        env["CUDA_PATH"] = cuda_path
        env["PATH"] = (cuda_path + r"\bin\x64;" + cuda_path + r"\bin;" + env["PATH"])

        result = subprocess.run(command, capture_output=True, text=True, timeout=180, check=False, env=env)
        elapsed = time.perf_counter() - start

        if result.returncode != 0:
            raise RuntimeError(result.stderr or result.stdout
                or "CUDA execution failed."
            )
        if not os.path.isfile(output_path):
            raise RuntimeError(
                "CUDA did not produce a spectrum file."
            )

        spectrum = pd.read_csv(output_path)
        # get the data then delete the temp folder
        return spectrum.copy(), result.stdout, elapsed


# detecting peaks in fft
def detect_peaks(spectrum, minimum_distance=5):
    frequencies = spectrum["Frequency_Hz"].to_numpy()
    magnitudes = spectrum["Amplitude_dBFS"].to_numpy()
    indices, properties = find_peaks(magnitudes, distance=minimum_distance, prominence=3)
    indices = indices[
        np.argsort(magnitudes[indices])[::-1]
    ][:15]
    peaks = pd.DataFrame({
        "Frequency (Hz)": frequencies[indices],
        "Amplitude (dBFS)": magnitudes[indices]
    })
    return peaks


# graphing the spectrum
def spectrum_plot(spectrum):
    frequencies = (spectrum["Frequency_Hz"].to_numpy() / 1000)
    magnitudes = spectrum["Amplitude_dBFS"].to_numpy()

    fig = go.Figure()
    fig.add_trace(
        go.Scattergl(
            x=frequencies,
            y=magnitudes,
            mode="lines",
            line=dict(
                color="#FFFFFF",
                width=1.5
            ),
            fill="tozeroy",
            fillcolor="rgba(255,255,255,0.06)",
            name="Spectrum"
        )
    )

    peaks = detect_peaks(spectrum)

    if not peaks.empty:
        fig.add_trace(
            go.Scattergl(
                x=peaks["Frequency (Hz)"] / 1000,
                y=peaks["Amplitude (dBFS)"],
                mode="markers",
                marker=dict(
                    color="#FFFFFF",
                    size=9,
                    symbol="circle"
                ),
                name="Detected Peaks"
            )
        )


    fig.update_layout(
        title="RF FREQUENCY SPECTRUM",
        template="plotly_dark",
        paper_bgcolor="#080808",
        plot_bgcolor="#000000",
        font=dict(color="#FFFFFF"),
        height=480,
        margin=dict(l=30, r=30, t=60, b=40),
        xaxis_title="Frequency (kHz)",
        yaxis_title="Amplitude (dBFS)",
        hovermode="x unified",
        legend=dict(
            orientation="h",
            y=1.12
        )
    )

    fig.update_xaxes(
        showgrid=True,
        gridcolor="#222222"
    )

    fig.update_yaxes(
        showgrid=True,
        gridcolor="#222222"
    )

    return fig


# header
st.markdown("# Spectrum Analyzer on GPU")

st.divider()


# sidebar
st.sidebar.title("Configuration")

st.sidebar.subheader("Signal Generator")

# types of waveforms
waveform = st.sidebar.selectbox(
    "Waveform Type",
    [
        "Sine",
        "Square",
        "Triangle",
        "Sawtooth",
        "Chirp (FM)",
        "2 tone",
        "White Noise"
    ]
)

frequency = st.sidebar.number_input(
    "Primary Frequency (Hz)",
    min_value=1.0,
    max_value=100000000.0,
    value=50000.0,
    step=1000.0
)

amplitude = st.sidebar.slider(
    "Primary Amplitude",
    0.01,
    2.0,
    1.0,
    0.01
)

second_frequency = st.sidebar.number_input(
    "Secondary Frequency (Hz)",
    min_value=1.0,
    max_value=100000000.0,
    value=120000.0,
    step=1000.0
)

second_amplitude = st.sidebar.slider(
    "Secondary Amplitude",
    0.0,
    2.0,
    0.5,
    0.01
)

phase = st.sidebar.slider(
    "Phase (degrees)",
    0.0,
    360.0,
    0.0
)

noise_level = st.sidebar.slider(
    "Noise Level (White Noise)",
    0.0,
    1.0,
    0.05,
    0.01
)

st.sidebar.divider()

st.sidebar.subheader("Sampling")

sample_rate = st.sidebar.number_input(
    "Sample Rate (Hz)",
    min_value=500.0,
    max_value=500000000.0,
    value=1000000.0,
    step=100000.0
)

fft_size = st.sidebar.selectbox(
    "FFT Size",
    [
        1024,
        2048,
        4096,
        8192,
        16384,
    ],
    index=2
)

window = st.sidebar.selectbox(
    "Window Function",
    [
        "Rectangular",
        "Hann",
        "Hamming",
        "Blackman"
    ]
)

st.sidebar.caption(
    f"Frequency resolution: "
    f"{sample_rate / fft_size:.4f} Hz"
)

st.sidebar.caption(
    f"Nyquist frequency: "
    f"{sample_rate / 2:,.0f} Hz"
)

st.sidebar.divider()

st.sidebar.subheader("Display")

show_waveform = st.sidebar.checkbox("Show input waveform",value=True)

show_peaks = st.sidebar.checkbox("Show peak table",value=True)


# generating the signal
np.random.seed(42)

signal = generate_signal(
    waveform,
    fft_size,
    sample_rate,
    frequency,
    amplitude,
    noise_level,
    second_frequency,
    second_amplitude,
    phase
)


# signal info
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "FFT Samples",
        f"{fft_size:,}"
    )

with col2:
    st.metric(
        "Sample Rate",
        f"{sample_rate / 1e6:.3f} MS/s"
    )

with col3:
    st.metric(
        "Resolution",
        f"{sample_rate / fft_size:.2f} Hz"
    )

with col4:
    st.metric(
        "Nyquist",
        f"{sample_rate / 2 / 1e3:.1f} kHz"
    )


# waveform display
if show_waveform:

    st.subheader("Signal Emulator")

    st.plotly_chart(
        waveform_plot(signal, sample_rate),
        use_container_width=True
    )


# cuda run portion
st.divider()

st.subheader("GPU Spectrum Processing")

if st.button(
    "Run FFT",
    use_container_width=True
):
    try:
        with st.spinner("Processing..."):
            spectrum, gpu_log, total_time = run_cuda(
                signal,
                sample_rate,
                window,
                fft_size
            )
        st.session_state["spectrum"] = spectrum
        st.session_state["gpu_log"] = gpu_log
        st.session_state["total_time"] = total_time

        st.session_state["signal"] = signal.copy()

        st.success("Analysis completed.")

    except Exception as error:
        st.error(f"Analysis failed: {error}")


# display results
if "spectrum" in st.session_state:
    spectrum = st.session_state["spectrum"]
    st.divider()
    st.subheader("Spectrum Analyzer")
    st.plotly_chart(spectrum_plot(spectrum), use_container_width=True)

    # peaks
    if show_peaks:
        st.subheader("Detected Frequency Peaks")
        peaks = detect_peaks(spectrum)
        if not peaks.empty:
            peaks_display = peaks.copy()
            peaks_display["Frequency (Hz)"] = (peaks_display["Frequency (Hz)"].map(lambda x: f"{x:,.2f}"))
            peaks_display["Amplitude (dBFS)"] = (peaks_display["Amplitude (dBFS)"].map(lambda x: f"{x:.2f}"))

            st.dataframe(peaks_display, use_container_width=True, hide_index=True)
        else:
            st.info("No significant peaks detected.")

# some performance stats
    st.divider()
    st.subheader("GPU Performance")
    log = st.session_state["gpu_log"]
    match = re.search(
        r"GPU FFT time:\s*([\d.]+)\s*ms",
        log
    )

    gpu_ms = float(match.group(1)) if match else None
    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric(
            "GPU FFT Time",
            f"{gpu_ms:.4f} ms" if gpu_ms is not None else "N/A"
        )
    with c2:
        st.metric(
            "Total Processing",
            f"{st.session_state['total_time'] * 1000:.2f} ms"
        )
    with c3:
        st.metric(
            "Spectrum Bins",
            f"{len(spectrum):,}"
        )
    with st.expander("CUDA Execution Log"):
        st.code(log, language="text")

# exporting stuff
    st.divider()
    st.subheader("Export Results")
    csv_data = spectrum.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        "⬇ Download Spectrum CSV",
        data=csv_data,
        file_name="spectrum.csv",
        mime="text/csv"
    )

else:
    st.info(
        "Configure your waveform and FFT parameters, "
        "then press RUN FFT ANALYSIS."
    )

# footer
st.divider()

st.markdown(
    """
    <div style="text-align:center;color:#60758F">
        RF Spectrum Analyzer with a GPU<br>
        Arsh Bhamla - ECE641 Final Project
    </div>
    """,
    unsafe_allow_html=True
)
