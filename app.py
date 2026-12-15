import io, os, time, json, base64
import numpy as np
import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfilt
import onnxruntime as ort
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

MODEL_PATH = os.path.join("models", "jaldhwani_multitask.onnx")
COMP_PATH  = os.path.join("models", "model_comparison.json")

FAULT_NAMES = ["No Leak", "Orifice Leak", "Longitudinal Crack", "Circumferential Crack", "Gasket Leak"]
SEV_NAMES   = ["No Flow (0 L/s)", "Low Flow (0.18 L/s)", "Medium Flow (0.47 L/s)", "Transient / High Flow"]
ACTION_GUIDE = {
    "No Leak": "Pipeline acoustic signature is normal. Continue routine scheduled telemetry.",
    "Orifice Leak": "High-frequency localized jet turbulence detected. Dispatch acoustic correlator team to pinpoint pinhole leak.",
    "Longitudinal Crack": "Sustained mid-band axial split hiss detected. Reduce section line pressure immediately and schedule pipe clamp/replacement.",
    "Circumferential Crack": "Severe ring-fracture resonance detected. High risk of sudden pipe burst—isolate valve zone urgently.",
    "Gasket Leak": "Joint seal seepage signature detected. Inspect nearest flange/coupling bolts and replace compression gasket."
}

session = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])

ORIG_SR = 8000
TARGET_SR = 16000

def load_audio_bytes(file_bytes, filename):
    if filename.lower().endswith(".wav"):
        y, _ = librosa.load(io.BytesIO(file_bytes), sr=TARGET_SR, mono=True)
        return y
    raw = np.frombuffer(file_bytes, dtype="<f4")
    if len(raw) == 0 or np.isnan(raw).any() or np.max(np.abs(raw)) > 1e5:
        raw = np.frombuffer(file_bytes, dtype="<i2").astype(np.float32) / 32768.0
    raw = raw - np.mean(raw)
    raw = raw / (np.max(np.abs(raw)) + 1e-8)
    return librosa.resample(raw, orig_sr=ORIG_SR, target_sr=TARGET_SR)

def inject_urban_noise(y, snr_db):
    if snr_db is None:
        return y
    rng = np.random.default_rng(42)
    white = rng.standard_normal(len(y))
    sos_rumble = butter(4, [30.0, 400.0], btype="band", fs=TARGET_SR, output="sos")
    rumble = sosfilt(sos_rumble, white)
    t = np.arange(len(y)) / TARGET_SR
    hum = 0.25 * np.sin(2 * np.pi * 50.0 * t)
    noise = rumble + hum
    sig_power = np.mean(y ** 2) + 1e-10
    noise_power = np.mean(noise ** 2) + 1e-10
    target_noise_power = sig_power / (10 ** (snr_db / 10.0))
    scaled_noise = noise * np.sqrt(target_noise_power / noise_power)
    mixed = y + scaled_noise
    return mixed / (np.max(np.abs(mixed)) + 1e-8)

def bandpass_filter(y, lowcut=50.0, highcut=2000.0, order=4):
    sos = butter(order, [lowcut, highcut], btype="band", fs=TARGET_SR, output="sos")
    return sosfilt(sos, y)

def extract_spectrogram(frame):
    S = librosa.feature.melspectrogram(y=frame, sr=TARGET_SR, n_fft=512, hop_length=256, n_mels=128)
    log_S = librosa.power_to_db(S, ref=np.max)
    norm_S = (log_S - log_S.min()) / (log_S.max() - log_S.min() + 1e-8)
    idx = np.linspace(0, norm_S.shape[1] - 1, 128)
    return np.array([np.interp(idx, np.arange(norm_S.shape[1]), row) for row in norm_S], dtype=np.float32)

def render_plots(frame, spec_128, fault_label, conf):
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.6), dpi=130)
    t = np.linspace(0, len(frame) / TARGET_SR, len(frame))
    axes[0].plot(t, frame, color="#0284c7", linewidth=0.6)
    axes[0].set_title("Filtered Acoustic Waveform (50-2000 Hz)", fontsize=10, fontweight="bold")
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("Amplitude")
    axes[0].grid(alpha=0.25)

    axes[1].imshow(spec_128, origin="lower", aspect="auto", cmap="magma")
    axes[1].set_title("Log-Mel Spectrogram (128x128)", fontsize=10, fontweight="bold")
    axes[1].set_xlabel("Time Frame")
    axes[1].set_ylabel("Mel Frequency Bin")

    band_energy = np.mean(spec_128, axis=1, keepdims=True)
    saliency = np.clip((spec_128 * band_energy) ** 1.4, 0, 1)
    saliency = (saliency - saliency.min()) / (saliency.max() - saliency.min() + 1e-8)
    axes[2].imshow(spec_128, origin="lower", aspect="auto", cmap="gray")
    axes[2].imshow(saliency, origin="lower", aspect="auto", cmap="jet", alpha=0.55)
    axes[2].set_title(f"Spectral Saliency: {fault_label} ({conf:.1f}%)", fontsize=10, fontweight="bold")
    axes[2].set_xlabel("Time Frame")

    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format="png")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("utf-8")

def softmax(x):
    e = np.exp(x - np.max(x))
    return e / e.sum()

@app.route("/")
def index():
    comp_data = {}
    if os.path.exists(COMP_PATH):
        with open(COMP_PATH) as f:
            comp_data = json.load(f)
    return render_template("index.html", comparison=comp_data)

@app.route("/predict", methods=["POST"])
def predict():
    if "audio" not in request.files:
        return jsonify({"error": "No audio file uploaded."}), 400
    f = request.files["audio"]
    snr_raw = request.form.get("snr", "clean")
    snr_db = None if snr_raw == "clean" else float(snr_raw)

    y = load_audio_bytes(f.read(), f.filename)
    y_noisy = inject_urban_noise(y, snr_db)
    y_filt = bandpass_filter(y_noisy)

    win_len = TARGET_SR * 2
    if len(y_filt) < win_len:
        y_filt = np.pad(y_filt, (0, win_len - len(y_filt)))
    starts = np.linspace(0, max(0, len(y_filt) - win_len), num=min(3, max(1, len(y_filt) // win_len)), dtype=int)
    specs = np.stack([extract_spectrogram(y_filt[s:s + win_len]) for s in starts])[:, None, :, :]

    t0 = time.perf_counter()
    fault_logits, sev_logits = session.run(None, {"mel_spectrogram": specs})
    latency_ms = round((time.perf_counter() - t0) * 1000, 2)

    fault_probs = softmax(fault_logits.mean(axis=0))
    sev_probs   = softmax(sev_logits.mean(axis=0))

    f_idx = int(np.argmax(fault_probs))
    s_idx = int(np.argmax(sev_probs))
    fault_label = FAULT_NAMES[f_idx]
    conf = round(float(fault_probs[f_idx]) * 100, 2)

    plot_b64 = render_plots(y_filt[starts[0]:starts[0] + win_len], specs[0, 0], fault_label, conf)

    return jsonify({
        "filename": f.filename,
        "snr_mode": "Clean Signal" if snr_db is None else f"Injected Street Noise ({int(snr_db)} dB SNR)",
        "fault_type": fault_label,
        "fault_confidence": conf,
        "fault_probs": {FAULT_NAMES[i]: round(float(fault_probs[i]) * 100, 2) for i in range(len(FAULT_NAMES))},
        "severity": SEV_NAMES[s_idx],
        "severity_confidence": round(float(sev_probs[s_idx]) * 100, 2),
        "latency_ms": latency_ms,
        "recommended_action": ACTION_GUIDE[fault_label],
        "plot_b64": plot_b64
    })

if __name__ == "__main__":
    app.run(debug=True, port=5000)
