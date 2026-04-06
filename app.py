"""
Audio Gender Classification — Flask App
Run: python app.py  (from inside the Audio/ folder)

Folder structure:
  Audio/
    ├── female/        *.wav
    ├── male/          *.wav
    ├── model/         gender_classifier.pkl, label_encoder.pkl, config.json
    ├── static/        CSS / JS assets
    ├── templates/
    │   └── index.html
    ├── app.py
    └── requirements.txt
"""

import json
import uuid
import subprocess
import traceback
import numpy as np
import librosa
import joblib
from pathlib import Path
from flask import Flask, request, jsonify, render_template

# ── App Setup ─────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent

app = Flask(
    __name__,
    template_folder=str(BASE_DIR / 'templates'),
    static_folder=str(BASE_DIR / 'static')
)
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50 MB

UPLOAD_FOLDER = BASE_DIR / 'uploads'
UPLOAD_FOLDER.mkdir(exist_ok=True)

ALLOWED_EXTENSIONS = {'wav', 'mp3', 'ogg', 'flac', 'm4a', 'webm'}

# ── CORS headers (required when hosted) ───────────────────────────────────────
@app.after_request
def add_cors_headers(response):
    response.headers['Access-Control-Allow-Origin']  = '*'
    response.headers['Access-Control-Allow-Methods'] = 'GET, POST, OPTIONS'
    response.headers['Access-Control-Allow-Headers'] = 'Content-Type'
    return response

@app.route('/', defaults={'path': ''}, methods=['OPTIONS'])
@app.route('/<path:path>', methods=['OPTIONS'])
def handle_options(path):
    return jsonify({}), 200

# ── Load Model ────────────────────────────────────────────────────────────────
MODEL_DIR     = BASE_DIR / 'model'
model         = None
label_encoder = None
config        = {}


def load_model():
    global model, label_encoder, config
    try:
        model_path = MODEL_DIR / 'gender_classifier.pkl'
        le_path    = MODEL_DIR / 'label_encoder.pkl'
        cfg_path   = MODEL_DIR / 'config.json'

        if not model_path.exists():
            print(f'⚠️  Model not found at {model_path}')
            print('   → Run the Jupyter notebook first to train and save the model.')
            return False

        model         = joblib.load(model_path)
        label_encoder = joblib.load(le_path)

        if cfg_path.exists():
            with open(cfg_path) as f:
                config = json.load(f)

        print(f'✅ Model loaded : {config.get("best_model_name", "unknown")}')
        print(f'   Accuracy     : {config.get("test_accuracy", "?")}')
        print(f'   ROC-AUC      : {config.get("roc_auc", "?")}')
        return True
    except Exception as e:
        print(f'❌ Error loading model: {e}')
        traceback.print_exc()
        return False


# ── ffmpeg conversion: webm/ogg/m4a → wav ────────────────────────────────────
def convert_to_wav(src_path: Path) -> Path:
    """
    Convert any browser-recorded audio (webm, ogg, m4a) to a plain WAV
    that librosa can always read. Returns path to the new .wav file.
    Raises RuntimeError if ffmpeg is not installed or conversion fails.
    """
    dst_path = src_path.with_suffix('.wav')
    cmd = [
        'ffmpeg', '-y',           # overwrite output
        '-i', str(src_path),      # input file
        '-ar', '22050',           # resample to 22 050 Hz (matches librosa SR)
        '-ac', '1',               # mono
        '-f', 'wav',              # force WAV output
        str(dst_path)
    ]
    result = subprocess.run(cmd, capture_output=True, timeout=30)
    if result.returncode != 0:
        err = result.stderr.decode(errors='replace')
        raise RuntimeError(f'ffmpeg conversion failed:\n{err}')
    return dst_path


def needs_conversion(path: Path) -> bool:
    """Return True for formats librosa cannot reliably open without ffmpeg."""
    return path.suffix.lower() in {'.webm', '.ogg', '.m4a', '.opus'}


# ── Feature Extraction ────────────────────────────────────────────────────────
SAMPLE_RATE = 22050
DURATION    = 3
N_MFCC      = 40
N_MELS      = 128
HOP_LENGTH  = 512
N_FFT       = 2048


def extract_features(file_path: str):
    try:
        y, sr = librosa.load(file_path, sr=SAMPLE_RATE, duration=DURATION, mono=True)

        max_len = sr * DURATION
        y = np.pad(y, (0, max(0, max_len - len(y))))[:max_len]

        feats = []

        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC,
                                     hop_length=HOP_LENGTH, n_fft=N_FFT)
        feats.extend(np.mean(mfcc, 1)); feats.extend(np.std(mfcc, 1))

        dmfcc = librosa.feature.delta(mfcc)
        feats.extend(np.mean(dmfcc, 1)); feats.extend(np.std(dmfcc, 1))

        chroma = librosa.feature.chroma_stft(y=y, sr=sr,
                                              hop_length=HOP_LENGTH, n_fft=N_FFT)
        feats.extend(np.mean(chroma, 1)); feats.extend(np.std(chroma, 1))

        mel    = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=N_MELS,
                                                hop_length=HOP_LENGTH, n_fft=N_FFT)
        mel_db = librosa.power_to_db(mel, ref=np.max)
        feats.extend([np.mean(mel_db), np.std(mel_db)])

        for f in [
            librosa.feature.spectral_centroid(y=y, sr=sr),
            librosa.feature.spectral_bandwidth(y=y, sr=sr),
            librosa.feature.spectral_rolloff(y=y, sr=sr),
            librosa.feature.zero_crossing_rate(y),
            librosa.feature.rms(y=y)
        ]:
            feats.extend([np.mean(f), np.std(f)])

        contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
        feats.extend(np.mean(contrast, 1))

        f0, voiced, _ = librosa.pyin(y, fmin=librosa.note_to_hz('C2'),
                                     fmax=librosa.note_to_hz('C7'))
        voiced_f0 = f0[voiced] if np.any(voiced) else np.array([0.0])
        feats.extend([np.mean(voiced_f0), np.std(voiced_f0), np.median(voiced_f0)])

        tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
        feats.append(float(tempo))

        arr = np.array(feats, dtype=np.float32)
        return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    except Exception as e:
        print(f'Feature extraction error: {e}')
        traceback.print_exc()
        return None


def allowed_file(filename: str) -> bool:
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def predict_from_path(file_path: Path) -> dict:
    """Run prediction, converting to WAV first if needed."""
    if model is None:
        return {'error': 'Model not loaded. Run the Jupyter notebook first.'}

    converted_path = None
    try:
        # Convert webm / ogg / m4a → wav so librosa can read it reliably
        if needs_conversion(file_path):
            try:
                converted_path = convert_to_wav(file_path)
                read_path = converted_path
            except RuntimeError as e:
                print(f'ffmpeg error: {e}')
                # Fall back to trying librosa directly (works if soundfile supports it)
                read_path = file_path
        else:
            read_path = file_path

        feats = extract_features(str(read_path))
        if feats is None:
            return {'error': 'Feature extraction failed. The audio may be too short, silent, or corrupted.'}

        X          = feats.reshape(1, -1)
        pred_idx   = model.predict(X)[0]
        proba      = model.predict_proba(X)[0]
        label      = label_encoder.inverse_transform([pred_idx])[0]

        classes    = list(label_encoder.classes_)
        conf_dict  = {cls: round(float(p) * 100, 2) for cls, p in zip(classes, proba)}
        confidence = round(float(np.max(proba)) * 100, 2)

        try:
            y_a, sr         = librosa.load(str(read_path), sr=SAMPLE_RATE, duration=DURATION)
            duration_actual = librosa.get_duration(y=y_a, sr=sr)
            f0, voiced, _   = librosa.pyin(y_a, fmin=librosa.note_to_hz('C2'),
                                            fmax=librosa.note_to_hz('C7'))
            voiced_f0  = f0[voiced] if np.any(voiced) else np.array([0.0])
            pitch_hz   = round(float(np.mean(voiced_f0)), 2)
            rms        = float(np.mean(librosa.feature.rms(y=y_a)))
            zcr        = float(np.mean(librosa.feature.zero_crossing_rate(y_a)))
            centroid   = float(np.mean(librosa.feature.spectral_centroid(y=y_a, sr=sr)))
        except Exception:
            duration_actual = pitch_hz = rms = zcr = centroid = 0

        return {
            'label'         : label,
            'confidence'    : confidence,
            'probabilities' : conf_dict,
            'audio_info'    : {
                'pitch_hz'          : pitch_hz,
                'rms_energy'        : round(rms, 5),
                'zero_crossing'     : round(zcr, 5),
                'spectral_centroid' : round(centroid, 2),
                'duration_s'        : round(duration_actual, 2)
            }
        }

    finally:
        # Always clean up the converted wav if we made one
        if converted_path and converted_path.exists():
            try: converted_path.unlink()
            except: pass


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    model_info = {
        'loaded'     : model is not None,
        'name'       : config.get('best_model_name', 'N/A'),
        'accuracy'   : config.get('test_accuracy', 0),
        'auc'        : config.get('roc_auc', 0),
        'n_features' : config.get('n_features', 0),
        'classes'    : config.get('classes', ['male', 'female']),
    }
    return render_template('index.html', model_info=model_info)


@app.route('/predict/upload', methods=['POST'])
def predict_upload():
    try:
        if 'audio' not in request.files:
            return jsonify({'error': 'No audio file provided'}), 400

        file = request.files['audio']
        if not file.filename:
            return jsonify({'error': 'No file selected'}), 400
        if not allowed_file(file.filename):
            return jsonify({'error': f'Unsupported type. Allowed: {", ".join(sorted(ALLOWED_EXTENSIONS))}'}), 400

        ext      = file.filename.rsplit('.', 1)[1].lower()
        tmp_path = UPLOAD_FOLDER / f'{uuid.uuid4().hex}.{ext}'
        file.save(str(tmp_path))

        try:
            result = predict_from_path(tmp_path)
            result['filename'] = file.filename
        finally:
            try: tmp_path.unlink()
            except: pass

        return jsonify(result)

    except Exception as e:
        traceback.print_exc()
        return jsonify({'error': f'Server error: {str(e)}'}), 500


@app.route('/predict/record', methods=['POST'])
def predict_record():
    """
    Accept browser MediaRecorder blob (webm / ogg).
    Converts to WAV via ffmpeg before feature extraction.
    """
    try:
        if 'audio' not in request.files:
            return jsonify({'error': 'No audio data received'}), 400

        blob      = request.files['audio']
        # Use explicit mime_type field sent by JS, fall back to content-type header
        mime      = request.form.get('mime_type') or blob.content_type or blob.mimetype or ''
        ext       = 'ogg' if 'ogg' in mime else 'webm'
        tmp_path  = UPLOAD_FOLDER / f'{uuid.uuid4().hex}.{ext}'
        blob.save(str(tmp_path))

        try:
            result = predict_from_path(tmp_path)
            result['source'] = 'live_recording'
        finally:
            try: tmp_path.unlink()
            except: pass

        return jsonify(result)

    except Exception as e:
        traceback.print_exc()
        return jsonify({'error': f'Server error: {str(e)}'}), 500


@app.route('/model/info', methods=['GET'])
def model_info():
    return jsonify({
        'loaded'       : model is not None,
        'config'       : config,
        'model_dir'    : str(MODEL_DIR),
        'model_exists' : (MODEL_DIR / 'gender_classifier.pkl').exists()
    })


@app.route('/health')
def health():
    return jsonify({'status': 'ok', 'model_loaded': model is not None})


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    load_model()
    # Check ffmpeg availability
    try:
        subprocess.run(['ffmpeg', '-version'], capture_output=True, check=True)
        print('✅ ffmpeg found — audio conversion enabled')
    except (FileNotFoundError, subprocess.CalledProcessError):
        print('⚠️  ffmpeg NOT found — browser recordings may fail')
        print('   Install it:  winget install ffmpeg   OR   choco install ffmpeg')
    print('\n🚀 Flask server → http://localhost:5000\n')
    app.run( host='0.0.0.0', port=5000)
