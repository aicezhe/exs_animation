# %% [markdown]
# Export for the board: filterbank + window tables, test vectors, final int8 model, C header, reference outputs.
# Run (once):  .venv/bin/python model/export_for_board.py
# Model: M1 (Conv 8 -> Conv 16, Dropout 0.25, GAP, Dense 5), features F1 = log-mel 32 + per-clip CMVN (E9 of board_experiments.py),
# trained on ALL data: P (franc, olya, vova), T (data_tts), all noise clips (every tag), all live board voices
# (anna = data/anna_board + data_test_final/anna_board, ksenia, dani, diana).
# Training parameters: those of round 5 (seed 1, up to 200 epochs, EarlyStopping(val_loss, patience 15) on a 15 % stratified
# validation split, class_weight='balanced', Adam lr 0.005, batch 32). No augmentation.

# %%
import random
import wave

import numpy as np
import librosa
import tensorflow as tf
from tensorflow import keras
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

import board_experiments_round5 as r5      # module level: loads all data and F1 features (nothing is trained on import)

bm = r5.bm
HERE = bm.HERE
OUT = HERE / "export"
TV = OUT / "test_vectors"
OUT.mkdir(exist_ok=True); TV.mkdir(exist_ok=True)
CLASSES = r5.CLASSES
SEED = 1
FEAT = r5.FEAT

# %% 1. tables: mel filterbank (32 x 257) and the 512-point window that librosa really uses
fb = librosa.filters.mel(sr=bm.SAMPLE_RATE, n_fft=bm.N_FFT, n_mels=bm.N_MELS).astype(np.float32)       # librosa defaults
win = librosa.util.pad_center(librosa.filters.get_window("hann", bm.WIN, fftbins=True), size=bm.N_FFT).astype(np.float32)
assert fb.shape == (32, 257) and win.shape == (512,)
np.save(OUT / "mel_filterbank.npy", fb)
np.save(OUT / "hann_window.npy", win)


def numpy_logmel(x_int16):
    """Reference implementation using only numpy and the two tables (what the C++ code must do)."""
    x = np.pad(x_int16.astype(np.float32) / 32768.0, (0, bm.N_FFT - bm.WIN))                 # 16192 samples
    n_frames = 1 + (len(x) - bm.N_FFT) // bm.HOP                                              # 99
    frames = np.stack([x[t * bm.HOP: t * bm.HOP + bm.N_FFT] * win for t in range(n_frames)])
    power = np.abs(np.fft.rfft(frames, axis=1)) ** 2                                          # (99, 257)
    return np.log(power @ fb.T + 1e-6).astype(np.float32)                                     # (99, 32)


def numpy_cmvn(m):
    return ((m - m.mean(axis=0, keepdims=True)) / (m.std(axis=0, keepdims=True) + 1e-6)).astype(np.float32)


# %% 3. test vectors: 3 ksenia_board clips (different words) + the quietest `room` noise clip
def read_int16(path):
    with wave.open(str(path)) as w:
        assert w.getframerate() == 16000 and w.getnchannels() == 1 and w.getsampwidth() == 2
        x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
    assert len(x) == 16000, f"{path.name}: {len(x)} samples (test vectors need exactly 1 s clips)"
    return x


ks_dir = HERE / "data_test_final" / "ksenia_board"
vec_files = {}
for word in ["telegram", "elly", "slack"]:
    vec_files[word] = sorted(ks_dir.glob(f"{word}.*.wav"))[0]
room = sorted((HERE / "data_noise").rglob("noise.*.room.*.wav"))
vec_files["silence"] = min(room, key=lambda p: float(np.sqrt((read_int16(p).astype(np.float64) ** 2).mean())))

vectors, check = {}, []
for name, path in vec_files.items():
    x = read_int16(path)
    y = (x.astype(np.float32) / 32768.0)
    assert np.array_equal(y, bm.load_clip(path)), "int16/32768 differs from librosa.load"      # the scale used in training
    pre = bm.compute_mel(y, "logmel")                                                         # before CMVN (99 x 32)
    post = bm.features(y[None], FEAT)[0]                                                      # after CMVN
    check.append((name, float(np.abs(numpy_logmel(x) - pre).max()), float(np.abs(numpy_cmvn(numpy_logmel(x)) - post).max())))
    np.save(TV / f"{name}.raw_int16.npy", x)
    np.save(TV / f"{name}.logmel_before_cmvn.npy", pre.astype(np.float32))
    np.save(TV / f"{name}.logmel_after_cmvn.npy", post.astype(np.float32))
    vectors[name] = (path, x, post)
    print(f"test vector {name}: {path.name}  numpy-vs-librosa max |diff| logmel {check[-1][1]:.2e}, cmvn {check[-1][2]:.2e}", flush=True)

# %% 4. train the final model on all data
F_noise = r5.feat(r5.N_a)
Xs = np.concatenate([r5.F_base["P"], r5.F_base["T"], F_noise] + [r5.F_live[v] for v in r5.live])
ys = np.concatenate([r5.base["P"][1], r5.base["T"][1], np.full(len(F_noise), r5.C2I["noise"])] + [r5.live[v][1] for v in r5.live])
counts = np.bincount(ys, minlength=5)
tr, va = train_test_split(np.arange(len(ys)), test_size=0.15, stratify=ys, random_state=SEED)
X_tr, y_tr, X_va, y_va = Xs[tr], ys[tr], Xs[va], ys[va]
mean = X_tr.mean(axis=(0, 1), keepdims=True).astype(np.float32)           # (1, 1, 32): per-band standardization, train part only
std = (X_tr.std(axis=(0, 1), keepdims=True) + 1e-6).astype(np.float32)
prep = lambda a: ((a - mean) / std)[..., np.newaxis].astype(np.float32)
np.save(OUT / "norm_mean.npy", mean.reshape(-1)); np.save(OUT / "norm_std.npy", std.reshape(-1))
cw = dict(enumerate(compute_class_weight("balanced", classes=np.arange(5), y=y_tr)))
random.seed(SEED); np.random.seed(SEED); tf.random.set_seed(SEED)
model = r5.build(r5.MODELS["M1"])
model.compile(optimizer=keras.optimizers.Adam(learning_rate=bm.LEARNING_RATE),
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])
early = keras.callbacks.EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True)
h = model.fit(prep(X_tr), y_tr, validation_data=(prep(X_va), y_va), epochs=r5.EPOCHS, batch_size=bm.BATCH_SIZE,
              callbacks=[early], class_weight=cw, verbose=0)
val_acc = float(model.evaluate(prep(X_va), y_va, verbose=0)[1])
print(f"trained: {len(tr)} train / {len(va)} val clips, {len(h.history['loss'])} epochs, val acc {val_acc:.3f}, "
      f"params {model.count_params()}", flush=True)

# %% int8 conversion (same recipe as notebook block 22)
conv = tf.lite.TFLiteConverter.from_keras_model(model)
conv.optimizations = [tf.lite.Optimize.DEFAULT]
conv.representative_dataset = lambda: ([prep(X_tr)[i:i + 1]] for i in range(min(200, len(X_tr))))
conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
conv.inference_input_type = tf.int8
conv.inference_output_type = tf.int8
blob = conv.convert()
(OUT / "exs_board_int8.tflite").write_bytes(blob)

interp = tf.lite.Interpreter(model_content=blob)       # ai_edge_litert is not installed in this venv
interp.allocate_tensors()
inp, out = interp.get_input_details()[0], interp.get_output_details()[0]
(s_in, z_in), (s_out, z_out) = inp["quantization"], out["quantization"]


def run_int8(x_std):
    """x_std: standardized features (99, 32) -> (int8 input, int8 output, float probabilities)."""
    q = np.clip(np.round(x_std[None, :, :, None] / s_in + z_in), -128, 127).astype(np.int8)
    interp.set_tensor(inp["index"], q); interp.invoke()
    o = interp.get_tensor(out["index"])[0]
    return q[0, :, :, 0], o, (o.astype(np.float32) - z_out) * s_out


# %% header with the C array and the constants the firmware needs
def c_array(name, data, per_line=12):
    body = ",\n".join("  " + ", ".join(f"0x{b:02x}" for b in data[i:i + per_line]) for i in range(0, len(data), per_line))
    return f"alignas(16) const unsigned char {name}[] = {{\n{body}\n}};\nconst unsigned int {name}_len = {len(data)};\n"


def f_array(name, a):
    return f"const float {name}[{len(a)}] = {{" + ", ".join(f"{v:.9g}f" for v in a) + "};\n"


hdr = ["// Generated by model/export_for_board.py. Do not edit.",
       "// int8 model (input/output int8). Input = ((CMVN log-mel - kNormMean) / kNormStd) quantized with kInputScale / kInputZeroPoint.",
       "#pragma once", "", f"constexpr int kNumClasses = 5;",
       'static const char *const kClassNames[5] = {"telegram", "elly", "slack", "focus", "noise"};',
       f"constexpr float kInputScale = {s_in:.9g}f;", f"constexpr int kInputZeroPoint = {int(z_in)};",
       f"constexpr float kOutputScale = {s_out:.9g}f;", f"constexpr int kOutputZeroPoint = {int(z_out)};",
       f_array("kNormMean", mean.reshape(-1)), f_array("kNormStd", std.reshape(-1)), c_array("exs_board_model", blob)]
(OUT / "exs_board_model.h").write_text("\n".join(hdr))

# %% 5. check the int8 model on the test vectors (and agreement with the float model on the validation split)
L = ["# Reference outputs of `exs_board_int8.tflite`", "",
     "Generated by `model/export_for_board.py` with `tf.lite.Interpreter` (`ai_edge_litert` is not installed in this venv). "
     "Pipeline for each vector: raw int16 -> log-mel -> per-clip CMVN -> standardization with `norm_mean.npy` / `norm_std.npy` -> "
     f"int8 input (scale {s_in:.9g}, zero point {int(z_in)}) -> model -> int8 output (scale {s_out:.9g}, zero point {int(z_out)}); "
     "probability = (q - zero_point) * scale. The firmware should reproduce the probabilities within a few int8 steps.", "",
     "Class order: " + ", ".join(CLASSES) + ".", "",
     "| vector | source clip | int8 output (telegram, elly, slack, focus, noise) | probabilities int8 model | probabilities float Keras model | argmax int8 / float |",
     "|---|---|---|---|---|---|"]
for name, (path, x, post) in vectors.items():
    xs = ((post - mean[0]) / std[0]).astype(np.float32)
    q_in, o, p = run_int8(xs)
    pf = model.predict(xs[None, :, :, None], verbose=0)[0]
    np.save(TV / f"{name}.model_input_int8.npy", q_in)
    L.append(f"| {name} | `{path.name}` | {o.tolist()} | " + ", ".join(f"{v:.4f}" for v in p) + " | " +
             ", ".join(f"{v:.4f}" for v in pf) + f" | {CLASSES[int(p.argmax())]} / {CLASSES[int(pf.argmax())]} |")
agree = np.mean([int(run_int8(((X_va[i] - mean[0]) / std[0]).astype(np.float32))[2].argmax()) ==
                 int(model.predict(prep(X_va[i:i + 1]), verbose=0)[0].argmax()) for i in range(len(X_va))])
int8_acc = np.mean([int(run_int8(((X_va[i] - mean[0]) / std[0]).astype(np.float32))[2].argmax()) == y_va[i] for i in range(len(X_va))])
L += ["", f"Validation split ({len(va)} clips, not independent: used for early stopping): float accuracy {val_acc:.3f}, int8 accuracy {int8_acc:.3f}, "
      f"int8/float argmax agreement {agree:.3f}.", "",
      "Input vectors for the firmware are saved in `test_vectors/<name>.model_input_int8.npy` (99 x 32 int8, the exact tensor fed to the model).", ""]
(OUT / "REFERENCE_OUTPUTS.md").write_text("\n".join(L))

print(f"\nmodel: {len(blob)} bytes ({len(blob)/1024:.2f} KB), parameters {model.count_params()}")
print(f"input  scale={s_in:.9g} zero_point={int(z_in)} dtype={inp['dtype'].__name__} shape={inp['shape'].tolist()}")
print(f"output scale={s_out:.9g} zero_point={int(z_out)} dtype={out['dtype'].__name__} shape={out['shape'].tolist()}")
print("training clips per class (all data, before val split):", dict(zip(CLASSES, counts.tolist())))
print("numpy-vs-librosa checks:", check)
print(f"val float acc {val_acc:.3f}, int8 acc {int8_acc:.3f}, agreement {agree:.3f}")
