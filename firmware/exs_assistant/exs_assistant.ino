// exs_assistant.ino  (v2: microphone + model + decision rule + Wi-Fi POST to the Mac)
// Needs in this folder: exs_features.h, exs_mel_fb.h, exs_board_model.h, secrets.h
// Needs: Arduino-ESP32 core 3.x, library Chirale_TensorFlowLite.
// Tools: Board XIAO_ESP32S3, USB CDC On Boot: Enabled, PSRAM: OPI PSRAM (recommended).
#include <ESP_I2S.h>
#include <esp_heap_caps.h>
#include <Chirale_TensorFlowLite.h>
#include "tensorflow/lite/micro/all_ops_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include "exs_features.h"
#include "exs_board_model.h"

#include <WiFi.h>
#include <HTTPClient.h>
#include "secrets.h"   // WIFI_SSID, WIFI_PASS, HOST_IP, HOST_PORT, EXS_TOKEN (copy from wifi_test, not in git)

// ---------- settings (change these by hand while testing) ----------
const float    THRESH      = 0.60f;  // min AVERAGE probability of a word class over N_WINDOWS
const int      N_WINDOWS   = 3;      // average over this many windows (max 8)
const uint32_t STRIDE_MS   = 250;    // window step
const uint32_t COOLDOWN_MS = 3000;   // pause after a trigger
const bool     PRINT_ALL   = true;   // print every window (false: only non-noise)
const bool     SEND_TO_MAC = true;   // false: only print, do not send
// -------------------------------------------------------------------

const int SAMPLE_RATE = 16000;
const int PIN_PDM_CLK = 42;
const int PIN_PDM_DATA = 41;
const int NOISE_CLASS = 4;           // index of "noise" in kClassNames

constexpr int RING = 24000;          // 1.5 s ring, window is 1 s
constexpr int kArenaSize = 40 * 1024;
alignas(16) static uint8_t tensor_arena[kArenaSize];

static I2SClass I2S;
static exs::Features feat;
static int8_t feats[exs::kFrames * exs::kMels];
static int16_t *ring = nullptr;
static int16_t *snap = nullptr;
static volatile uint32_t written = 0;  // total samples written by the mic task

static tflite::MicroInterpreter *interp = nullptr;
static TfLiteTensor *in_t = nullptr;
static TfLiteTensor *out_t = nullptr;

static float hist[8][kNumClasses];   // probabilities of the last N_WINDOWS windows
static int hist_n = 0;
static int hist_pos = 0;
static uint32_t cooldown_until = 0;

static void micTask(void *) {
  static int16_t blk[256];
  for (;;) {
    size_t n = I2S.readBytes((char *)blk, sizeof(blk));
    size_t ns = n / 2;
    uint32_t w = written;
    for (size_t i = 0; i < ns; i++) ring[(w + i) % RING] = blk[i];
    written = w + ns;
  }
}

static void *alloc16(size_t bytes, bool *used_psram) {
  void *p = heap_caps_malloc(bytes, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
  if (p) { *used_psram = true; return p; }
  *used_psram = false;
  return heap_caps_malloc(bytes, MALLOC_CAP_8BIT);
}

static void connectWifi() {
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  Serial.print("Connecting to Wi-Fi");
  uint32_t t0 = millis();
  while (WiFi.status() != WL_CONNECTED && millis() - t0 < 20000) {
    delay(500);
    Serial.print(".");
  }
  if (WiFi.status() == WL_CONNECTED) {
    Serial.print("\nConnected, board IP: ");
    Serial.println(WiFi.localIP());
  } else {
    Serial.println("\nWi-Fi failed (name/password? 5 GHz?). Continuing without sending.");
  }
}

static void sendToMac(const char *label, float conf) {
  if (!SEND_TO_MAC) return;
  if (WiFi.status() != WL_CONNECTED) {
    Serial.println("Wi-Fi is down, command not sent");
    WiFi.reconnect();
    return;
  }
  String url = String("http://") + HOST_IP + ":" + HOST_PORT + "/api/command";
  String body = String("{\"label\":\"") + label + "\",\"confidence\":" + String(conf, 2) + "}";
  HTTPClient http;
  http.setTimeout(2000);
  http.begin(url);
  http.addHeader("Content-Type", "application/json");
  http.addHeader("X-EXS-Token", EXS_TOKEN);
  int code = http.POST(body);
  Serial.printf("POST %s -> %d\n", body.c_str(), code);  // 200 ok, 401 token, 400 label, <0 network
  http.end();
}

void setup() {
  Serial.begin(115200);
  delay(2000);
  Serial.println("exs_assistant v2 start");

  bool ps1, ps2;
  ring = (int16_t *)alloc16(RING * sizeof(int16_t), &ps1);
  snap = (int16_t *)alloc16(exs::kSamples * sizeof(int16_t), &ps2);
  if (!ring || !snap) { Serial.println("out of memory"); while (true) delay(1000); }
  Serial.printf("buffers in %s\n", ps1 ? "PSRAM" : "internal RAM (enable PSRAM in Tools)");

  feat.init();

  const tflite::Model *model = tflite::GetModel(exs_board_model);
  static tflite::AllOpsResolver resolver;
  static tflite::MicroInterpreter static_interp(model, resolver, tensor_arena, kArenaSize);
  interp = &static_interp;
  if (interp->AllocateTensors() != kTfLiteOk) {
    Serial.println("AllocateTensors failed");
    while (true) delay(1000);
  }
  in_t = interp->input(0);
  out_t = interp->output(0);

  if (SEND_TO_MAC) connectWifi();

  I2S.setPinsPdmRx(PIN_PDM_CLK, PIN_PDM_DATA);
  if (!I2S.begin(I2S_MODE_PDM_RX, SAMPLE_RATE, I2S_DATA_BIT_WIDTH_16BIT, I2S_SLOT_MODE_MONO)) {
    Serial.println("mic init failed");
    while (true) delay(1000);
  }
  xTaskCreatePinnedToCore(micTask, "mic", 4096, nullptr, 3, nullptr, 0);

  Serial.printf("THRESH %.2f, N_WINDOWS %d, STRIDE %u ms, COOLDOWN %u ms\n",
                THRESH, N_WINDOWS, (unsigned)STRIDE_MS, (unsigned)COOLDOWN_MS);
  Serial.println("listening: say telegram / elly / slack / focus");
}

void loop() {
  static uint32_t next_t = 0;
  uint32_t now = millis();
  if (next_t == 0) next_t = now + 1200;  // let the ring fill
  if ((int32_t)(now - next_t) < 0) { delay(2); return; }
  next_t += STRIDE_MS;

  // 1) snapshot of the last 1 s
  uint32_t end = written;
  if (end < (uint32_t)exs::kSamples) return;
  uint32_t start = end - exs::kSamples;
  for (int i = 0; i < exs::kSamples; i++) snap[i] = ring[(start + i) % RING];

  // level (to see that the mic works)
  double acc = 0;
  for (int i = 0; i < exs::kSamples; i += 8) acc += (double)snap[i] * snap[i];
  int rms = (int)sqrt(acc / (exs::kSamples / 8));

  // 2) features + model
  uint32_t t0 = millis();
  feat.compute(snap, feats, kInputScale, kInputZeroPoint);
  for (int i = 0; i < exs::kFrames * exs::kMels; i++) in_t->data.int8[i] = feats[i];
  if (interp->Invoke() != kTfLiteOk) { Serial.println("Invoke failed"); return; }
  uint32_t dt = millis() - t0;

  float p[kNumClasses];
  int best = 0;
  for (int c = 0; c < kNumClasses; c++) {
    p[c] = (out_t->data.int8[c] - kOutputZeroPoint) * kOutputScale;
    if (p[c] > p[best]) best = c;
  }

  // 3) decision rule: average probabilities of the last N_WINDOWS windows
  for (int c = 0; c < kNumClasses; c++) hist[hist_pos][c] = p[c];
  hist_pos = (hist_pos + 1) % N_WINDOWS;
  if (hist_n < N_WINDOWS) hist_n++;
  float avg[kNumClasses];
  int bavg = 0;
  for (int c = 0; c < kNumClasses; c++) {
    avg[c] = 0;
    for (int k = 0; k < hist_n; k++) avg[c] += hist[k][c] / hist_n;
    if (avg[c] > avg[bavg]) bavg = c;
  }

  if (PRINT_ALL || best != NOISE_CLASS) {
    Serial.printf("%6lu s  rms %5d  %3lu ms | tg %.2f el %.2f sl %.2f fo %.2f no %.2f | now %s | avg %s %.2f\n",
                  (unsigned long)(now / 1000), rms, (unsigned long)dt,
                  p[0], p[1], p[2], p[3], p[4],
                  kClassNames[best], kClassNames[bavg], avg[bavg]);
  }

  if (hist_n == N_WINDOWS && bavg != NOISE_CLASS && avg[bavg] >= THRESH &&
      (int32_t)(now - cooldown_until) >= 0) {
    Serial.printf(">>> TRIGGER %s (avg p=%.2f)\n", kClassNames[bavg], avg[bavg]);
    sendToMac(kClassNames[bavg], avg[bavg]);
    cooldown_until = millis() + COOLDOWN_MS;
    hist_n = 0;
    hist_pos = 0;
  }
}
