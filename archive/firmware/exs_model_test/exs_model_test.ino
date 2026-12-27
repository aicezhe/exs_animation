// exs_model_test.ino
// Runs the int8 model on the board for 3 test sounds and compares with Python.
#include <Chirale_TensorFlowLite.h>
#include "tensorflow/lite/micro/all_ops_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include "exs_features.h"
#include "exs_board_model.h"
#include "exs_test_vectors.h"

constexpr int kArenaSize = 64 * 1024;
alignas(16) static uint8_t tensor_arena[kArenaSize];

static exs::Features feat;
static int8_t feats[exs::kFrames * exs::kMels];

void setup() {
  Serial.begin(115200);
  delay(2000);
  Serial.println("exs_model_test start");
  feat.init();

  const tflite::Model *model = tflite::GetModel(exs_board_model);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    Serial.println("schema version mismatch");
    return;
  }
  static tflite::AllOpsResolver resolver;
  static tflite::MicroInterpreter interp(model, resolver, tensor_arena, kArenaSize);
  if (interp.AllocateTensors() != kTfLiteOk) {
    Serial.println("AllocateTensors failed (try a bigger kArenaSize)");
    return;
  }
  TfLiteTensor *in = interp.input(0);
  TfLiteTensor *out = interp.output(0);
  Serial.printf("arena used: %u bytes, input bytes %u, scale %.6f zp %d\n",
                (unsigned)interp.arena_used_bytes(), (unsigned)in->bytes,
                in->params.scale, (int)in->params.zero_point);

  for (int v = 0; v < kNumVectors; v++) {
    uint32_t t0 = micros();
    feat.compute(kRaw[v], feats, kInputScale, kInputZeroPoint);
    uint32_t t1 = micros();
    for (int i = 0; i < exs::kFrames * exs::kMels; i++) in->data.int8[i] = feats[i];
    if (interp.Invoke() != kTfLiteOk) {
      Serial.println("Invoke failed");
      return;
    }
    uint32_t t2 = micros();

    int best = 0;
    int maxd = 0;
    for (int c = 0; c < kNumClasses; c++) {
      if (out->data.int8[c] > out->data.int8[best]) best = c;
      int d = abs((int)out->data.int8[c] - (int)kOut[v][c]);
      if (d > maxd) maxd = d;
    }
    Serial.printf("%s: features %lu ms, model %lu ms, class %s, p=%.3f, max diff to Python %d\n",
                  kVectorNames[v], (unsigned long)((t1 - t0) / 1000),
                  (unsigned long)((t2 - t1) / 1000), kClassNames[best],
                  (out->data.int8[best] - kOutputZeroPoint) * kOutputScale, maxd);
  }
  Serial.println("done");
}

void loop() {}
