// exs_features_test.ino
// Checks that the board computes the same audio features as Python.
#include "exs_features.h"
#include "exs_test_vectors.h"

static exs::Features feat;
static int8_t out[exs::kFrames * exs::kMels];

void setup() {
  Serial.begin(115200);
  delay(2000);
  feat.init();
  Serial.println("exs_features_test start");

  for (int v = 0; v < kNumVectors; v++) {
    uint32_t t0 = micros();
    feat.compute(kRaw[v], out, 0.0520186797f, -58);
    uint32_t dt = micros() - t0;

    int diff = 0, maxd = 0;
    for (int i = 0; i < exs::kFrames * exs::kMels; i++) {
      int d = abs((int)out[i] - (int)kIn[v][i]);
      if (d) diff++;
      if (d > maxd) maxd = d;
    }
    Serial.printf("%s: time %lu ms, differing %d of %d, max diff %d\n",
                  kVectorNames[v], (unsigned long)(dt / 1000), diff,
                  exs::kFrames * exs::kMels, maxd);
  }
  Serial.println("done");
}

void loop() {}