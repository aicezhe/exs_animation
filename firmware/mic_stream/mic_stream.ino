// mic_stream.ino
// Streams raw 16 kHz / 16-bit / mono PCM from the XIAO ESP32-S3 Sense PDM mic over USB.
// Needs Arduino-ESP32 core 3.x (ESP_I2S.h). Not tested on the board yet.
//
// Tools settings:
//   Board: XIAO_ESP32S3
//   USB CDC On Boot: Enabled   (otherwise Serial does not go over USB-C)
//   Close Serial Monitor before running tools/record_serial.py (the port must be free)

#include <ESP_I2S.h>

const int SAMPLE_RATE = 16000;  // Hz, same as the training data
const int PIN_PDM_CLK = 42;     // from Seeed wiki
const int PIN_PDM_DATA = 41;    // from Seeed wiki

I2SClass I2S;

void setup() {
  Serial.begin(921600);  // value is ignored by native USB CDC, kept for clarity

  I2S.setPinsPdmRx(PIN_PDM_CLK, PIN_PDM_DATA);
  if (!I2S.begin(I2S_MODE_PDM_RX, SAMPLE_RATE, I2S_DATA_BIT_WIDTH_16BIT, I2S_SLOT_MODE_MONO)) {
    while (true) { delay(1000); }  // mic init failed: stay silent, script will time out
  }
}

void loop() {
  static uint8_t buf[1024];
  size_t n = I2S.readBytes((char *)buf, sizeof(buf));
  if (n > 0) {
    Serial.write(buf, n);
  }
}