// Sensing node: measures the RMS current of one circuit with a CT clamp and uploads the
// samples to the ingest API in batches.
//
// Two FreeRTOS tasks share a ring buffer. The measurement task never waits for the
// network, so a slow or failed upload leaves no holes in the data. The upload task sends
// what has piled up and removes samples from the buffer only after the server has
// acknowledged them; if the acknowledgement is lost and the batch is sent again, the
// server recognises the (boot_id, seq) pairs and stores nothing twice.

#include <Arduino.h>
#include <HTTPClient.h>
#include <WiFi.h>
#include <esp_random.h>
#include <sys/time.h>

#include <algorithm>
#include <cinttypes>
#include <cmath>

#include "config.h"

struct Sample {
  int64_t timestampMs;  // Unix time, UTC
  uint32_t seq;
  float amps;
};

static Sample ring[BUFFER_CAPACITY];
static size_t ringHead = 0;  // index of the oldest sample
static size_t ringCount = 0;
static uint32_t droppedSamples = 0;
static SemaphoreHandle_t ringLock;

static uint32_t bootId;

// Buffer

static void pushSample(const Sample &sample) {
  xSemaphoreTake(ringLock, portMAX_DELAY);
  if (ringCount == BUFFER_CAPACITY) {
    // The server has been unreachable for too long: give up the oldest sample. The
    // missing seq number lets the server count it as lost.
    ringHead = (ringHead + 1) % BUFFER_CAPACITY;
    ringCount--;
    droppedSamples++;
  }
  ring[(ringHead + ringCount) % BUFFER_CAPACITY] = sample;
  ringCount++;
  xSemaphoreGive(ringLock);
}

static size_t copyOldest(Sample *out, size_t maxCount) {
  xSemaphoreTake(ringLock, portMAX_DELAY);
  const size_t count = std::min(maxCount, ringCount);
  for (size_t i = 0; i < count; i++) {
    out[i] = ring[(ringHead + i) % BUFFER_CAPACITY];
  }
  xSemaphoreGive(ringLock);
  return count;
}

// Forget everything up to and including lastSeq. Going by seq rather than by count stays
// correct even if the buffer overflowed while the upload was in flight.
static void releaseUpTo(uint32_t lastSeq) {
  xSemaphoreTake(ringLock, portMAX_DELAY);
  while (ringCount > 0 && ring[ringHead].seq <= lastSeq) {
    ringHead = (ringHead + 1) % BUFFER_CAPACITY;
    ringCount--;
  }
  xSemaphoreGive(ringLock);
}

// Measurement

static int64_t nowMs() {
  struct timeval tv;
  gettimeofday(&tv, nullptr);
  return int64_t(tv.tv_sec) * 1000 + tv.tv_usec / 1000;
}

// RMS current over a whole number of mains cycles, so the result doesn't depend on where
// in the cycle the window starts. The CT signal rides on a DC bias of about half the
// supply voltage; working with the variance removes the bias without knowing it exactly.
static float measureAmps(float &biasMv) {
  const uint32_t windowUs = 1000000UL * CYCLES_PER_MEASUREMENT / MAINS_HZ;
  double sum = 0;
  double sumSquares = 0;
  uint32_t count = 0;
  const uint32_t start = micros();
  while (micros() - start < windowUs) {
    const double mv = analogReadMilliVolts(CT_PIN);
    sum += mv;
    sumSquares += mv * mv;
    count++;
  }
  const double mean = sum / count;
  const double variance = std::max(sumSquares / count - mean * mean, 0.0);
  biasMv = mean;

  const double amps = std::sqrt(variance) / 1000.0 * CT_AMPS_PER_VOLT * CALIBRATION;
  // ADC noise is independent of the signal, so their squares add up; take the noise
  // measured with no load back out the same way.
  const double signal = amps * amps - double(NOISE_FLOOR_A) * NOISE_FLOOR_A;
  return signal > 0 ? float(std::sqrt(signal)) : 0.0f;
}

static void measureTask(void *) {
  uint32_t seq = 0;
  TickType_t wake = xTaskGetTickCount();
  for (;;) {
    const int64_t ts = nowMs();
    float biasMv = 0;
    const float amps = measureAmps(biasMv);
    pushSample({ts, seq, amps});

    Serial.printf("#%" PRIu32 "  %.3f A  (bias %.0f mV)\n", seq, amps, biasMv);
    // The bias should sit near 1650 mV; far from it, the clamp or the divider is not connected.
    if (biasMv < 800 || biasMv > 2500) {
      Serial.println("  bias out of range: check the CT jack and the bias resistors");
    }
    seq++;
    vTaskDelayUntil(&wake, pdMS_TO_TICKS(SAMPLE_PERIOD_MS));
  }
}

// Upload

static String buildPayload(const Sample *samples, size_t count) {
  String body;
  body.reserve(64 + count * 56);
  body += "{\"device_id\":\"";
  body += DEVICE_ID;
  body += "\",\"boot_id\":";
  body += String(bootId);
  body += ",\"samples\":[";
  char item[72];
  for (size_t i = 0; i < count; i++) {
    snprintf(item, sizeof item, "%s{\"seq\":%" PRIu32 ",\"ts\":%" PRId64 ",\"irms\":%.3f}",
             i ? "," : "", samples[i].seq, samples[i].timestampMs, samples[i].amps);
    body += item;
  }
  body += "]}";
  return body;
}

static bool postBatch(const String &body) {
  HTTPClient http;
  http.setTimeout(8000);
  if (!http.begin(INGEST_URL)) {
    return false;
  }
  http.addHeader("Content-Type", "application/json");
  http.addHeader("X-Api-Key", API_KEY);
  const int status = http.POST(body);
  if (status != 200) {
    const String reason = status < 0 ? HTTPClient::errorToString(status) : http.getString();
    Serial.printf("upload failed: %d %s\n", status, reason.c_str());
  }
  http.end();
  return status == 200;
}

static void uploadTask(void *) {
  static Sample batch[MAX_BATCH];
  for (;;) {
    vTaskDelay(pdMS_TO_TICKS(UPLOAD_PERIOD_MS));
    if (WiFi.status() != WL_CONNECTED) {
      Serial.println("Wi-Fi down, keeping samples for later");
      continue;  // the Wi-Fi driver reconnects on its own
    }
    // Send everything that has piled up, a batch at a time. On the first failure, wait
    // for the next period instead of hammering the server.
    size_t count;
    while ((count = copyOldest(batch, MAX_BATCH)) > 0) {
      if (!postBatch(buildPayload(batch, count))) {
        break;
      }
      releaseUpTo(batch[count - 1].seq);
    }
    if (droppedSamples > 0) {
      Serial.printf("%" PRIu32 " samples dropped so far because the buffer was full\n", droppedSamples);
    }
  }
}

// Start-up

static void connectWifi() {
  WiFi.mode(WIFI_STA);
  WiFi.setAutoReconnect(true);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  Serial.print("connecting to Wi-Fi");
  const uint32_t started = millis();
  while (WiFi.status() != WL_CONNECTED) {
    if (millis() - started > 60000) {
      Serial.println("\nno Wi-Fi after a minute, restarting");
      ESP.restart();
    }
    delay(500);
    Serial.print('.');
  }
  Serial.printf("\nconnected, IP %s\n", WiFi.localIP().toString().c_str());
}

// Samples need real timestamps, so nothing is measured until NTP has set the clock.
static void waitForTime() {
  configTime(0, 0, NTP_SERVER_1, NTP_SERVER_2);
  Serial.print("waiting for NTP time");
  while (time(nullptr) < 1600000000) {
    delay(500);
    Serial.print('.');
  }
  Serial.println(" ok");
}

void setup() {
  Serial.begin(115200);
  analogReadResolution(12);
  analogSetPinAttenuation(CT_PIN, ADC_11db);

  connectWifi();
  waitForTime();

  bootId = esp_random();
  ringLock = xSemaphoreCreateMutex();
  Serial.printf("device %s, boot id %" PRIu32 "\n", DEVICE_ID, bootId);

  // Measuring runs on core 1, uploading on core 0 next to the Wi-Fi stack.
  xTaskCreatePinnedToCore(measureTask, "measure", 4096, nullptr, 2, nullptr, 1);
  xTaskCreatePinnedToCore(uploadTask, "upload", 8192, nullptr, 1, nullptr, 0);
}

void loop() {
  vTaskDelete(nullptr);  // everything happens in the two tasks
}
