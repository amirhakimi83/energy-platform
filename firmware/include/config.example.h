// Copy this file to config.h and fill in your own values.
// config.h is ignored by git, so the Wi-Fi password never ends up in the repository.
#pragma once

#include <cstddef>
#include <cstdint>

// Network
constexpr char WIFI_SSID[] = "your-wifi";
constexpr char WIFI_PASSWORD[] = "your-password";

// The machine running `python -m energy_platform serve`, on the same network.
constexpr char INGEST_URL[] = "http://192.168.1.10:8000/api/ingest";
constexpr char API_KEY[] = "change-me";  // INGEST_API_KEY on the server
constexpr char DEVICE_ID[] = "kitchen";  // letters, digits, '.', '-' and '_'

// Samples are stamped in UTC; local time is the server's business.
constexpr char NTP_SERVER_1[] = "ir.pool.ntp.org";
constexpr char NTP_SERVER_2[] = "pool.ntp.org";

// Current transformer. The SCT-013-030 has a built-in burden resistor and gives
// 1 V RMS at 30 A. Must be an ADC1 pin (GPIO 32-39): ADC2 can't be used while Wi-Fi is on.
constexpr int CT_PIN = 34;
constexpr float CT_AMPS_PER_VOLT = 30.0f;
// Found during calibration, see docs/hardware.md.
constexpr float CALIBRATION = 1.0f;
constexpr float NOISE_FLOOR_A = 0.0f;

// Each measurement covers a whole number of mains cycles (10 cycles = 200 ms at 50 Hz).
constexpr int MAINS_HZ = 50;
constexpr int CYCLES_PER_MEASUREMENT = 10;
constexpr uint32_t SAMPLE_PERIOD_MS = 2000;
constexpr uint32_t UPLOAD_PERIOD_MS = 10000;
constexpr size_t MAX_BATCH = 100;
// Samples kept while the server is unreachable: one hour at one sample every two seconds.
constexpr size_t BUFFER_CAPACITY = 1800;
