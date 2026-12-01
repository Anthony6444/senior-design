// force_node.ino — SingleTact force sensor(s) -> ESP-NOW sensor node
//
// - Reads each SingleTact over I2C at FORCE_HZ (software paced: the sensor has
//   no FIFO, so one bus read per sample per sensor)
// - Batches BATCH samples per packet (one GRP_FORCE block, one channel per sensor)
// - Finds the hub automatically from its sync beacons (no MAC to hard-code)
// - Timestamps samples on the hub's clock using those beacons
//
// Wiring: SDA -> GPIO 21, SCL -> GPIO 22, VCC -> 3V3, GND -> GND
// Values are raw sensor counts: 10-bit, 0..1023, with the usable range 256..767
// (0x100..0x2FF) and ~256 unloaded. The host subtracts the baseline and scales.

#include <Arduino.h>
#include <Wire.h>
#include <WiFi.h>
#include <esp_now.h>
#include <esp_wifi.h>
#include <esp_timer.h>
#include <esp_arduino_version.h>
#include "protocol.h"

// ---------- configuration ----------
#define DEVICE_ID   3        // unique per node
#define SDA_PIN     21
#define SCL_PIN     22
#define FORCE_HZ    100      // per sensor; 15..500 is sane (one I2C read ~0.5 ms each)
#define BATCH       20       // samples per packet (20 @ 100 Hz = 5 packets/s)

// One entry per sensor on the bus, in channel order. Sensors ship as 0x04, so a
// multi-sensor bus needs each one re-addressed first (SingleTact USB tool).
static const uint8_t SENSOR_ADDR[] = { 0x04 };
static const uint8_t N_SENSORS = sizeof(SENSOR_ADDR);

// ---------- SingleTact I2C interface ----------
// The sensor data region starts at 128 and must be read as a block:
//   128,129 frame index   130,131 timestamp (0.1 ms)   132,133 sensor output
// Reading only 128..129 gets the frame counter, not the force.
#define CMD_READ          0x01
#define REG_SENSOR_DATA   128
#define SENSOR_DATA_BYTES 6      // 128..133
#define OUTPUT_OFFSET     4      // sensor output MSB within that block
#define I2C_TIMEOUT_MS    20     // never block long enough to trip the watchdog

const uint16_t PERIOD_US = 1000000UL / FORCE_HZ;

// ---------- hub discovery + clock sync (written from the Wi-Fi task) ----------
static uint8_t           hubMac[6];
static volatile bool     hubKnown = false;
static bool              peerAdded = false;
static volatile uint32_t clockOffset = 0;   // hub_us - local_us (mod 2^32)
static volatile bool     synced = false;
static volatile uint8_t  outliers = 0;

// ---------- sample batch ----------
static int16_t  forceBuf[BATCH][sizeof(SENSOR_ADDR)];
static int16_t  lastValue[sizeof(SENSOR_ADDR)];   // held across a failed read
static uint8_t  nInBatch = 0;
static uint32_t batchT0 = 0;
static uint32_t nextSampleUs = 0;

// ---------- counters ----------
static uint16_t dataSeq = 0, statusSeq = 0;
static uint16_t readErrors = 0, sendErrors = 0;
static uint32_t lastStatusMs = 0;

static inline uint32_t hubNow() { return (uint32_t)esp_timer_get_time() + clockOffset; }

// ===================== SingleTact =====================
// Reads nBytes from one sensor starting at location. Returns true on success.
bool readSensorRegisters(uint8_t addr, uint8_t location, uint8_t nBytes, uint8_t* out) {
  Wire.beginTransmission(addr);
  Wire.write(CMD_READ);
  Wire.write(location);
  Wire.write(nBytes);
  if (Wire.endTransmission() != 0) return false;        // sensor did not acknowledge

  if (Wire.requestFrom(addr, nBytes) != nBytes) return false;   // short read or bus timeout
  for (uint8_t i = 0; i < nBytes; i++) {
    if (!Wire.available()) return false;
    out[i] = Wire.read();
  }
  return true;
}

// Fills one row of the batch. A sensor that fails to answer repeats its last
// value, so the block keeps its uniform PERIOD_US spacing.
void readAllSensors(int16_t* row) {
  for (uint8_t i = 0; i < N_SENSORS; i++) {
    uint8_t raw[SENSOR_DATA_BYTES];
    if (readSensorRegisters(SENSOR_ADDR[i], REG_SENSOR_DATA, SENSOR_DATA_BYTES, raw)) {
      lastValue[i] = (int16_t)((raw[OUTPUT_OFFSET] << 8) | raw[OUTPUT_OFFSET + 1]);
    } else {
      readErrors++;
    }
    row[i] = lastValue[i];
  }
}

// Prints every address that acknowledges, so we can see what is really present.
void scanBus() {
  uint8_t found = 0;
  Serial.println("Scanning I2C bus...");
  for (uint8_t addr = 1; addr < 127; addr++) {
    Wire.beginTransmission(addr);
    if (Wire.endTransmission() == 0) {
      Serial.printf("  device at 0x%02X\n", addr);
      found++;
    }
    delay(2);                                 // keep the bus calm between probes
  }
  if (found == 0) Serial.println("  nothing responded - check wiring and pull-ups");
}

// ===================== ESP-NOW =====================
void handleRx(const uint8_t* mac, const uint8_t* data, int len) {
  if (len < (int)sizeof(SyncBeacon) || data[0] != PKT_SYNC) return;
  uint32_t localNow = (uint32_t)esp_timer_get_time();
  SyncBeacon b;
  memcpy(&b, data, sizeof(b));

  uint32_t candidate = b.hub_us - localNow;   // wraps correctly in uint32 math
  if (!synced) {
    clockOffset = candidate;
    synced = true;
  } else {
    int32_t d = (int32_t)(candidate - clockOffset);
    if (abs(d) < 5000) {                      // normal: smooth out radio jitter
      clockOffset += (uint32_t)(d / 8);
      outliers = 0;
    } else if (++outliers > 5) {              // hub rebooted etc.: re-lock
      clockOffset = candidate;
      outliers = 0;
    }
  }
  if (!hubKnown) { memcpy(hubMac, mac, 6); hubKnown = true; }
}

#if ESP_ARDUINO_VERSION_MAJOR >= 3
void onRecv(const esp_now_recv_info_t* info, const uint8_t* data, int len) { handleRx(info->src_addr, data, len); }
#else
void onRecv(const uint8_t* mac, const uint8_t* data, int len) { handleRx(mac, data, len); }
#endif

void setupEspNow() {
  WiFi.mode(WIFI_STA);
  WiFi.disconnect();
  esp_wifi_set_ps(WIFI_PS_NONE);              // keep the radio awake: don't miss sync beacons
  esp_wifi_set_promiscuous(true);             // allows setting the channel without an AP
  esp_wifi_set_channel(ESPNOW_CHANNEL, WIFI_SECOND_CHAN_NONE);
  esp_wifi_set_promiscuous(false);
  if (esp_now_init() != ESP_OK) {
    Serial.println("ESP-NOW init failed");
    while (true) delay(1000);
  }
  esp_now_register_recv_cb(onRecv);
}

void addHubPeer() {
  esp_now_peer_info_t p = {};
  memcpy(p.peer_addr, hubMac, 6);
  p.channel = ESPNOW_CHANNEL;
  p.ifidx   = WIFI_IF_STA;
  p.encrypt = false;
  if (esp_now_add_peer(&p) == ESP_OK) {
    peerAdded = true;
    Serial.printf("Hub found: %02X:%02X:%02X:%02X:%02X:%02X\n",
                  hubMac[0], hubMac[1], hubMac[2], hubMac[3], hubMac[4], hubMac[5]);
  }
}

void sendBatch() {
  if (!peerAdded || !synced) return;          // nowhere to send yet

  uint8_t pkt[ESPNOW_MAX_PAYLOAD];
  size_t o = 0;

  PacketHeader h = { PKT_DATA, DEVICE_ID, dataSeq++, batchT0, 1 };
  memcpy(pkt + o, &h, sizeof(h)); o += sizeof(h);

  BlockHeader bf = { GRP_FORCE, N_SENSORS, DT_I16, nInBatch, PERIOD_US, 0 };
  memcpy(pkt + o, &bf, sizeof(bf)); o += sizeof(bf);

  size_t bytes = (size_t)nInBatch * N_SENSORS * 2;
  memcpy(pkt + o, forceBuf, bytes); o += bytes;

  if (esp_now_send(hubMac, pkt, o) != ESP_OK) sendErrors++;
}

void sendStatus() {
  if (!peerAdded) return;
  StatusPacket s = { PKT_STATUS, DEVICE_ID, statusSeq++, hubNow(),
                     FORCE_HZ, readErrors, sendErrors, (uint8_t)synced, 255 };
  // No FIFO on this sensor, so the overflow field carries failed I2C reads.
  if (esp_now_send(hubMac, (uint8_t*)&s, sizeof(s)) != ESP_OK) sendErrors++;
}

// ===================== main =====================
void setup() {
  Serial.begin(115200);
  delay(500);                                 // let USB serial settle

  Wire.begin(SDA_PIN, SCL_PIN);
  Wire.setClock(100000);                      // SingleTact is happiest at 100 kHz
  Wire.setTimeOut(I2C_TIMEOUT_MS);            // never block forever on a stuck bus

  Serial.println();
  Serial.printf("Node %d: %d SingleTact sensor(s) @ %d Hz\n", DEVICE_ID, N_SENSORS, FORCE_HZ);
  scanBus();

  for (uint8_t i = 0; i < N_SENSORS; i++) {
    uint8_t raw[SENSOR_DATA_BYTES];
    if (readSensorRegisters(SENSOR_ADDR[i], REG_SENSOR_DATA, SENSOR_DATA_BYTES, raw)) {
      lastValue[i] = (int16_t)((raw[OUTPUT_OFFSET] << 8) | raw[OUTPUT_OFFSET + 1]);
      Serial.printf("  sensor %d @ 0x%02X: %d (frame %u)\n", i, SENSOR_ADDR[i],
                    lastValue[i], (unsigned)((raw[0] << 8) | raw[1]));
    } else {
      lastValue[i] = 0;
      Serial.printf("  sensor %d @ 0x%02X: no response\n", i, SENSOR_ADDR[i]);
    }
  }

  setupEspNow();
  Serial.println("Waiting for hub beacon...");
  nextSampleUs = (uint32_t)esp_timer_get_time();
}

void loop() {
  if (hubKnown && !peerAdded) addHubPeer();

  // The clock offset jumps when the first beacon lands, so a batch started
  // before that would carry a bogus timestamp: drop it.
  static bool wasSynced = false;
  if (synced != wasSynced) { wasSynced = synced; nInBatch = 0; }

  uint32_t localNow = (uint32_t)esp_timer_get_time();
  if ((int32_t)(localNow - nextSampleUs) >= 0) {
    if (nInBatch == 0) batchT0 = hubNow();
    readAllSensors(forceBuf[nInBatch]);
    nInBatch++;

    nextSampleUs += PERIOD_US;
    // Fell more than a period behind (slow bus, long radio stall): restart the
    // schedule rather than burst-sampling to catch up.
    if ((int32_t)((uint32_t)esp_timer_get_time() - nextSampleUs) >= (int32_t)PERIOD_US) {
      nextSampleUs = (uint32_t)esp_timer_get_time() + PERIOD_US;
    }

    if (nInBatch == BATCH) { sendBatch(); nInBatch = 0; }
  }

  if (millis() - lastStatusMs >= 1000) { lastStatusMs = millis(); sendStatus(); }
}
