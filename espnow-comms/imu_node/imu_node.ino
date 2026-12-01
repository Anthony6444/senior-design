// imu_node.ino — MPU6050 -> ESP-NOW sensor node
//
// - Samples accel + gyro at SAMPLE_HZ using the MPU6050's internal FIFO
// - Batches BATCH samples per packet (two blocks: accel, gyro)
// - Finds the hub automatically from its sync beacons (no MAC to hard-code)
// - Timestamps samples on the hub's clock using those beacons
//
// Wiring: SDA -> GPIO 14, SCL -> GPIO 13, VCC -> 3V3, GND -> GND, AD0 -> GND

#include <Arduino.h>
#include <Wire.h>
#include <WiFi.h>
#include <esp_now.h>
#include <esp_wifi.h>
#include <esp_timer.h>
#include <esp_arduino_version.h>
#include "protocol.h"

// ---------- configuration ----------
#define DEVICE_ID   2        // unique per node
#define SDA_PIN     14
#define SCL_PIN     13
#define SAMPLE_HZ   1000     // 1000, 500, 250, 200, 125, 100 ... (1000 / n)
#define BATCH       10       // samples per packet (10 @ 1 kHz = 100 packets/s)

// ---------- MPU6050 registers ----------
#define MPU_ADDR      0x68
#define SMPLRT_DIV    0x19
#define CONFIG_REG    0x1A
#define GYRO_CONFIG   0x1B
#define ACCEL_CONFIG  0x1C
#define FIFO_EN_REG   0x23
#define USER_CTRL     0x6A
#define PWR_MGMT_1    0x6B
#define FIFO_COUNTH   0x72
#define FIFO_R_W      0x74
#define WHO_AM_I      0x75

const uint16_t PERIOD_US    = 1000000UL / SAMPLE_HZ;
const uint8_t  SAMPLE_BYTES = 12;     // accel XYZ + gyro XYZ, 2 bytes each
const uint16_t FIFO_SIZE    = 1024;

// ---------- hub discovery + clock sync (written from the Wi-Fi task) ----------
static uint8_t           hubMac[6];
static volatile bool     hubKnown = false;
static bool              peerAdded = false;
static volatile uint32_t clockOffset = 0;   // hub_us - local_us (mod 2^32)
static volatile bool     synced = false;
static volatile uint8_t  outliers = 0;

// ---------- sample batch ----------
static int16_t  accBuf[BATCH][3];
static int16_t  gyrBuf[BATCH][3];
static uint8_t  nInBatch = 0;
static uint32_t batchT0 = 0;

// ---------- counters ----------
static uint16_t dataSeq = 0, statusSeq = 0;
static uint16_t fifoOverflows = 0, sendErrors = 0;
static uint32_t lastStatusMs = 0;

static inline uint32_t hubNow() { return (uint32_t)esp_timer_get_time() + clockOffset; }

// ===================== I2C helpers =====================
void writeRegister(uint8_t reg, uint8_t value) {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(reg);
  Wire.write(value);
  Wire.endTransmission(true);
}

uint8_t readRegister(uint8_t reg) {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(reg);
  Wire.endTransmission(false);
  Wire.requestFrom((uint8_t)MPU_ADDR, (uint8_t)1, (uint8_t)true);
  return Wire.available() ? Wire.read() : 0xFF;
}

uint16_t fifoCount() {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(FIFO_COUNTH);
  Wire.endTransmission(false);
  if (Wire.requestFrom((uint8_t)MPU_ADDR, (uint8_t)2, (uint8_t)true) != 2) return 0;
  uint16_t hi = Wire.read(), lo = Wire.read();
  return (hi << 8) | lo;
}

bool readFifo(uint8_t* buf, uint8_t len) {      // len <= 120 (Wire buffer is 128)
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(FIFO_R_W);
  Wire.endTransmission(false);
  if (Wire.requestFrom((uint8_t)MPU_ADDR, len, (uint8_t)true) != len) return false;
  for (uint8_t i = 0; i < len; i++) buf[i] = Wire.read();
  return true;
}

void resetFifo() {
  writeRegister(USER_CTRL, 0x04);   // FIFO_RESET
  delayMicroseconds(100);
  writeRegister(USER_CTRL, 0x40);   // FIFO_EN
  nInBatch = 0;                     // drop the partial batch; timing restarts
}

void setupMpu() {
  writeRegister(PWR_MGMT_1, 0x80);  // device reset
  delay(100);
  writeRegister(PWR_MGMT_1, 0x01);  // wake, PLL with gyro X clock
  delay(50);
  writeRegister(CONFIG_REG,  0x01); // DLPF ~184 Hz -> 1 kHz internal rate
  writeRegister(SMPLRT_DIV,  (1000 / SAMPLE_HZ) - 1);
  writeRegister(GYRO_CONFIG, 0x10); // ±1000 °/s  -> 32.8 LSB per °/s
  writeRegister(ACCEL_CONFIG,0x10); // ±8 g       -> 4096 LSB per g
  writeRegister(FIFO_EN_REG, 0x78); // accel + gyro X/Y/Z into FIFO
  resetFifo();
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
  uint8_t pkt[ESPNOW_MAX_PAYLOAD];
  size_t o = 0;

  PacketHeader h = { PKT_DATA, DEVICE_ID, dataSeq++, batchT0, 2 };
  memcpy(pkt + o, &h, sizeof(h)); o += sizeof(h);

  BlockHeader ba = { GRP_ACCEL, 3, DT_I16, nInBatch, PERIOD_US, 0 };
  memcpy(pkt + o, &ba, sizeof(ba)); o += sizeof(ba);
  memcpy(pkt + o, accBuf, nInBatch * 6); o += nInBatch * 6;

  BlockHeader bg = { GRP_GYRO, 3, DT_I16, nInBatch, PERIOD_US, 0 };
  memcpy(pkt + o, &bg, sizeof(bg)); o += sizeof(bg);
  memcpy(pkt + o, gyrBuf, nInBatch * 6); o += nInBatch * 6;

  // Force sensors later: add a third block here, e.g.
  // BlockHeader bf = { GRP_FORCE, 3, DT_I24, nForce, FORCE_PERIOD_US, offset };

  if (!peerAdded || !synced) return;          // nowhere to send yet
  if (esp_now_send(hubMac, pkt, o) != ESP_OK) sendErrors++;
}

void sendStatus() {
  if (!peerAdded) return;
  StatusPacket s = { PKT_STATUS, DEVICE_ID, statusSeq++, hubNow(),
                     SAMPLE_HZ, fifoOverflows, sendErrors, (uint8_t)synced, 255 };
  if (esp_now_send(hubMac, (uint8_t*)&s, sizeof(s)) != ESP_OK) sendErrors++;
}

// ===================== main =====================
void setup() {
  Serial.begin(115200);
  Wire.begin(SDA_PIN, SCL_PIN);
  Wire.setClock(400000);

  uint8_t id = readRegister(WHO_AM_I);
  if (id != 0x68) {
    Serial.printf("MPU6050 not found (WHO_AM_I = 0x%02X). Check wiring/address.\n", id);
    while (true) delay(1000);
  }
  setupEspNow();
  setupMpu();
  Serial.printf("Node %d: MPU6050 @ %d Hz, waiting for hub beacon...\n", DEVICE_ID, SAMPLE_HZ);
}

void loop() {
  if (hubKnown && !peerAdded) addHubPeer();

  uint16_t count = fifoCount();
  if (count >= FIFO_SIZE - SAMPLE_BYTES) {    // overflowed (data now misaligned)
    fifoOverflows++;
    resetFifo();
    return;
  }

  uint16_t avail = count / SAMPLE_BYTES;
  if (avail > 0) {
    // The newest sample in the FIFO was taken ~now; older ones are PERIOD_US apart.
    uint32_t now = hubNow();
    uint8_t  buf[BATCH * SAMPLE_BYTES];

    for (uint16_t j = 0; j < avail; ) {
      uint8_t k = min<uint16_t>(avail - j, BATCH - nInBatch);
      if (!readFifo(buf, k * SAMPLE_BYTES)) { resetFifo(); return; }

      for (uint8_t i = 0; i < k; i++) {
        if (nInBatch == 0) batchT0 = now - (uint32_t)(avail - 1 - (j + i)) * PERIOD_US;
        const uint8_t* s = buf + i * SAMPLE_BYTES;   // MPU order: AX AY AZ GX GY GZ, big-endian
        for (uint8_t c = 0; c < 3; c++) {
          accBuf[nInBatch][c] = (int16_t)((s[c * 2]     << 8) | s[c * 2 + 1]);
          gyrBuf[nInBatch][c] = (int16_t)((s[6 + c * 2] << 8) | s[6 + c * 2 + 1]);
        }
        nInBatch++;
      }
      j += k;
      if (nInBatch == BATCH) { sendBatch(); nInBatch = 0; }
    }
  }

  if (millis() - lastStatusMs >= 1000) { lastStatusMs = millis(); sendStatus(); }
}
