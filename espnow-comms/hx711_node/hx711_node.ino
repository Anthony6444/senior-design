// hx711_node.ino — HX711 load cell amplifier -> ESP-NOW sensor node
//
// - Reads the HX711's 24-bit conversions as they become ready (the chip paces
//   itself at 10 or 80 SPS depending on its RATE pin; nothing here sets it)
// - Sends GRP_FORCE blocks as DT_I24, batched while the samples stay close
//   enough together for one block's 16-bit period field
// - Finds the hub automatically from its sync beacons (no MAC to hard-code)
// - Timestamps samples on the hub's clock using those beacons
//
// Wiring: SCK -> GPIO 14, DT/DOUT -> GPIO 13, VCC -> 3V3, GND -> GND
//
// Powering the HX711 from 5V puts 5V on DT: level-shift it or run the board at
// 3V3 (quieter, slightly less headroom) before connecting it to GPIO 13.
// These are the same pins imu_node uses for I2C, so the two sketches cannot
// share one ESP32 unmodified.
//
// Values are raw ADC counts, signed, roughly ±8.4M full scale. Zeroing and the
// counts-per-newton scale factor belong on the host.

#include <Arduino.h>
#include <WiFi.h>
#include <esp_now.h>
#include <esp_wifi.h>
#include <esp_timer.h>
#include <esp_arduino_version.h>
#include "protocol.h"

// ---------- configuration ----------
#define DEVICE_ID    4       // unique per node
#define SCK_PIN      14
#define DT_PIN       13
#define GAIN_PULSES  1       // 1 = ch A gain 128, 2 = ch B gain 32, 3 = ch A gain 64
#define BATCH        8       // max samples per packet

// A block spaces its samples by one uint16 period_us, so a batch may only span
// what that can describe. Flushing at 50 ms keeps every period in range and
// caps latency: at 80 SPS that batches 4 samples, at 10 SPS one per packet.
#define MAX_SPAN_US  50000

// ---------- hub discovery + clock sync (written from the Wi-Fi task) ----------
static uint8_t           hubMac[6];
static volatile bool     hubKnown = false;
static bool              peerAdded = false;
static volatile uint32_t clockOffset = 0;   // hub_us - local_us (mod 2^32)
static volatile bool     synced = false;
static volatile uint8_t  outliers = 0;

// ---------- sample batch ----------
static int32_t  sampleVal[BATCH];
static uint32_t sampleT[BATCH];             // hub clock, per sample
static uint8_t  nInBatch = 0;

// ---------- counters ----------
static uint16_t dataSeq = 0, statusSeq = 0;
static uint16_t readErrors = 0, sendErrors = 0;
static uint32_t lastStatusMs = 0;
static uint32_t lastSampleMs = 0;
static uint16_t measuredRate = 0;           // samples in the last second

static inline uint32_t hubNow() { return (uint32_t)esp_timer_get_time() + clockOffset; }

// ===================== HX711 =====================
// The chip powers down if SCK stays high longer than 60 us, so the 25 clock
// pulses run with interrupts off on this core. Wi-Fi lives on the other core,
// and ~100 us is short enough not to disturb it.
static portMUX_TYPE hxMux = portMUX_INITIALIZER_UNLOCKED;

static inline bool hx711Ready() { return digitalRead(DT_PIN) == LOW; }

// Clocks out one conversion. Returns false if the chip stopped being ready.
bool readHx711(int32_t* out) {
  uint32_t raw = 0;

  portENTER_CRITICAL(&hxMux);
  if (digitalRead(DT_PIN) != LOW) {         // lost it between the check and here
    portEXIT_CRITICAL(&hxMux);
    return false;
  }
  for (uint8_t i = 0; i < 24; i++) {        // MSB first
    digitalWrite(SCK_PIN, HIGH);
    delayMicroseconds(1);
    raw = (raw << 1) | (digitalRead(DT_PIN) ? 1 : 0);
    digitalWrite(SCK_PIN, LOW);
    delayMicroseconds(1);
  }
  for (uint8_t i = 0; i < GAIN_PULSES; i++) {   // selects channel/gain for the NEXT conversion
    digitalWrite(SCK_PIN, HIGH);
    delayMicroseconds(1);
    digitalWrite(SCK_PIN, LOW);
    delayMicroseconds(1);
  }
  portEXIT_CRITICAL(&hxMux);

  if (raw & 0x800000UL) raw |= 0xFF000000UL;    // sign-extend 24 -> 32 bits
  *out = (int32_t)raw;
  return true;
}

void resetHx711() {
  digitalWrite(SCK_PIN, HIGH);              // >60 us high = power down
  delayMicroseconds(100);
  digitalWrite(SCK_PIN, LOW);               // and back up, gain reset to 128
  delay(10);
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

void flushBatch() {
  if (nInBatch == 0) return;
  if (!peerAdded || !synced) { nInBatch = 0; return; }   // nowhere to send yet

  // The HX711 paces itself, so the spacing is measured rather than assumed.
  uint16_t period = 0;
  if (nInBatch > 1) {
    uint32_t p = (sampleT[nInBatch - 1] - sampleT[0]) / (nInBatch - 1);
    period = (p > 0xFFFF) ? 0xFFFF : (uint16_t)p;        // only if the rate sits oddly low
  }

  uint8_t pkt[ESPNOW_MAX_PAYLOAD];
  size_t o = 0;

  PacketHeader h = { PKT_DATA, DEVICE_ID, dataSeq++, sampleT[0], 1 };
  memcpy(pkt + o, &h, sizeof(h)); o += sizeof(h);

  BlockHeader b = { GRP_FORCE, 1, DT_I24, nInBatch, period, 0 };
  memcpy(pkt + o, &b, sizeof(b)); o += sizeof(b);

  for (uint8_t i = 0; i < nInBatch; i++) {               // 24-bit little-endian
    uint32_t v = (uint32_t)sampleVal[i];
    pkt[o++] = v & 0xFF;
    pkt[o++] = (v >> 8) & 0xFF;
    pkt[o++] = (v >> 16) & 0xFF;
  }

  if (esp_now_send(hubMac, pkt, o) != ESP_OK) sendErrors++;
  nInBatch = 0;
}

void sendStatus() {
  if (!peerAdded) return;
  StatusPacket s = { PKT_STATUS, DEVICE_ID, statusSeq++, hubNow(),
                     measuredRate, readErrors, sendErrors, (uint8_t)synced, 255 };
  // No FIFO on this chip, so the overflow field carries failed reads, and the
  // rate field reports what the HX711 actually delivered in the last second.
  if (esp_now_send(hubMac, (uint8_t*)&s, sizeof(s)) != ESP_OK) sendErrors++;
}

// ===================== main =====================
void setup() {
  Serial.begin(115200);
  delay(500);                                 // let USB serial settle

  pinMode(SCK_PIN, OUTPUT);
  pinMode(DT_PIN, INPUT);                     // the HX711 drives it push-pull
  digitalWrite(SCK_PIN, LOW);
  resetHx711();

  Serial.printf("\nNode %d: HX711 on SCK %d / DT %d\n", DEVICE_ID, SCK_PIN, DT_PIN);

  // DT stays high until the first conversion lands; if it never falls the chip
  // is unpowered, miswired, or held in power-down.
  uint32_t start = millis();
  while (!hx711Ready() && millis() - start < 1000) delay(1);
  if (!hx711Ready()) {
    Serial.println("  HX711 not responding (DT never went low) - check wiring and power");
  } else {
    for (uint8_t i = 0; i < 3; i++) {
      while (!hx711Ready()) delay(1);
      int32_t v;
      if (readHx711(&v)) Serial.printf("  reading %d: %ld\n", i, (long)v);
    }
  }

  setupEspNow();
  Serial.println("Waiting for hub beacon...");
  lastSampleMs = millis();
}

void loop() {
  if (hubKnown && !peerAdded) addHubPeer();

  // The clock offset jumps when the first beacon lands, so a batch started
  // before that would carry a bogus timestamp: drop it.
  static bool wasSynced = false;
  if (synced != wasSynced) { wasSynced = synced; nInBatch = 0; }

  // Close the batch once it has stretched as far as one period field allows.
  if (nInBatch > 0 && (uint32_t)(hubNow() - sampleT[0]) >= MAX_SPAN_US) flushBatch();

  if (hx711Ready()) {
    int32_t v;
    uint32_t t = hubNow();
    if (readHx711(&v)) {
      sampleVal[nInBatch] = v;
      sampleT[nInBatch]   = t;
      nInBatch++;
      measuredRate++;
      if (nInBatch == BATCH) flushBatch();
    } else {
      readErrors++;
    }
  }

  if (millis() - lastStatusMs >= 1000) {
    lastStatusMs = millis();
    sendStatus();
    measuredRate = 0;
  }
}
