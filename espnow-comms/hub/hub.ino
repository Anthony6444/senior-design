// hub.ino — ESP-NOW base station, plugged into the Mac over USB
//
// - Broadcasts a sync beacon every BEACON_MS so nodes can find the hub and
//   timestamp their samples on the hub's clock
// - Receives node packets and forwards them over USB serial, either as
//   readable CSV (for testing) or as framed binary (for the app)

#include <Arduino.h>
#include <WiFi.h>
#include <esp_now.h>
#include <esp_wifi.h>
#include <esp_timer.h>
#include <esp_arduino_version.h>
#include "protocol.h"

// ---------- configuration ----------
#define HUB_ID      0
#define BEACON_MS   100
#define SERIAL_BAUD 921600   // ignored on boards with native USB (S3/C3), fine elsewhere
#define OUTPUT_CSV  1        // 1 = human-readable CSV, 0 = framed binary for the app

// Binary frame (OUTPUT_CSV 0), all little-endian:
//   0xAA 0x55 | len:u16 | payload[len] | crc16:u16 (CCITT-FALSE over payload)
//   payload = rx_us:u32 | rssi:i8 | src_mac[6] | raw ESP-NOW packet

// CSV lines (OUTPUT_CSV 1):
//   D,<device>,<group>,<t_us>,<v0>,<v1>,<v2>     one line per sample per block
//   S,<device>,<rate_hz>,<fifo_overflows>,<send_errors>,<synced>,<rssi>
//   L,<device>,<missing_packets>                 sequence gap detected
//   H,<rx_queue_drops>                           hub status, every 1 s

struct RxItem {
  uint32_t rx_us;
  int8_t   rssi;
  uint8_t  mac[6];
  uint8_t  len;
  uint8_t  data[ESPNOW_MAX_PAYLOAD];
};

static QueueHandle_t rxQueue;
static volatile uint32_t queueDrops = 0;
static const uint8_t BROADCAST[6] = { 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF };
static uint16_t beaconSeq = 0;
static uint32_t lastBeaconMs = 0, lastHubStatusMs = 0;

static bool     seenSeq[256] = {};
static uint16_t lastSeq[256];

// ===================== receive (runs in Wi-Fi task: copy and get out) =====================
void handleRx(const uint8_t* mac, int8_t rssi, const uint8_t* data, int len) {
  if (len <= 0 || len > ESPNOW_MAX_PAYLOAD) return;
  RxItem it;
  it.rx_us = (uint32_t)esp_timer_get_time();
  it.rssi  = rssi;
  memcpy(it.mac, mac, 6);
  it.len = (uint8_t)len;
  memcpy(it.data, data, len);
  if (xQueueSend(rxQueue, &it, 0) != pdTRUE) queueDrops++;
}

#if ESP_ARDUINO_VERSION_MAJOR >= 3
void onRecv(const esp_now_recv_info_t* info, const uint8_t* data, int len) {
  handleRx(info->src_addr, info->rx_ctrl ? info->rx_ctrl->rssi : 0, data, len);
}
#else
void onRecv(const uint8_t* mac, const uint8_t* data, int len) { handleRx(mac, 0, data, len); }
#endif

// ===================== output =====================
uint16_t crc16(const uint8_t* d, size_t n) {
  uint16_t crc = 0xFFFF;
  while (n--) {
    crc ^= (uint16_t)(*d++) << 8;
    for (int i = 0; i < 8; i++) crc = (crc & 0x8000) ? (crc << 1) ^ 0x1021 : crc << 1;
  }
  return crc;
}

void writeBinary(const RxItem& it) {
  uint8_t  payload[11 + ESPNOW_MAX_PAYLOAD];
  uint16_t n = 0;
  memcpy(payload + n, &it.rx_us, 4); n += 4;
  payload[n++] = (uint8_t)it.rssi;
  memcpy(payload + n, it.mac, 6);    n += 6;
  memcpy(payload + n, it.data, it.len); n += it.len;
  uint16_t crc = crc16(payload, n);
  const uint8_t hdr[4] = { 0xAA, 0x55, (uint8_t)(n & 0xFF), (uint8_t)(n >> 8) };
  Serial.write(hdr, 4);
  Serial.write(payload, n);
  Serial.write((uint8_t*)&crc, 2);
}

int32_t readValue(const uint8_t* p, uint8_t dtype) {
  switch (dtype) {
    case DT_I16: { int16_t v; memcpy(&v, p, 2); return v; }
    case DT_I24: { int32_t v = p[0] | (p[1] << 8) | (p[2] << 16); return (v << 8) >> 8; }
    case DT_I32: { int32_t v; memcpy(&v, p, 4); return v; }
    default:     return 0;
  }
}

uint8_t dtypeSize(uint8_t dtype) {
  return dtype == DT_I16 ? 2 : dtype == DT_I24 ? 3 : 4;
}

void writeCsv(const RxItem& it) {
  const uint8_t* d = it.data;
  if (d[0] == PKT_DATA && it.len >= sizeof(PacketHeader)) {
    PacketHeader h;
    memcpy(&h, d, sizeof(h));

    if (seenSeq[h.device_id]) {                         // dropped-packet check
      uint16_t gap = (uint16_t)(h.seq - lastSeq[h.device_id] - 1);
      if (gap && gap < 1000) Serial.printf("L,%u,%u\n", h.device_id, gap);
    }
    seenSeq[h.device_id] = true;
    lastSeq[h.device_id] = h.seq;

    size_t o = sizeof(h);
    for (uint8_t b = 0; b < h.n_blocks; b++) {
      if (o + sizeof(BlockHeader) > it.len) return;
      BlockHeader bh;
      memcpy(&bh, d + o, sizeof(bh));
      o += sizeof(bh);
      uint8_t sz = dtypeSize(bh.dtype);
      if (o + (size_t)bh.n_samples * bh.n_channels * sz > it.len) return;

      for (uint8_t s = 0; s < bh.n_samples; s++) {
        uint32_t t = h.t_us + bh.t_offset_us + (uint32_t)s * bh.period_us;
        Serial.printf("D,%u,%u,%lu", h.device_id, bh.group_id, (unsigned long)t);
        for (uint8_t c = 0; c < bh.n_channels; c++) {
          Serial.printf(",%ld", (long)readValue(d + o, bh.dtype));
          o += sz;
        }
        Serial.write('\n');
      }
    }
  } else if (d[0] == PKT_STATUS && it.len >= sizeof(StatusPacket)) {
    StatusPacket s;
    memcpy(&s, d, sizeof(s));
    Serial.printf("S,%u,%u,%u,%u,%u,%d\n", s.device_id, s.sample_rate_hz,
                  s.fifo_overflows, s.send_errors, s.synced, it.rssi);
  }
}

// ===================== main =====================
void setup() {
  Serial.begin(SERIAL_BAUD);
  rxQueue = xQueueCreate(64, sizeof(RxItem));

  WiFi.mode(WIFI_STA);
  WiFi.disconnect();
  esp_wifi_set_ps(WIFI_PS_NONE);              // keep the radio awake: no missed packets
  esp_wifi_set_promiscuous(true);
  esp_wifi_set_channel(ESPNOW_CHANNEL, WIFI_SECOND_CHAN_NONE);
  esp_wifi_set_promiscuous(false);

  if (esp_now_init() != ESP_OK) {
    Serial.println("ESP-NOW init failed");
    while (true) delay(1000);
  }
  esp_now_register_recv_cb(onRecv);

  esp_now_peer_info_t p = {};
  memcpy(p.peer_addr, BROADCAST, 6);
  p.channel = ESPNOW_CHANNEL;
  p.ifidx   = WIFI_IF_STA;
  p.encrypt = false;
  esp_now_add_peer(&p);

#if OUTPUT_CSV
  Serial.printf("# hub %d ready on channel %d, MAC %s\n", HUB_ID, ESPNOW_CHANNEL, WiFi.macAddress().c_str());
#endif
}

void loop() {
  uint32_t ms = millis();

  if (ms - lastBeaconMs >= BEACON_MS) {
    lastBeaconMs = ms;
    SyncBeacon b = { PKT_SYNC, HUB_ID, beaconSeq++, (uint32_t)esp_timer_get_time() };
    esp_now_send(BROADCAST, (uint8_t*)&b, sizeof(b));
  }

  RxItem it;
  while (xQueueReceive(rxQueue, &it, 0) == pdTRUE) {
#if OUTPUT_CSV
    writeCsv(it);
#else
    writeBinary(it);
#endif
  }

#if OUTPUT_CSV
  if (ms - lastHubStatusMs >= 1000) {
    lastHubStatusMs = ms;
    Serial.printf("H,%lu\n", (unsigned long)queueDrops);
  }
#endif
}
