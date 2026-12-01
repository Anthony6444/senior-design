#pragma once
#include <stdint.h>

#define ESPNOW_CHANNEL     1     // node and hub must use the same Wi-Fi channel
#define ESPNOW_MAX_PAYLOAD 250

// Packet types (first byte of every packet)
enum : uint8_t {
  PKT_DATA   = 1,   // node -> hub: header + blocks of samples
  PKT_STATUS = 2,   // node -> hub: once per second
  PKT_SYNC   = 3,   // hub  -> all (broadcast): clock beacon
};

// Value types inside a block
enum : uint8_t { DT_I16 = 1, DT_I24 = 2, DT_I32 = 3, DT_F32 = 4 };

// Stream groups (one block per group per packet)
enum : uint8_t { GRP_ACCEL = 0, GRP_GYRO = 1, GRP_FORCE = 2 };

// All multi-byte fields are little-endian (native ESP32 order).
// All times are microseconds on the HUB's clock, truncated to 32 bits
// (wraps every ~71.6 min; the host unwraps).

struct __attribute__((packed)) PacketHeader {
  uint8_t  type;        // PKT_DATA
  uint8_t  device_id;
  uint16_t seq;         // increments per DATA packet; gaps = dropped packets
  uint32_t t_us;        // reference time for the packet
  uint8_t  n_blocks;
};

struct __attribute__((packed)) BlockHeader {
  uint8_t  group_id;    // GRP_*
  uint8_t  n_channels;
  uint8_t  dtype;       // DT_*
  uint8_t  n_samples;
  uint16_t period_us;   // spacing between samples in this block
  int16_t  t_offset_us; // first sample time = header.t_us + t_offset_us
  // followed by n_samples * n_channels values, interleaved (s0c0 s0c1 s0c2 s1c0 ...)
};

struct __attribute__((packed)) SyncBeacon {
  uint8_t  type;        // PKT_SYNC
  uint8_t  hub_id;
  uint16_t seq;
  uint32_t hub_us;      // hub clock at send time
};

struct __attribute__((packed)) StatusPacket {
  uint8_t  type;           // PKT_STATUS
  uint8_t  device_id;
  uint16_t seq;
  uint32_t t_us;
  uint16_t sample_rate_hz;
  uint16_t fifo_overflows; // sensor FIFO overruns since boot
  uint16_t send_errors;    // esp_now_send() failures since boot
  uint8_t  synced;         // 1 once a hub beacon has been received
  uint8_t  battery_pct;    // 255 = not measured
};
