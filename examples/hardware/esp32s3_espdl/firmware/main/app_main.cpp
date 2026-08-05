#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include "dl_model_base.hpp"
#include "driver/temperature_sensor.h"
#include "driver/usb_serial_jtag.h"
#include "driver/usb_serial_jtag_vfs.h"
#include "esp_err.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

// Stable symbol from target_add_aligned_binary_data(.../model.espdl).
extern const uint8_t model_espdl_start[] asm("_binary_model_espdl_start");

namespace {

constexpr uint8_t kMagic[] = {'E', 'D', 'L', '1'};
constexpr int kWidth = ESPDL_MODEL_WIDTH;
constexpr int kHeight = ESPDL_MODEL_HEIGHT;
constexpr int kChannels = 3;
constexpr size_t kPayloadBytes = static_cast<size_t>(kWidth) * static_cast<size_t>(kHeight) * kChannels;

#ifndef ESPDL_MODEL_SHA256
#error "ESPDL_MODEL_SHA256 compile definition is required"
#endif

dl::Model *g_model = nullptr;
dl::TensorBase *g_input = nullptr;
dl::TensorBase *g_output = nullptr;
temperature_sensor_handle_t g_temperature_sensor = nullptr;

uint32_t decode_u32_le(const uint8_t *bytes)
{
    return static_cast<uint32_t>(bytes[0]) | (static_cast<uint32_t>(bytes[1]) << 8) |
           (static_cast<uint32_t>(bytes[2]) << 16) | (static_cast<uint32_t>(bytes[3]) << 24);
}

uint32_t fnv1a(const uint8_t *data, size_t length)
{
    uint32_t hash = 2166136261u;
    for (size_t index = 0; index < length; ++index) {
        hash ^= data[index];
        hash *= 16777619u;
    }
    return hash;
}

bool read_exact(uint8_t *destination, size_t length)
{
    size_t received = 0;
    while (received < length) {
        const int count = usb_serial_jtag_read_bytes(
            destination + received, length - received, pdMS_TO_TICKS(2000));
        if (count <= 0) {
            return false;
        }
        received += static_cast<size_t>(count);
    }
    return true;
}

bool read_magic()
{
    size_t matched = 0;
    while (true) {
        uint8_t value = 0;
        const int count = usb_serial_jtag_read_bytes(&value, 1, pdMS_TO_TICKS(2000));
        if (count <= 0) {
            return false;
        }
        if (value == kMagic[matched]) {
            if (++matched == sizeof(kMagic)) {
                return true;
            }
        } else {
            matched = value == kMagic[0] ? 1 : 0;
        }
    }
}

void write_all(const char *data, size_t length)
{
    size_t written = 0;
    while (written < length) {
        const int count =
            usb_serial_jtag_write_bytes(data + written, length - written, pdMS_TO_TICKS(2000));
        if (count <= 0) {
            continue;
        }
        written += static_cast<size_t>(count);
    }
    usb_serial_jtag_wait_tx_done(pdMS_TO_TICKS(2000));
}

void write_line(const char *line)
{
    write_all(line, strlen(line));
}

esp_err_t initialize_model()
{
    g_model = new dl::Model(reinterpret_cast<const char *>(model_espdl_start),
                            fbs::MODEL_LOCATION_IN_FLASH_RODATA);
    if (g_model == nullptr || g_model->get_inputs().empty() || g_model->get_outputs().empty()) {
        return ESP_ERR_NO_MEM;
    }
    g_input = g_model->get_inputs().begin()->second;
    g_output = g_model->get_outputs().begin()->second;
    if (g_input == nullptr || g_output == nullptr) {
        return ESP_ERR_INVALID_STATE;
    }
    if (g_input->get_size() != static_cast<int>(kPayloadBytes)) {
        return ESP_ERR_INVALID_SIZE;
    }
    // Scalar classifier contract: exactly one output element.
    if (g_output->get_size() != 1) {
        return ESP_ERR_INVALID_SIZE;
    }
    if (g_input->get_dtype() != g_output->get_dtype()) {
        return ESP_ERR_NOT_SUPPORTED;
    }
    if (g_input->get_dtype() != dl::DATA_TYPE_INT8 && g_input->get_dtype() != dl::DATA_TYPE_INT16) {
        return ESP_ERR_NOT_SUPPORTED;
    }
    return ESP_OK;
}

template <typename QuantType>
void quantize_rgb888_as(const uint8_t *rgb)
{
    constexpr float means[kChannels] = {0.485f, 0.456f, 0.406f};
    constexpr float standard_deviations[kChannels] = {0.229f, 0.224f, 0.225f};
    QuantType lookup[kChannels][256];
    const float inverse_scale = DL_RESCALE(g_input->exponent);
    for (int channel = 0; channel < kChannels; ++channel) {
        for (int value = 0; value < 256; ++value) {
            const float normalized =
                (static_cast<float>(value) / 255.0f - means[channel]) / standard_deviations[channel];
            lookup[channel][value] = dl::quantize<QuantType>(normalized, inverse_scale);
        }
    }

    auto *destination = static_cast<QuantType *>(g_input->data);
    for (size_t index = 0; index < kPayloadBytes; ++index) {
        destination[index] = lookup[index % kChannels][rgb[index]];
    }
}

void quantize_rgb888(const uint8_t *rgb)
{
    if (g_input->get_dtype() == dl::DATA_TYPE_INT16) {
        quantize_rgb888_as<int16_t>(rgb);
    } else {
        quantize_rgb888_as<int8_t>(rgb);
    }
}

bool read_temperature_c(float *out_celsius)
{
    if (g_temperature_sensor == nullptr || out_celsius == nullptr) {
        return false;
    }
    float value = 0.0f;
    if (temperature_sensor_get_celsius(g_temperature_sensor, &value) != ESP_OK) {
        return false;
    }
    if (!std::isfinite(value)) {
        return false;
    }
    *out_celsius = value;
    return true;
}

void respond(uint32_t index, uint32_t input_hash, int64_t inference_us)
{
    const float scale = DL_SCALE(g_output->exponent);
    const int raw = g_output->get_dtype() == dl::DATA_TYPE_INT16
                        ? static_cast<int>(*static_cast<int16_t *>(g_output->data))
                        : static_cast<int>(*static_cast<int8_t *>(g_output->data));
    const float logit = static_cast<float>(raw) * scale;

    float temperature_c = 0.0f;
    const bool has_temperature = read_temperature_c(&temperature_c);

    const size_t internal_free = heap_caps_get_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    const size_t internal_min_free =
        heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    const size_t spiram_free = heap_caps_get_free_size(MALLOC_CAP_SPIRAM);
    const size_t spiram_min_free = heap_caps_get_minimum_free_size(MALLOC_CAP_SPIRAM);

    char temperature_json[32];
    if (has_temperature) {
        snprintf(temperature_json, sizeof(temperature_json), "%.2f", temperature_c);
    } else {
        snprintf(temperature_json, sizeof(temperature_json), "null");
    }

    char response[640];
    const int response_length = snprintf(
             response, sizeof(response),
             "EDL1_RESULT {\"index\":%lu,\"input_hash\":%lu,\"request_index\":%lu,"
             "\"input_checksum\":%lu,\"input_exponent\":%d,\"output_exponent\":%d,"
             "\"dtype\":\"%s\",\"inference_us\":%lld,\"raw\":%d,\"logit\":%.9g,"
             "\"temperature_c\":%s,\"internal_free_bytes\":%zu,"
             "\"internal_min_free_bytes\":%zu,\"spiram_free_bytes\":%zu,"
             "\"spiram_min_free_bytes\":%zu}\n",
             static_cast<unsigned long>(index),
             static_cast<unsigned long>(input_hash),
             static_cast<unsigned long>(index),
             static_cast<unsigned long>(input_hash),
             static_cast<int>(g_input->exponent),
             static_cast<int>(g_output->exponent),
             dl::dtype_to_string(g_input->get_dtype()),
             static_cast<long long>(inference_us),
             raw,
             logit,
             temperature_json,
             internal_free,
             internal_min_free,
             spiram_free,
             spiram_min_free);
    if (response_length < 0 || static_cast<size_t>(response_length) >= sizeof(response)) {
        write_line("EDL1_ERROR {\"error\":\"response_overflow\"}\n");
        return;
    }
    write_all(response, static_cast<size_t>(response_length));
}

void fail_boot(const char *error_code)
{
    char line[192];
    snprintf(line, sizeof(line), "EDL1_ERROR {\"error\":\"%s\"}\n", error_code);
    write_line(line);
}

}  // namespace

extern "C" void app_main(void)
{
    usb_serial_jtag_driver_config_t config = {};
    config.tx_buffer_size = 2048;
    config.rx_buffer_size = 8192;
    ESP_ERROR_CHECK(usb_serial_jtag_driver_install(&config));
    usb_serial_jtag_vfs_use_driver();
    esp_log_level_set("*", ESP_LOG_NONE);

    const esp_err_t model_status = initialize_model();
    if (model_status != ESP_OK) {
        if (model_status == ESP_ERR_INVALID_SIZE) {
            fail_boot("unsupported_tensor_shape");
        } else if (model_status == ESP_ERR_NOT_SUPPORTED) {
            fail_boot("unsupported_tensor_dtype");
        } else {
            fail_boot("model_load_failed");
        }
        abort();
    }

    temperature_sensor_config_t temperature_config = TEMPERATURE_SENSOR_CONFIG_DEFAULT(10, 50);
    if (temperature_sensor_install(&temperature_config, &g_temperature_sensor) == ESP_OK) {
        if (temperature_sensor_enable(g_temperature_sensor) != ESP_OK) {
            temperature_sensor_uninstall(g_temperature_sensor);
            g_temperature_sensor = nullptr;
        }
    }

    auto *payload = static_cast<uint8_t *>(heap_caps_malloc(kPayloadBytes, MALLOC_CAP_SPIRAM));
    if (payload == nullptr) {
        payload = static_cast<uint8_t *>(heap_caps_malloc(kPayloadBytes, MALLOC_CAP_DEFAULT));
    }
    if (payload == nullptr) {
        fail_boot("payload_allocation_failed");
        abort();
    }

    while (true) {
        char ready[320];
        const int ready_length = snprintf(
                  ready, sizeof(ready),
                  "EDL1_READY {\"payload_bytes\":%zu,\"width\":%d,\"height\":%d,"
                  "\"channels\":3,\"dtype\":\"%s\",\"model_sha256\":\"%s\"}\n",
                 kPayloadBytes,
                 kWidth,
                 kHeight,
                  dl::dtype_to_string(g_input->get_dtype()),
                  ESPDL_MODEL_SHA256);
        if (ready_length < 0 || static_cast<size_t>(ready_length) >= sizeof(ready)) {
            fail_boot("ready_response_overflow");
            abort();
        }
        write_all(ready, static_cast<size_t>(ready_length));

        if (!read_magic()) {
            continue;
        }

        uint8_t header[8];
        if (!read_exact(header, sizeof(header)) || !read_exact(payload, kPayloadBytes)) {
            write_line("EDL1_ERROR {\"error\":\"incomplete_frame\"}\n");
            continue;
        }

        const uint32_t index = decode_u32_le(header);
        const uint32_t expected_hash = decode_u32_le(header + 4);
        const uint32_t actual_hash = fnv1a(payload, kPayloadBytes);
        if (actual_hash != expected_hash) {
            char error[192];
            snprintf(error,
                     sizeof(error),
                     "EDL1_ERROR {\"index\":%lu,\"error\":\"checksum_mismatch\","
                     "\"expected\":%lu,\"actual\":%lu}\n",
                     static_cast<unsigned long>(index),
                     static_cast<unsigned long>(expected_hash),
                     static_cast<unsigned long>(actual_hash));
            write_line(error);
            continue;
        }

        quantize_rgb888(payload);
        const int64_t started = esp_timer_get_time();
        g_model->run();
        const int64_t inference_us = esp_timer_get_time() - started;
        respond(index, actual_hash, inference_us);
    }
}
