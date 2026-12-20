#pragma once

#include <yyjson.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <string_view>

namespace flash {

enum class DurationMode { Legacy, Target, Limit };

static const char * duration_mode_name(DurationMode mode) {
    if (mode == DurationMode::Target) return "target";
    if (mode == DurationMode::Limit) return "limit";
    return nullptr;
}

static DurationMode parse_duration(yyjson_val * root, std::string_view key, double & seconds) {
    yyjson_val * mode = nullptr;
    yyjson_val * number = nullptr;
    size_t index, count;
    yyjson_val * name, * value;
    bool duplicate_number = false;
    yyjson_obj_foreach(root, index, count, name, value) {
        const std::string_view field(yyjson_get_str(name), yyjson_get_len(name));
        if (field == "duration_mode") {
            if (mode) throw std::runtime_error("Duplicate Flash duration_mode");
            mode = value;
        } else if (field == key) {
            if (number) duplicate_number = true;
            else number = value;
        }
    }
    seconds = yyjson_get_num(number);
    if (!mode && (!number || key == "seconds")) return DurationMode::Legacy;
    if (mode && duplicate_number) throw std::runtime_error("Duplicate Flash " + std::string(key));
    if (!yyjson_is_num(number) || !std::isfinite(seconds) || seconds < 0.08 || seconds > 600) {
        throw std::runtime_error("Flash " + std::string(key) + " must be between 0.08 and 600 seconds");
    }
    if (!mode) return DurationMode::Legacy;
    if (yyjson_is_str(mode)) {
        const std::string_view text(yyjson_get_str(mode), yyjson_get_len(mode));
        if (text == "target") return DurationMode::Target;
        if (text == "limit") return DurationMode::Limit;
    }
    throw std::runtime_error("Flash duration_mode must be target or limit");
}

struct DurationPolicy {
    double seconds;
    DurationMode mode;

    bool given() const {
        return seconds != 0 && mode != DurationMode::Limit;
    }

    double plan_seconds(double automatic) const {
        if (given()) return seconds;
        const double planned = std::clamp(automatic, 30.0, 600.0);
        return mode == DurationMode::Limit ? std::min(seconds, planned) : planned;
    }

    int music_tokens() const {
        double ceiling = seconds == 0 ? 600.0 : seconds;
        if (mode == DurationMode::Target) {
            ceiling = std::min(600.0, seconds + std::clamp(seconds * 0.1, 4.0, 20.0));
        }
        return (int) std::floor(ceiling * 25);
    }
};

}  // namespace flash
