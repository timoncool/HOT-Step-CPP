#pragma once

#include <algorithm>
#include <cmath>

struct MidiTimeLimit {
    double duration;
    double min_note_duration;

    bool can_start(double onset) const {
        // Adding one frame can round one ULP above the sample-derived boundary.
        return onset >= 0.0 && onset + min_note_duration <= std::nextafter(duration, INFINITY);
    }

    double end_time(double onset, double requested) const {
        return std::min(duration, std::max(onset + min_note_duration, requested));
    }
};
