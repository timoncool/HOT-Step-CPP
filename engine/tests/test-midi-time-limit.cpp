#include "midi-time-limit.h"

#include <cstdio>

int main() {
    int failures = 0;
    auto check = [&](const char * name, bool passed) {
        std::printf("%s: %s\n", name, passed ? "PASS" : "FAIL");
        if (!passed) ++failures;
    };

    const MidiTimeLimit partial{ 24.0, 0.01 };
    const MidiTimeLimit full{ 25.0, 0.01 };
    check("24 s rejects padding, 25 s keeps final frame",
          !partial.can_start(24.01) && !partial.can_start(24.99) &&
          full.can_start(24.99) && !full.can_start(25.0));
    check("exact last onset", partial.can_start(23.99) && !partial.can_start(24.0));
    check("long note ending in padding", partial.end_time(3.5, 24.98) == 24.0);
    check("earlier note unchanged", partial.can_start(4.98) && partial.end_time(4.98, 6.11) == 6.11);
    check("writer minimum", partial.end_time(2.0, 1.99) == 2.01);
    check("drums", partial.end_time(23.99, 23.99) == 24.0 && !partial.can_start(23.991));

    const MidiTimeLimit boundary{ 5.0, 0.01 };
    const MidiTimeLimit one_frame{ 5.01, 0.01 };
    check("5 vs 5.01 s", !boundary.can_start(5.0) && one_frame.can_start(5.0) &&
          one_frame.end_time(5.0, 5.0) == 5.01 && !one_frame.can_start(5.01));
    const MidiTimeLimit short_tail{ 80159 / 16000.0, 0.01 };
    check("tail one sample short", !short_tail.can_start(5.0) && short_tail.can_start(4.99));
    check("subframe cutoff", short_tail.end_time(4.99, 5.01) == 5.0099375);
    const MidiTimeLimit rounded{ 0.06, 0.01 };
    check("floating point boundary", rounded.can_start(0.05) && rounded.end_time(0.05, 0.05) == 0.06);
    check("no start after end", !short_tail.can_start(5.01) && !partial.can_start(25.0));
    return failures == 0 ? 0 : 1;
}
