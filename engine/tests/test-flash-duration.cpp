#include "../src/flash/flash-duration.h"

#include <cstdio>
#include <memory>

using flash::DurationMode;
using flash::DurationPolicy;

static int failures = 0;

static DurationPolicy parse(const std::string & json, const char * key) {
    std::unique_ptr<yyjson_doc, decltype(&yyjson_doc_free)> doc(
        yyjson_read(json.data(), json.size(), 0), yyjson_doc_free);
    if (!doc) throw std::logic_error("Invalid test JSON: " + json);
    DurationPolicy timing{};
    timing.mode = flash::parse_duration(yyjson_doc_get_root(doc.get()), key, timing.seconds);
    return timing;
}

static void check(const char * name, bool ok) {
    printf("%s: %s\n", name, ok ? "PASS" : "FAIL");
    if (!ok) ++failures;
}

static void reject(const std::string & json, const char * key) {
    try {
        parse(json, key);
    } catch (const std::runtime_error &) {
        check(json.c_str(), true);
        return;
    }
    check(json.c_str(), false);
}

int main() {
    for (const char * key : {"duration", "seconds"}) {
        printf("%s\n", key);
        const std::string field = std::string("\"") + key + "\":";
        const std::string start = "{" + field;
        const std::string target = R"(,"duration_mode":"target"})";
        const std::string limit = R"(,"duration_mode":"limit"})";
        auto timing = parse("{}", key);
        check("legacy auto", !timing.given() && timing.music_tokens() == 15000 &&
              timing.plan_seconds(10) == 30 && timing.plan_seconds(900) == 600);
        timing = parse(start + "120}", key);
        check("legacy 120", !flash::duration_mode_name(timing.mode) && timing.given() &&
              timing.plan_seconds(90) == 120 && timing.music_tokens() == 3000);
        timing = parse(start + "120" + target, key);
        check("target 120", timing.mode == DurationMode::Target && timing.given() &&
              timing.plan_seconds(90) == 120 && timing.music_tokens() == 3300);
        timing = parse(start + "120" + limit, key);
        check("limit 120", timing.mode == DurationMode::Limit && !timing.given() &&
              timing.plan_seconds(90) == 90 && timing.plan_seconds(150) == 120 &&
              timing.plan_seconds(10) == 30 && timing.music_tokens() == 3000);
        timing = parse(start + "12.35" + limit, key);
        check("short fractional limit", timing.plan_seconds(5) == 12.35 && timing.music_tokens() == 308);
        timing = parse(start + "12.35" + target, key);
        check("short fractional target", timing.plan_seconds(60) == 12.35 && timing.music_tokens() == 408);
        check("target maximum extension", parse(start + "300" + target, key).music_tokens() == 8000);
        for (const auto & suffix : {target, limit}) {
            timing = parse(start + "0.08" + suffix, key);
            check("minimum", timing.plan_seconds(60) == 0.08 && timing.music_tokens() == (suffix == target ? 102 : 2));
            timing = parse(start + "600" + suffix, key);
            check("maximum", timing.plan_seconds(700) == 600 && timing.music_tokens() == 15000);
            for (const char * bad : {"0", "0.079", "600.01", "null", "true", "\"120\"", "[]", "{}"}) {
                reject(start + bad + suffix, key);
            }
            reject(start + "120," + field + "120" + suffix, key);
            reject(start + R"(120,"duration_mode":"target")" + suffix, key);
        }
        reject(R"({"duration_mode":"target"})", key);
        for (const char * bad : {"null", "false", "1", "[]", "{}", "\"auto\"", "\"Target\"",
                                 R"("target\u0000x")", R"("limit\u0000")"}) {
            reject(start + R"(120,"duration_mode":)" + bad + "}", key);
        }
    }
    reject(R"({"seconds":120,"duration_mode":"target"})", "duration");
    reject(R"({"duration":120,"duration_mode":"limit"})", "seconds");
    reject(R"({"duration":0})", "duration");
    const auto zero = parse(R"({"seconds":0})", "seconds");
    check("legacy corpus zero", !zero.given() && zero.music_tokens() == 15000 && zero.plan_seconds(75) == 75);
    printf("%s\n", failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
}
