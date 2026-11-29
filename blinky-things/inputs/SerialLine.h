#pragma once

#include <Arduino.h>
#include <stddef.h>

/**
 * SerialLine::write - one log line in ONE write() call: prefix, text, "\r\n".
 *
 * SerialOut (and NusLink's TX ring) keep each write() whole, so output from another
 * task can't land inside such a line, nor the line inside another task's. print() then
 * println() is two or three writes, and println(const char*) is two (the text, then
 * "\r\n"): a log from the config writer or crash-counter task could split a reply the
 * loop was printing (`json info`), or be split by it. Lines printed from a task other
 * than the loop go through here. A line longer than MAX ends in "..." (cut, never
 * silently).
 *
 * Firmware only (host builds' Arduino stand-in has no Print): include it where it is used,
 * not from SerialOut.h, which host builds see.
 */
namespace SerialLine {

static constexpr size_t MAX = 256;  // bytes, "\r\n" included; the longest log text is ~200

// Appends s to buf[n..], leaving room for "\r\n". False when s didn't fit.
inline bool append(char* buf, size_t& n, const char* s) {
    for (; *s; ++s) {
        if (n == MAX - 2) return false;
        buf[n++] = *s;
    }
    return true;
}

// F() strings can be passed as reinterpret_cast<const char*>: on both platforms they are
// plain pointers into mapped flash.
inline size_t write(Print& out, const char* prefix, const char* text) {
    char buf[MAX];
    size_t n = 0;
    const bool whole = append(buf, n, prefix) && append(buf, n, text);
    if (!whole) {
        n = MAX - 5;
        buf[n++] = '.';
        buf[n++] = '.';
        buf[n++] = '.';
    }
    buf[n++] = '\r';
    buf[n++] = '\n';
    return out.write(reinterpret_cast<const uint8_t*>(buf), n);
}

inline size_t write(Print& out, const char* text) { return write(out, "", text); }

}  // namespace SerialLine
