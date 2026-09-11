// Parity tests for the shortest-round-trip JSON float renderer
// (src/json_float.ts). Every expectation is pinned against nlohmann::json
// 3.12.0 dump() output for the same double (ground truth captured from a
// scratch C++ program including <nlohmann/json.hpp>): whole-number doubles
// keep ".0", -0.0 keeps its sign, and exponents render without zero-padding.

import { describe, expect, test } from "bun:test";

import { formatJsonFloat } from "../src/json_float.ts";

describe("formatJsonFloat", () => {
    test.each([
        [0, "0.0"],
        [1, "1.0"],
        [-1, "-1.0"],
        [0.5, "0.5"],
        [2.5, "2.5"],
        [100, "100.0"],
        [123456789, "123456789.0"],
        [0.1, "0.1"],
        [-0.1, "-0.1"],
        [0.30000000000000004, "0.30000000000000004"],
        [123.456, "123.456"],
        [1.23456789012345, "1.23456789012345"],
        [3.14159265358979, "3.14159265358979"],
    ])("formatJsonFloat(%p)", (value: number, expected: string) => {
        expect(formatJsonFloat(value)).toBe(expected);
    });

    test("signed zero keeps its sign", () => {
        expect(formatJsonFloat(-0)).toBe("-0.0");
    });

    test.each([
        [1e-7, "1e-07"],
        [1.5e-5, "1.5e-05"],
        [1e21, "1e+21"],
        [1e22, "1e+22"],
        [1e100, "1e+100"],
        [5e-324, "5e-324"],
    ])("formatJsonFloat(%p) uses unpadded exponents", (value: number, expected: string) => {
        expect(formatJsonFloat(value)).toBe(expected);
    });

    // The fixed/scientific band is nlohmann's, not JS's: fixed notation runs
    // over -4 < n <= 15 (|v| in [1e-4, 1e15) once rounded), and only there do
    // whole numbers get the ".0" suffix. Both edges are pinned with their
    // neighbours because "String(v)" switches band at different magnitudes.
    test.each([
        [1e-8, "1e-08"],
        [1e-7, "1e-07"],
        [1e-6, "1e-06"],
        [1e-5, "1e-05"],
        [1e-4, "0.0001"],
        [0.0001 - Number.EPSILON * 1e-4, "9.999999999999998e-05"],
        [1e-3, "0.001"],
        [0.1, "0.1"],
        [1000, "1000.0"],
        [1000000, "1000000.0"],
        [1e12, "1000000000000.0"],
        [1e14, "100000000000000.0"],
        [999999999999999.9, "999999999999999.9"],
        [1e15, "1e+15"],
        [1e16, "1e+16"],
    ])("band edge formatJsonFloat(%p)", (value: number, expected: string) => {
        expect(formatJsonFloat(value)).toBe(expected);
    });

    // Tie cases where JS's shortest-round-trip (String) and the nlohmann
    // Grisu2 port disagree. This is exactly why a cached or String()-based
    // fast path cannot be substituted here: the byte parity contract wins over
    // speed (see apps/server/README.md on the full-vector dump cost). The
    // inputs are decimal TEXT parsed to the nearest double — the same value a
    // C++ source literal would carry.
    test.each([
        ["13451938827832.938", "13451938827832.937"],
        ["143725348955966.12", "143725348955966.13"],
        ["1717813.8121592537", "1717813.8121592538"],
        ["0.0490608736872673", "0.049060873687267303"],
        ["-0.0712815374135971", "-0.07128153741359711"],
    ])("tie-break parity formatJsonFloat(%s)", (literal: string, expected: string) => {
        expect(formatJsonFloat(Number.parseFloat(literal))).toBe(expected);
        // Guard the point of the test: JS's own renderer differs here.
        expect(String(Number.parseFloat(literal))).not.toBe(expected);
    });

    // A wider slice of the real data, so a regression in the digit-generation
    // loop or the cached-power lookup cannot hide behind five hand-picked ties.
    // Provenance: the expectations are nlohmann/json 3.12.0 dump() output from a
    // scratch C++ program given the raw float64 values (no text round-trip); the
    // literals are JS's own shortest-round-trip text for those same doubles.
    // Selection criterion: every row is a value where a String(v)-based
    // implementation renders a DIFFERENT string — so no row can pass under the
    // naive fast path this formatter exists to avoid. They are real values
    // (loss / fidelity_norm / faithfulness / float32 vector payloads) drawn from
    // bench-out stores, one exponent bucket at a time across 11 buckets, and the
    // three disagreement shapes are all present: a different last digit, a
    // port-longer rendering, and unpadded-vs-padded exponents (e-09 vs e-9).
    test.each([
        ["-9.111118386007463e-35", "-9.111118386007462e-35"],
        ["-3.3229440015700757e-33", "-3.3229440015700756e-33"],
        ["7.575437166451593e-9", "7.575437166451593e-09"],
        ["6.2890350704947195e-9", "6.2890350704947195e-09"],
        ["9.255007427100281e-9", "9.255007427100281e-09"],
        ["-1.806518312719163e-8", "-1.806518312719163e-08"],
        ["-3.465344633468703e-8", "-3.465344633468703e-08"],
        ["-2.832315892931092e-8", "-2.832315892931092e-08"],
        ["-6.249174475669861e-7", "-6.249174475669861e-07"],
        ["8.476865787088173e-7", "8.476865787088173e-07"],
        ["-8.423812687397003e-7", "-8.423812687397003e-07"],
        ["0.000006889808901178185", "6.889808901178185e-06"],
        ["-0.000007897074283391703", "-7.897074283391703e-06"],
        ["0.0000037156103189772693", "3.7156103189772693e-06"],
        ["0.000045742825022898614", "4.5742825022898614e-05"],
        ["-0.00001392581998516107", "-1.392581998516107e-05"],
        ["-0.00009902069723466411", "-9.902069723466411e-05"],
        ["0.0007066726684570312", "0.0007066726684570313"],
        ["0.0006647109985351562", "0.0006647109985351563"],
        ["0.001275323797017336", "0.0012753237970173359"],
        ["0.004386621061712503", "0.0043866210617125034"],
        ["-0.005828374065458775", "-0.0058283740654587746"],
        ["0.0835646539926529", "0.08356465399265289"],
        ["0.0702744573354721", "0.07027445733547211"],
        ["0.0988692194223404", "0.09886921942234039"],
        ["-0.1104201227426529", "-0.11042012274265289"],
        ["0.1137620061635971", "0.11376200616359711"],
        ["0.1485750377178192", "0.14857503771781921"],
    ])("real-value nlohmann parity formatJsonFloat(%s)", (literal: string, expected: string) => {
        expect(formatJsonFloat(Number.parseFloat(literal))).toBe(expected);
        // By construction every row is one the String(v) fast path would get
        // wrong — that is what makes the corpus worth its lines.
        expect(String(Number.parseFloat(literal))).not.toBe(expected);
    });
});
