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
});
