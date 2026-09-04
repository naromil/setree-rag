// Exact port of nlohmann/json 3.12.0 Grisu2 (detail/conversions/to_chars.hpp)
// with double-precision boundaries, so --json floats render byte-identical to
// the C++ setr-inspect output. JS shortest-round-trip differs in three ways:
// occasional extra digits, exponent padded to two digits (e-08), and the
// fixed/scientific threshold (-4, 15]. All 64-bit arithmetic is masked to
// match C++ unsigned wrap by construction.

const MASK64 = (1n << 64n) - 1n;
const MASK32 = (1n << 32n) - 1n;

interface Diyfp {
    f: bigint;
    e: number;
}

function diySub(x: Diyfp, y: Diyfp): Diyfp {
    return { f: (x.f - y.f) & MASK64, e: x.e };
}

function diyMul(x: Diyfp, y: Diyfp): Diyfp {
    const uLo = x.f & MASK32;
    const uHi = x.f >> 32n;
    const vLo = y.f & MASK32;
    const vHi = y.f >> 32n;
    const p0 = uLo * vLo;
    const p1 = uLo * vHi;
    const p2 = uHi * vLo;
    const p3 = uHi * vHi;
    let q = ((p0 >> 32n) + (p1 & MASK32) + (p2 & MASK32)) & MASK64;
    q = (q + (1n << 31n)) & MASK64;
    const h = (p3 + (p2 >> 32n) + (p1 >> 32n) + (q >> 32n)) & MASK64;
    return { f: h, e: x.e + y.e + 64 };
}

function diyNormalize(x: Diyfp): Diyfp {
    let f = x.f;
    let e = x.e;
    while ((f >> 63n) === 0n) {
        f = (f << 1n) & MASK64;
        e--;
    }
    return { f, e };
}

function diyNormalizeTo(x: Diyfp, targetExponent: number): Diyfp {
    return { f: (x.f << BigInt(x.e - targetExponent)) & MASK64, e: targetExponent };
}

interface Boundaries {
    w: Diyfp;
    minus: Diyfp;
    plus: Diyfp;
}

const doubleBits = new DataView(new ArrayBuffer(8));

function computeBoundaries(value: number): Boundaries {
    doubleBits.setFloat64(0, value, true);
    const bits =
        (BigInt(doubleBits.getUint32(4, true)) << 32n) | BigInt(doubleBits.getUint32(0, true));
    const e = Number(bits >> 52n);
    const f = bits & ((1n << 52n) - 1n);
    const denormal = e === 0;
    const vf = denormal ? f : f + (1n << 52n);
    const ve = denormal ? -1074 : e - 1075;
    const lowerCloser = f === 0n && e > 1;
    const mPlus: Diyfp = { f: (2n * vf + 1n) & MASK64, e: ve - 1 };
    const mMinus: Diyfp = lowerCloser
        ? { f: (4n * vf - 1n) & MASK64, e: ve - 2 }
        : { f: (2n * vf - 1n) & MASK64, e: ve - 1 };
    const wPlus = diyNormalize(mPlus);
    return { w: diyNormalize({ f: vf, e: ve }), minus: diyNormalizeTo(mMinus, wPlus.e), plus: wPlus };
}

const kCachedPowers: [bigint, number, number][] = [
    [0xab70fe17c79ac6can, -1060, -300],
    [0xff77b1fcbebcdc4fn, -1034, -292],
    [0xbe5691ef416bd60cn, -1007, -284],
    [0x8dd01fad907ffc3cn, -980, -276],
    [0xd3515c2831559a83n, -954, -268],
    [0x9d71ac8fada6c9b5n, -927, -260],
    [0xea9c227723ee8bcbn, -901, -252],
    [0xaecc49914078536dn, -874, -244],
    [0x823c12795db6ce57n, -847, -236],
    [0xc21094364dfb5637n, -821, -228],
    [0x9096ea6f3848984fn, -794, -220],
    [0xd77485cb25823ac7n, -768, -212],
    [0xa086cfcd97bf97f4n, -741, -204],
    [0xef340a98172aace5n, -715, -196],
    [0xb23867fb2a35b28en, -688, -188],
    [0x84c8d4dfd2c63f3bn, -661, -180],
    [0xc5dd44271ad3cdban, -635, -172],
    [0x936b9fcebb25c996n, -608, -164],
    [0xdbac6c247d62a584n, -582, -156],
    [0xa3ab66580d5fdaf6n, -555, -148],
    [0xf3e2f893dec3f126n, -529, -140],
    [0xb5b5ada8aaff80b8n, -502, -132],
    [0x87625f056c7c4a8bn, -475, -124],
    [0xc9bcff6034c13053n, -449, -116],
    [0x964e858c91ba2655n, -422, -108],
    [0xdff9772470297ebdn, -396, -100],
    [0xa6dfbd9fb8e5b88fn, -369, -92],
    [0xf8a95fcf88747d94n, -343, -84],
    [0xb94470938fa89bcfn, -316, -76],
    [0x8a08f0f8bf0f156bn, -289, -68],
    [0xcdb02555653131b6n, -263, -60],
    [0x993fe2c6d07b7facn, -236, -52],
    [0xe45c10c42a2b3b06n, -210, -44],
    [0xaa242499697392d3n, -183, -36],
    [0xfd87b5f28300ca0en, -157, -28],
    [0xbce5086492111aebn, -130, -20],
    [0x8cbccc096f5088ccn, -103, -12],
    [0xd1b71758e219652cn, -77, -4],
    [0x9c40000000000000n, -50, 4],
    [0xe8d4a51000000000n, -24, 12],
    [0xad78ebc5ac620000n, 3, 20],
    [0x813f3978f8940984n, 30, 28],
    [0xc097ce7bc90715b3n, 56, 36],
    [0x8f7e32ce7bea5c70n, 83, 44],
    [0xd5d238a4abe98068n, 109, 52],
    [0x9f4f2726179a2245n, 136, 60],
    [0xed63a231d4c4fb27n, 162, 68],
    [0xb0de65388cc8ada8n, 189, 76],
    [0x83c7088e1aab65dbn, 216, 84],
    [0xc45d1df942711d9an, 242, 92],
    [0x924d692ca61be758n, 269, 100],
    [0xda01ee641a708dean, 295, 108],
    [0xa26da3999aef774an, 322, 116],
    [0xf209787bb47d6b85n, 348, 124],
    [0xb454e4a179dd1877n, 375, 132],
    [0x865b86925b9bc5c2n, 402, 140],
    [0xc83553c5c8965d3dn, 428, 148],
    [0x952ab45cfa97a0b3n, 455, 156],
    [0xde469fbd99a05fe3n, 481, 164],
    [0xa59bc234db398c25n, 508, 172],
    [0xf6c69a72a3989f5cn, 534, 180],
    [0xb7dcbf5354e9becen, 561, 188],
    [0x88fcf317f22241e2n, 588, 196],
    [0xcc20ce9bd35c78a5n, 614, 204],
    [0x98165af37b2153dfn, 641, 212],
    [0xe2a0b5dc971f303an, 667, 220],
    [0xa8d9d1535ce3b396n, 694, 228],
    [0xfb9b7cd9a4a7443cn, 720, 236],
    [0xbb764c4ca7a44410n, 747, 244],
    [0x8bab8eefb6409c1an, 774, 252],
    [0xd01fef10a657842cn, 800, 260],
    [0x9b10a4e5e9913129n, 827, 268],
    [0xe7109bfba19c0c9dn, 853, 276],
    [0xac2820d9623bf429n, 880, 284],
    [0x80444b5e7aa7cf85n, 907, 292],
    [0xbf21e44003acdd2dn, 933, 300],
    [0x8e679c2f5e44ff8fn, 960, 308],
    [0xd433179d9c8cb841n, 986, 316],
    [0x9e19db92b4e31ba9n, 1013, 324],
];

function cachedPowerForBinaryExponent(e: number): [bigint, number, number] {
    const f = -60 - e - 1;
    const k = Math.trunc((f * 78913) / (1 << 18)) + (f > 0 ? 1 : 0);
    const index = Math.floor((300 + k + 7) / 8);
    return kCachedPowers[index]!;
}

function findLargestPow10(n: number): [number, number] {
    if (n >= 1000000000) return [10, 1000000000];
    if (n >= 100000000) return [9, 100000000];
    if (n >= 10000000) return [8, 10000000];
    if (n >= 1000000) return [7, 1000000];
    if (n >= 100000) return [6, 100000];
    if (n >= 10000) return [5, 10000];
    if (n >= 1000) return [4, 1000];
    if (n >= 100) return [3, 100];
    if (n >= 10) return [2, 10];
    return [1, 1];
}

function grisu2Round(
    digits: number[],
    dist: bigint,
    delta: bigint,
    rest: bigint,
    tenK: bigint,
): void {
    let r = rest;
    while (
        r < dist &&
        delta - r >= tenK &&
        (r + tenK < dist || dist - r > r + tenK - dist)
    ) {
        digits[digits.length - 1]!--;
        r += tenK;
    }
}

function grisu2DigitGen(
    digits: number[],
    mMinus: Diyfp,
    w: Diyfp,
    mPlus: Diyfp,
): number {
    let delta = diySub(mPlus, mMinus).f;
    let dist = diySub(mPlus, w).f;
    const shift = BigInt(-mPlus.e);
    const oneF = 1n << shift;

    let p1 = Number(mPlus.f >> shift);
    let p2 = mPlus.f & (oneF - 1n);

    let pow10: number;
    let n: number;
    [n, pow10] = findLargestPow10(p1);
    let decimalExponent = 0;
    while (n > 0) {
        const d = Math.floor(p1 / pow10);
        const r = p1 % pow10;
        digits.push(d);
        p1 = r;
        n--;
        const rest = BigInt(p1) * oneF + p2;
        if (rest <= delta) {
            decimalExponent += n;
            grisu2Round(digits, dist, delta, rest, BigInt(pow10) * oneF);
            return decimalExponent;
        }
        pow10 = Math.floor(pow10 / 10);
    }

    let m = 0;
    for (;;) {
        p2 *= 10n;
        const d = Number(p2 >> shift);
        const r = p2 & (oneF - 1n);
        digits.push(d);
        p2 = r;
        m++;
        delta = (delta * 10n) & MASK64;
        dist = (dist * 10n) & MASK64;
        if (p2 <= delta) {
            break;
        }
    }

    decimalExponent -= m;
    grisu2Round(digits, dist, delta, p2, oneF);
    return decimalExponent;
}

function appendExponent(e: number): string {
    let out = e < 0 ? "-" : "+";
    let k = e < 0 ? -e : e;
    let text = "";
    if (k < 10) {
        text = "0" + String(k);
    } else {
        while (k > 0) {
            text = String(k % 10) + text;
            k = Math.floor(k / 10);
        }
        if (text.length < 2) {
            text = "0" + text;
        }
    }
    return out + text;
}

function formatBuffer(digits: number[], decimalExponent: number): string {
    const len = digits.length;
    const n = len + decimalExponent;
    const text = digits.map(String).join("");
    const kMinExp = -4;
    const kMaxExp = 15;
    if (len <= n && n <= kMaxExp) {
        return text + "0".repeat(n - len) + ".0";
    }
    if (0 < n && n <= kMaxExp) {
        return text.slice(0, n) + "." + text.slice(n);
    }
    if (kMinExp < n && n <= 0) {
        return "0." + "0".repeat(-n) + text;
    }
    if (len === 1) {
        return text + "e" + appendExponent(n - 1);
    }
    return text[0] + "." + text.slice(1) + "e" + appendExponent(n - 1);
}

// Formats a finite double exactly like nlohmann dump() (sign + grisu digits).
export function formatJsonFloat(value: number): string {
    if (value < 0 || Object.is(value, -0)) {
        if (value === 0) {
            return "-0.0";
        }
        return "-" + grisuPositive(-value);
    }
    if (value === 0) {
        return "0.0";
    }
    return grisuPositive(value);
}

function grisuPositive(value: number): string {
    const b = computeBoundaries(value);
    const [cf, ce, ck] = cachedPowerForBinaryExponent(b.plus.e);
    const c: Diyfp = { f: cf, e: ce };
    const w = diyMul(b.w, c);
    const wMinus = diyMul(b.minus, c);
    const wPlus = diyMul(b.plus, c);
    const mMinus: Diyfp = { f: (wMinus.f + 1n) & MASK64, e: wMinus.e };
    const mPlus: Diyfp = { f: (wPlus.f - 1n) & MASK64, e: wPlus.e };
    const digits: number[] = [];
    const decimalExponent = -ck + grisu2DigitGen(digits, mMinus, w, mPlus);
    return formatBuffer(digits, decimalExponent);
}
