import { describe, expect, it } from "vitest";
import { MINUS, count, fixed, musd, pct, signed, tid } from "./format";

describe("format", () => {
  it("rounds half up on the exact binary value, like replay/expected.py", () => {
    expect(fixed(0.125, 2)).toBe("0.13"); // exactly representable tie: up
    expect(fixed(1.005, 2)).toBe("1.00"); // 1.005 is stored just below the tie
    expect(fixed(2.5, 0)).toBe("3");
  });
  it("signs values and drops the sign of zero", () => {
    expect(signed(0.01234, 4)).toBe("+0.0123");
    expect(signed(-0.02754, 4)).toBe(`${MINUS}0.0275`);
    expect(signed(-0.00001, 4)).toBe("0.0000");
    expect(musd(903333.33, 2)).toBe("+$0.90M");
    expect(musd(-25000, 2)).toBe(`${MINUS}$0.03M`);
  });
  it("formats counts, percentages and test ids", () => {
    expect(count(1106)).toBe("1,106");
    expect(pct(96 / 1106, 1)).toBe("8.7%");
    expect(tid("primary", "drought", "norm", "A+")).toBe("primary-drought-norm-Aplus");
  });
});
