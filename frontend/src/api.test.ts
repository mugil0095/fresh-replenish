import { expect, test } from "vitest";
import { countBody } from "./api";

test("only counted lines are sent, with units on order where given", () => {
  const body = countBody(1, "2024-06-26", 9, {
    10: { shelf: "1.5", onOrder: "" },
    11: { shelf: "", onOrder: "2" }, // not counted: on order alone means nothing
    12: { shelf: "0", onOrder: "1" },
  });
  expect(body).toEqual({
    store_id: 1, date: "2024-06-26", ratio: 9, shelf: { 10: 1.5, 12: 0 }, on_order: { 12: 1 },
  });
});
