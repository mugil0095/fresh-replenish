import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, expect, test, vi } from "vitest";
import App from "./App";

const ORDERS = {
  store_id: 1, as_of: "2024-06-25", ratio: 9, critical_ratio: 0.9, morning_share: 0.8,
  lines: [
    { product_id: 10, date: "2024-06-26", order: 9, low: 1, median: 5, high: 9 },
    { product_id: 11, date: "2024-06-26", order: 4, low: 1, median: 2, high: 4 },
    { product_id: 10, date: "2024-06-27", order: 8, low: 1, median: 4, high: 8 },
  ],
};
const TOP_UP = {
  store_id: 1, date: "2024-06-26", as_of: "2024-06-25", ratio: 9, critical_ratio: 0.9,
  decision_hour: 13, arrival_hour: 15,
  lines: [{ product_id: 10, shelf: 1.5, on_order: 0, target: 4.5, top_up: 3 }],
};
const reply = (body: unknown) => new Response(JSON.stringify(body), { status: 200 });

/** Stands in for the API; `slowStore1` holds back store 1's orders until it resolves. */
function mockApi(slowStore1?: Promise<void>) {
  const fetchMock = vi.fn(async (url: string, _init?: RequestInit) => {
    if (url.startsWith("/stores")) return reply({ as_of: "2024-06-25", store_ids: [1, 2] });
    if (!url.startsWith("/reorder")) return reply(TOP_UP);
    const query = new URLSearchParams(url.split("?")[1]);
    if (query.get("store_id") === "1") await slowStore1;
    return reply({ ...ORDERS, store_id: Number(query.get("store_id")), ratio: Number(query.get("ratio")) });
  });
  vi.stubGlobal("fetch", fetchMock);
  return fetchMock;
}

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

test("shows the first store's orders for its first day", async () => {
  mockApi();
  render(<App />);
  const table = await screen.findByRole("table", { name: "Orders by product" });
  expect(within(table).getAllByRole("row")).toHaveLength(3); // header + 2 products on 2024-06-26
  expect(screen.getByText("13.00")).toBeTruthy(); // 9 + 4 units to order
  expect(screen.getByText("80%")).toBeTruthy(); // morning share
  expect(screen.getByText("7.20")).toBeTruthy(); // 80% of 9 goes in the morning
});

test("the shown day's orders download as CSV", async () => {
  mockApi();
  render(<App />);
  const link = await screen.findByRole("link", { name: /Download/ });
  expect(link.getAttribute("download")).toBe("orders-store-1-2024-06-26.csv");
  const href = link.getAttribute("href")!;
  expect(decodeURIComponent(href.slice(href.indexOf(",") + 1))).toBe(
    "product_id,date,order,morning,low,median,high\n" +
      "10,2024-06-26,9.00,7.20,1.00,5.00,9.00\n" +
      "11,2024-06-26,4.00,3.20,1.00,2.00,4.00",
  );
});

test("a different cost ratio asks the API again", async () => {
  const fetchMock = mockApi();
  render(<App />);
  await screen.findByRole("table", { name: "Orders by product" });
  fireEvent.change(screen.getByLabelText("A lost sale costs"), { target: { value: "1" } });
  await waitFor(() =>
    expect(fetchMock).toHaveBeenCalledWith("/reorder?store_id=1&ratio=1", undefined),
  );
});

test("a late answer for an earlier store doesn't replace the newer one", async () => {
  let release = () => {};
  mockApi(new Promise<void>((resolve) => { release = () => resolve(); }));
  render(<App />);
  await screen.findByRole("option", { name: "2" });
  fireEvent.change(screen.getByLabelText("Store"), { target: { value: "2" } });
  await screen.findByRole("heading", { name: "Orders for store 2" });
  await act(async () => {
    release(); // store 1's orders arrive last
    await new Promise((resolve) => setTimeout(resolve, 50));
  });
  expect(screen.getByRole("heading", { name: /^Orders for store/ }).textContent).toBe("Orders for store 2");
});

test("a shelf count comes back as a top-up", async () => {
  const fetchMock = mockApi();
  render(<App />);
  fireEvent.change(await screen.findByLabelText("Units of product 10 on the shelf"), {
    target: { value: "1.5" },
  });
  fireEvent.click(screen.getByRole("button", { name: "Work out the top-up" }));
  expect(await screen.findByText(/nothing has been ordered/)).toBeTruthy();
  const sent = JSON.parse(fetchMock.mock.calls.at(-1)![1]!.body as string);
  expect(sent).toEqual({ store_id: 1, date: "2024-06-26", ratio: 9, shelf: { 10: 1.5 }, on_order: {} });
});

test("a new cost ratio hides the old top-up but keeps the count", async () => {
  mockApi();
  render(<App />);
  const shelf = await screen.findByLabelText<HTMLInputElement>("Units of product 10 on the shelf");
  fireEvent.change(shelf, { target: { value: "1.5" } });
  fireEvent.click(screen.getByRole("button", { name: "Work out the top-up" }));
  await screen.findByText(/nothing has been ordered/);
  fireEvent.change(screen.getByLabelText("A lost sale costs"), { target: { value: "1" } });
  await waitFor(() => expect(screen.queryByText(/nothing has been ordered/)).toBeNull());
  expect(shelf.value).toBe("1.5");
});

test("an empty count is caught before calling the API", async () => {
  const fetchMock = mockApi();
  render(<App />);
  fireEvent.click(await screen.findByRole("button", { name: "Work out the top-up" }));
  expect(await screen.findByText("Enter at least one shelf count.")).toBeTruthy();
  expect(fetchMock.mock.calls.some(([url]) => url === "/topup")).toBe(false);
});
