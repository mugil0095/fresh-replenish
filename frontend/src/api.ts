// Typed calls to the reorder API (src/fresh_replenish/serving/api.py).

export type Line = {
  product_id: number;
  date: string;
  order: number;
  low: number;
  median: number;
  high: number;
};

export type Reorder = {
  store_id: number;
  as_of: string;
  ratio: number;
  critical_ratio: number;
  morning_share: number | null;
  lines: Line[];
};

export type TopUpLine = {
  product_id: number;
  shelf: number;
  on_order: number;
  target: number;
  top_up: number;
};

export type TopUp = {
  store_id: number;
  date: string;
  ratio: number;
  decision_hour: number;
  arrival_hour: number;
  lines: TopUpLine[];
};

export type Stores = { as_of: string; store_ids: number[] };

export type Count = { shelf: string; onOrder: string };

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, init);
  const body = await response.json().catch(() => null); // a crash or a proxy can answer without JSON
  if (!response.ok) {
    const detail = body?.detail;
    const message = Array.isArray(detail)
      ? detail.map((d: { msg: string }) => d.msg).join("; ")
      : typeof detail === "string"
        ? detail
        : `request failed (${response.status})`;
    throw new Error(message);
  }
  return body as T;
}

export const getStores = () => call<Stores>("/stores");

export const getOrders = (store: number, ratio: number) =>
  call<Reorder>(`/reorder?store_id=${store}&ratio=${ratio}`);

/** The /topup body: only counted lines are sent, since a blank shelf field means "not counted". */
export function countBody(store: number, date: string, ratio: number, counts: Record<number, Count>) {
  const shelf: Record<number, number> = {};
  const onOrder: Record<number, number> = {};
  for (const [product, count] of Object.entries(counts)) {
    if (count.shelf.trim() === "") continue;
    shelf[Number(product)] = Number(count.shelf);
    if (count.onOrder.trim() !== "") onOrder[Number(product)] = Number(count.onOrder);
  }
  return { store_id: store, date, ratio, shelf, on_order: onOrder };
}

export const postTopUp = (body: ReturnType<typeof countBody>) =>
  call<TopUp>("/topup", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(body),
  });
