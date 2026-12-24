import { type FormEvent, useEffect, useMemo, useState } from "react";
import {
  type Count,
  countBody,
  getOrders,
  getStores,
  type Line,
  postTopUp,
  type Reorder,
  type TopUp,
} from "./api";

const RATIOS = [0.5, 1, 2, 4, 9];
const units = (x: number) => x.toFixed(2);

/** The day's orders as the table shows them, ready to send on. */
function ordersCsv(lines: Line[], share: number | null) {
  const morning = share === null ? [] : ["morning"];
  const rows = lines.map((l) => [
    l.product_id, l.date, units(l.order), ...(share === null ? [] : [units(l.order * share)]),
    units(l.low), units(l.median), units(l.high),
  ]);
  return [["product_id", "date", "order", ...morning, "low", "median", "high"], ...rows]
    .map((row) => row.join(","))
    .join("\n");
}

function RangeBar({ line, scale }: { line: Line; scale: number }) {
  const at = (x: number) => `${(100 * x) / scale}%`;
  return (
    <div className="range" aria-hidden="true">
      <span className="band" style={{ left: at(line.low), width: at(line.high - line.low) }} />
      <span className="median" style={{ left: at(line.median) }} />
      <span className="order" style={{ left: at(line.order) }} />
    </div>
  );
}

function OrdersTable({ lines, share }: { lines: Line[]; share: number | null }) {
  const scale = Math.max(...lines.map((l) => Math.max(l.high, l.order)), 1e-9);
  return (
    <div className="table-wrap">
      <table>
        <caption className="sr-only">Orders by product</caption>
        <thead>
          <tr>
            <th scope="col">Product</th>
            <th scope="col" className="num">Order</th>
            {share !== null && <th scope="col" className="num">Morning</th>}
            <th scope="col" className="num">Likely range</th>
            <th scope="col" className="num">Median</th>
            <th scope="col" className="wide">Range and order</th>
          </tr>
        </thead>
        <tbody>
          {lines.map((line) => (
            <tr key={`${line.product_id}-${line.date}`}>
              <td>{line.product_id}</td>
              <td className="num strong">{units(line.order)}</td>
              {share !== null && <td className="num">{units(line.order * share)}</td>}
              <td className="num">
                {units(line.low)} – {units(line.high)}
              </td>
              <td className="num">{units(line.median)}</td>
              <td className="wide">
                <RangeBar line={line} scale={scale} />
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function TopUpPanel({ store, day, ratio, lines }: { store: number; day: string; ratio: number; lines: Line[] }) {
  const [counts, setCounts] = useState<Record<number, Count>>({});
  const [result, setResult] = useState<TopUp | null>(null);
  const [error, setError] = useState("");

  const set = (product: number, field: keyof Count, value: string) =>
    setCounts((c) => ({ ...c, [product]: { ...(c[product] ?? { shelf: "", onOrder: "" }), [field]: value } }));

  async function submit(event: FormEvent) {
    event.preventDefault();
    setResult(null);
    const body = countBody(store, day, ratio, counts);
    if (Object.keys(body.shelf).length === 0) {
      setError("Enter at least one shelf count.");
      return;
    }
    try {
      setResult(await postTopUp(body));
      setError("");
    } catch (e) {
      setError((e as Error).message);
    }
  }

  return (
    <section aria-labelledby="topup-h" className="card">
      <h2 id="topup-h">Midday top-up</h2>
      <p className="muted">
        Count the shelf at the decision hour and enter what is left. Add units already ordered today
        that haven't arrived. Leave a line blank if you didn't count it.
      </p>
      <form onSubmit={submit}>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th scope="col">Product</th>
                <th scope="col">On the shelf</th>
                <th scope="col">Already on order</th>
              </tr>
            </thead>
            <tbody>
              {lines.map((line) => (
                <tr key={line.product_id}>
                  <td>{line.product_id}</td>
                  <td>
                    <input
                      type="number" min="0" step="any" inputMode="decimal"
                      aria-label={`Units of product ${line.product_id} on the shelf`}
                      value={counts[line.product_id]?.shelf ?? ""}
                      onChange={(e) => set(line.product_id, "shelf", e.target.value)}
                    />
                  </td>
                  <td>
                    <input
                      type="number" min="0" step="any" inputMode="decimal"
                      aria-label={`Units of product ${line.product_id} already on order`}
                      value={counts[line.product_id]?.onOrder ?? ""}
                      onChange={(e) => set(line.product_id, "onOrder", e.target.value)}
                    />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <button type="submit">Work out the top-up</button>
      </form>
      <div aria-live="polite">
        {error && <p className="error">{error}</p>}
        {result && result.ratio === ratio && ( // a top-up worked out at another ratio is stale
          <div className="result">
            <p>
              Counted at <strong>{result.decision_hour}:00</strong>; the delivery arrives at{" "}
              <strong>{result.arrival_hour}:00</strong>. This is advice: nothing has been ordered.
            </p>
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th scope="col">Product</th>
                    <th scope="col" className="num">Shelf</th>
                    <th scope="col" className="num">On order</th>
                    <th scope="col" className="num">Target</th>
                    <th scope="col" className="num">Top up</th>
                  </tr>
                </thead>
                <tbody>
                  {result.lines.map((line) => (
                    <tr key={line.product_id}>
                      <td>{line.product_id}</td>
                      <td className="num">{units(line.shelf)}</td>
                      <td className="num">{units(line.on_order)}</td>
                      <td className="num">{units(line.target)}</td>
                      <td className="num strong">{units(line.top_up)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </div>
    </section>
  );
}

export default function App() {
  const [stores, setStores] = useState<number[]>([]);
  const [asOf, setAsOf] = useState("");
  const [store, setStore] = useState<number | null>(null);
  const [ratio, setRatio] = useState(9);
  const [orders, setOrders] = useState<Reorder | null>(null);
  const [day, setDay] = useState("");
  const [error, setError] = useState("");

  useEffect(() => {
    getStores()
      .then((s) => {
        setStores(s.store_ids);
        setAsOf(s.as_of);
        setStore(s.store_ids[0] ?? null);
      })
      .catch((e: Error) => setError(e.message));
  }, []);

  useEffect(() => {
    if (store === null) return;
    let stale = false; // a newer store or ratio was picked before this answer came back
    getOrders(store, ratio)
      .then((o) => {
        if (stale) return;
        setOrders(o);
        setError("");
      })
      .catch((e: Error) => {
        if (stale) return;
        setOrders(null);
        setError(e.message);
      });
    return () => {
      stale = true;
    };
  }, [store, ratio]);

  const days = useMemo(() => [...new Set(orders?.lines.map((l) => l.date))].sort(), [orders]);
  const shown = days.includes(day) ? day : (days[0] ?? "");  // a new store keeps no stale day
  const lines = (orders?.lines ?? []).filter((l) => l.date === shown);
  const total = lines.reduce((sum, l) => sum + l.order, 0);

  return (
    <div className="page">
      <header>
        <p className="eyebrow">fresh-replenish · store console</p>
        <h1>Tomorrow's fresh-food orders</h1>
        {asOf && <p className="muted">Nightly batch as of {asOf}.</p>}
      </header>

      <section className="controls card" aria-label="Choose what to show">
        <label>
          Store
          <select value={store ?? ""} onChange={(e) => setStore(Number(e.target.value))}>
            {stores.map((s) => (
              <option key={s} value={s}>
                {s}
              </option>
            ))}
          </select>
        </label>
        <label>
          A lost sale costs
          <select value={ratio} onChange={(e) => setRatio(Number(e.target.value))}>
            {RATIOS.map((r) => (
              <option key={r} value={r}>
                {r}× a wasted unit
              </option>
            ))}
          </select>
        </label>
        <fieldset>
          <legend>Day</legend>
          <div className="days">
            {days.map((d) => (
              <button key={d} type="button" aria-pressed={d === shown} onClick={() => setDay(d)}>
                {d}
              </button>
            ))}
          </div>
        </fieldset>
      </section>

      {error && (
        <p className="error" role="alert">
          {error}
        </p>
      )}

      {orders && (
        <>
          <section className="stats" aria-label="Summary">
            <div>
              <span className="n">{lines.length}</span>
              <span className="l">products on {shown}</span>
            </div>
            <div>
              <span className="n">{units(total)}</span>
              <span className="l">units to order</span>
            </div>
            <div>
              <span className="n">{Math.round(orders.critical_ratio * 100)}%</span>
              <span className="l">service level the cost ratio sets</span>
            </div>
            {orders.morning_share !== null && (
              <div>
                <span className="n">{Math.round(orders.morning_share * 100)}%</span>
                <span className="l">of each order to send in the morning</span>
              </div>
            )}
          </section>

          <section aria-labelledby="orders-h" className="card">
            <h2 id="orders-h">Orders for store {orders.store_id}</h2>
            <p className="muted">
              Each order sits in the forecast's likely range (10th to 90th percentile). The bar shows
              that range, the median (thin line) and the order (dot).
              {orders.morning_share !== null && " Morning is the part to send first; the 13:00 shelf count decides the rest."}
            </p>
            <OrdersTable lines={lines} share={orders.morning_share} />
            <a
              className="button"
              download={`orders-store-${orders.store_id}-${shown}.csv`}
              href={`data:text/csv;charset=utf-8,${encodeURIComponent(ordersCsv(lines, orders.morning_share))}`}
            >
              Download these orders (CSV)
            </a>
          </section>

          {shown && ( // keyed: a new store or day starts a fresh count, and a late answer can't land in it
            <TopUpPanel
              key={`${orders.store_id}-${shown}`}
              store={orders.store_id} day={shown} ratio={orders.ratio} lines={lines}
            />
          )}
        </>
      )}
    </div>
  );
}
