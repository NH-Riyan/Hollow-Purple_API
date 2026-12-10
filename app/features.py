"""Facts and features (Rule Language §1.5, §1.6 and the keyword table §2).

History entries are the validated event dicts of the night, in seq order,
each with an extra "_t" key: its ts as epoch seconds.
"""
from datetime import date

from .rules import MISSING

OUT = ("TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY")


def get_path(ev, path):
    cur = ev
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return MISSING
        cur = cur[part]
    if cur is None:
        return MISSING
    return cur


def _tagged(v):
    """Values of different types differ (distinct counts)."""
    return (type(v).__name__, v)


# ---- feature specs --------------------------------------------------------
# kind: count | distinct | sum | max | latest | mins_since
def F(kind, types, key, window=None, include_current=False, flt=None, field=None):
    return dict(kind=kind, types=frozenset(types), key=key, window=window,
                inc=include_current, flt=flt, field=field)


def _failed(e):
    return e.get("success") is False


def _succeeded(e):
    return e.get("success") is True


def _big(e):
    a = e.get("amount")
    return isinstance(a, int) and not isinstance(a, bool) and a >= 10000


def _small(e):
    a = e.get("amount")
    return isinstance(a, int) and not isinstance(a, bool) and a <= 100


def _new_payee(e):
    return get_path(e, "counterparty.first_seen") is MISSING


ACC, CUST, CARD, DEV, PAYEE = "account_id", "customer.id", "card_id", "device_id", "counterparty.account_id"

FEATURES = {
    "f.agents_90m": F("distinct", ["MFS_CASHOUT"], ACC, 90, True, field="agent_id"),
    "f.bills_20m": F("count", ["BILL_PAY"], ACC, 20),
    "f.card_30m": F("count", ["CARD_TXN"], CARD, 30),
    "f.card_cnt_5m": F("count", ["CARD_TXN"], CARD, 5),
    "f.card_count_10m": F("count", ["CARD_TXN"], CARD, 10),
    "f.card_max_120m": F("max", ["CARD_TXN"], CARD, 120, True, field="amount"),
    "f.card_max_30m": F("max", ["CARD_TXN"], CARD, 30, field="amount"),
    "f.card_txn_15m": F("count", ["CARD_TXN"], CARD, 15),
    "f.cash_count_60m": F("count", ["MFS_CASHOUT"], CUST, 60),
    "f.cash_max_45m": F("max", ["MFS_CASHOUT"], ACC, 45, field="amount"),
    "f.cashouts_10m": F("count", ["MFS_CASHOUT"], ACC, 10),
    "f.cp_senders_30m": F("distinct", ["TRANSFER"], PAYEE, 30, True, field="account_id"),
    "f.cust_amt_60m": F("sum", ["TRANSFER", "LOGIN"], CUST, 60, field="amount"),
    "f.dev_big_60m": F("count", ["TRANSFER", "MFS_CASHOUT"], DEV, 60, flt=_big),
    "f.dev_fail_30m": F("count", ["LOGIN"], DEV, 30, flt=_failed),
    "f.dev_people_60m": F("distinct", ["LOGIN", "TRANSFER"], DEV, 60, field="customer.id"),
    "f.devices_60m": F("distinct", ["LOGIN"], CUST, 60, field="device_id"),
    "f.failed_25m": F("count", ["LOGIN"], CUST, 25, flt=_failed),
    "f.last_memo": F("latest", ["TRANSFER"], ACC, field="memo"),
    "f.last_out_memo": F("latest", ["TRANSFER", "MFS_CASHOUT"], ACC, field="memo"),
    "f.last_reset_method": F("latest", ["PASSWORD_RESET"], CUST, field="method"),
    "f.mins_since_device_change": F("mins_since", ["DEVICE_CHANGE"], CUST),
    "f.mins_since_fail": F("mins_since", ["LOGIN"], CUST, flt=_failed),
    "f.mins_since_login": F("mins_since", ["LOGIN"], CUST, flt=_succeeded),
    "f.mins_since_out": F("mins_since", OUT, ACC),
    "f.mins_since_reset": F("mins_since", ["PASSWORD_RESET"], CUST),
    "f.mins_since_sim_swap": F("mins_since", ["SIM_SWAP"], CUST),
    "f.new_device": F("latest", ["DEVICE_CHANGE"], CUST, field="new_device_id"),
    "f.out_cnt_60m": F("count", OUT, ACC, 60),
    "f.out_new_sum_90m": F("sum", ["TRANSFER"], ACC, 90, flt=_new_payee, field="amount"),
    "f.out_sum_30m_inc": F("sum", OUT, ACC, 30, True, field="amount"),
    "f.payers_60m": F("distinct", ["TRANSFER"], PAYEE, 60, field="account_id"),
    "f.senders_15m": F("distinct", ["TRANSFER"], PAYEE, 15, True, field="account_id"),
    "f.senders_to_cp_60m": F("distinct", ["TRANSFER"], PAYEE, 60, True, field="account_id"),
    "f.small_card_10m": F("count", ["CARD_TXN"], CARD, 10, flt=_small),
    "f.tr_max_60m": F("max", ["TRANSFER"], ACC, 60, field="amount"),
}
for _n in (20, 30, 45, 60):
    FEATURES[f"f.failed_logins_{_n}m"] = F("count", ["LOGIN"], CUST, _n, flt=_failed)
for _n in (10, 15, 20, 25, 30):
    FEATURES[f"f.out_count_{_n}m"] = F("count", OUT, ACC, _n)
for _n in (15, 30, 60, 90):
    FEATURES[f"f.out_sum_{_n}m"] = F("sum", OUT, ACC, _n, field="amount")

BUILTINS = {
    "account.balance", "txn.hour", "txn.geo_is_home", "txn.amount_pct_of_monthly_avg",
    "counterparty.is_new", "counterparty.first_seen_days", "counterparty.confirmed_fraud",
    "counterparty.mins_since_beneficiary_add",
}

KNOWN_FACTS = set(FEATURES) | BUILTINS


def _num(v):
    return isinstance(v, int) and not isinstance(v, bool)


def compute_feature(spec, history, ev):
    key_val = get_path(ev, spec["key"])
    if key_val is MISSING:
        return MISSING
    t = ev["_t"]
    lo = t - spec["window"] * 60 if spec["window"] is not None else None

    def qualifies(e):
        if e["type"] not in spec["types"]:
            return False
        kv = get_path(e, spec["key"])
        if kv is MISSING or _tagged(kv) != _tagged(key_val):
            return False
        if lo is not None and not (lo <= e["_t"] <= t):
            return False
        if spec["flt"] is not None and not spec["flt"](e):
            return False
        return True

    pool = [e for e in history if qualifies(e)]
    if spec["inc"] and qualifies(ev):
        pool.append(ev)

    kind = spec["kind"]
    if kind == "count":
        return len(pool)
    if kind == "distinct":
        vals = {_tagged(v) for v in (get_path(e, spec["field"]) for e in pool) if v is not MISSING}
        return len(vals)
    if kind == "sum":
        return sum(v for v in (get_path(e, spec["field"]) for e in pool) if _num(v))
    if kind == "max":
        vals = [v for v in (get_path(e, spec["field"]) for e in pool) if _num(v)]
        return max(vals) if vals else MISSING
    if kind == "latest":
        if not pool:
            return MISSING
        return get_path(pool[-1], spec["field"])
    if kind == "mins_since":
        if not pool:
            return MISSING
        return (t - pool[-1]["_t"]) // 60
    return MISSING


class FactContext:
    """Lazily computes and caches every fact for one event."""

    def __init__(self, ev, history, balance_before, fraud_payees, is_money_out):
        self.ev = ev
        self.history = history
        self.balance_before = balance_before
        self.fraud_payees = fraud_payees
        self.money_out = is_money_out
        self.cache = {}

    def get(self, name):
        if name not in self.cache:
            self.cache[name] = self._compute(name)
        return self.cache[name]

    def _compute(self, name):
        ev = self.ev
        if not isinstance(name, str):
            return MISSING
        if name.startswith("event."):
            return get_path(ev, name[len("event."):])
        if name in FEATURES:
            return compute_feature(FEATURES[name], self.history, ev)
        is_transfer = ev.get("type") == "TRANSFER"
        if name == "account.balance":
            return self.balance_before if self.money_out else MISSING
        if name == "txn.hour":
            return int(ev["ts"][11:13]) if self.money_out else MISSING
        if name == "txn.geo_is_home":
            geo = get_path(ev, "geo")
            home = get_path(ev, "customer.home_geo")
            if not self.money_out or geo is MISSING or home is MISSING:
                return MISSING
            return geo == home
        if name == "txn.amount_pct_of_monthly_avg":
            if not self.money_out:
                return MISSING
            avg = get_path(ev, "customer.avg_monthly_out")
            avg = avg if _num(avg) else 0
            return ev["amount"] * 100 // max(1, avg)
        if not is_transfer:
            return MISSING
        cp = ev.get("counterparty") or {}
        if name == "counterparty.is_new":
            return cp.get("first_seen") is None
        if name == "counterparty.first_seen_days":
            fs = cp.get("first_seen")
            if fs is None:
                return MISSING
            return (date.fromisoformat(ev["ts"][:10]) - date.fromisoformat(fs)).days
        if name == "counterparty.confirmed_fraud":
            return cp.get("account_id") in self.fraud_payees
        if name == "counterparty.mins_since_beneficiary_add":
            cust = get_path(ev, "customer.id")
            payee = cp.get("account_id")
            for e in reversed(self.history):
                if (e["type"] == "BENEFICIARY_ADD" and get_path(e, "customer.id") == cust
                        and get_path(e, "beneficiary.account_id") == payee):
                    return (ev["_t"] - e["_t"]) // 60
            return MISSING
        return MISSING
