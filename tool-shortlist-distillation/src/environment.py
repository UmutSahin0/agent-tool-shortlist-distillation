"""Fully local, deterministic mini agent environment.

Tools only mutate an in-memory ``state`` dict. Nothing touches real files,
mailboxes or external systems.

Preconditions are enforced through *facts* gathered during an episode
("customer:C1", "order:1234", ...). E.g. ``cancel_order`` is rejected unless
the order was loaded with ``get_order`` in the same episode, and ``get_order``
is rejected unless the owning customer was verified with ``find_customer``.
"""
from __future__ import annotations

import ast
import copy
import json
import operator
import unicodedata
from pathlib import Path
from typing import Any, Callable

from .schemas import ToolSpec


class ToolError(Exception):
    """Invalid arguments or unknown entity."""


class PreconditionError(ToolError):
    """The tool's precondition is not satisfied in this episode."""


# --------------------------------------------------------------------------
# Normalisation helpers
# --------------------------------------------------------------------------

def norm_text(v: Any) -> str:
    s = unicodedata.normalize("NFKD", str(v))
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = s.replace("ı", "i").replace("İ", "i")
    return " ".join(s.casefold().split())


def norm_num(v: Any) -> str:
    try:
        f = float(str(v).replace(",", "."))
    except (TypeError, ValueError):
        return norm_text(v)
    return f"{round(f, 2):.2f}"


def _arg(args: dict, name: str) -> Any:
    if name not in args or args[name] in (None, ""):
        raise ToolError(f"missing required argument '{name}'")
    return args[name]


def _int_arg(args: dict, name: str) -> int:
    v = _arg(args, name)
    try:
        return int(float(str(v)))
    except ValueError as e:
        raise ToolError(f"argument '{name}' must be a number") from e


def _num_arg(args: dict, name: str) -> float:
    v = _arg(args, name)
    try:
        return float(str(v).replace(",", "."))
    except ValueError as e:
        raise ToolError(f"argument '{name}' must be a number") from e


_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
    ast.USub: operator.neg, ast.UAdd: operator.pos,
}


def safe_eval(expr: str) -> float:
    """Arithmetic-only evaluator (no names, calls or attributes)."""
    expr = str(expr).replace("x", "*").replace("×", "*").replace("÷", "/")

    def ev(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        raise ToolError("unsupported expression")

    try:
        return float(ev(ast.parse(expr, mode="eval")))
    except (SyntaxError, ZeroDivisionError) as e:
        raise ToolError(f"invalid expression: {e}") from e


UNIT_FACTORS = {
    ("km", "mile"): 0.621371, ("mile", "km"): 1.609344,
    ("kg", "lb"): 2.204623, ("lb", "kg"): 0.453592,
    ("m", "ft"): 3.28084, ("ft", "m"): 0.3048,
    ("l", "gal"): 0.264172, ("gal", "l"): 3.785412,
}


def convert_unit_value(value: float, f: str, t: str) -> float:
    f, t = norm_text(f).rstrip("s"), norm_text(t).rstrip("s")
    alias = {"miles": "mile", "mil": "mile", "kilometer": "km", "kilogram": "kg",
             "pound": "lb", "meter": "m", "feet": "ft", "foot": "ft",
             "liter": "l", "litre": "l", "gallon": "gal", "celsius": "c", "fahrenheit": "f"}
    f, t = alias.get(f, f), alias.get(t, t)
    if (f, t) == ("c", "f"):
        return value * 9 / 5 + 32
    if (f, t) == ("f", "c"):
        return (value - 32) * 5 / 9
    if (f, t) not in UNIT_FACTORS:
        raise ToolError(f"unsupported unit conversion {f}->{t}")
    return value * UNIT_FACTORS[(f, t)]


# --------------------------------------------------------------------------
# Tool catalog
# --------------------------------------------------------------------------

def _spec(name, domain, kind, desc, args, required=None, pre=(), produces=(),
          nxt=(), info=False) -> ToolSpec:
    props = {a: {"type": t, "description": d} for a, (t, d) in args.items()}
    return ToolSpec(
        name=name, domain=domain, kind=kind, description=desc,
        args_schema={"type": "object", "properties": props,
                     "required": list(required if required is not None else args)},
        required_args=list(required if required is not None else args),
        preconditions=list(pre), produces=list(produces), next_tools=list(nxt),
        informational=info,
    )


S, N = "string", "number"

CATALOG: list[ToolSpec] = [
    # ---- e-commerce / orders ----
    _spec("search_products", "ecommerce", "read",
          "Search the product catalog by keyword (ürün ara). Returns product ids, names and prices.",
          {"query": (S, "keyword")}, produces=["product"], nxt=["place_order"]),
    _spec("get_order", "ecommerce", "read",
          "Load an order by order id (sipariş getir). The order's customer must have been verified with find_customer first.",
          {"order_id": (S, "order id")}, pre=["customer"], produces=["order"],
          nxt=["cancel_order", "track_shipment", "issue_refund", "change_shipping_address"]),
    _spec("cancel_order", "ecommerce", "write",
          "Cancel an undelivered order (sipariş iptal). Order must be loaded with get_order first.",
          {"order_id": (S, "order id")}, pre=["order"], nxt=["issue_refund", "send_email"]),
    _spec("issue_refund", "ecommerce", "write",
          "Refund the payment of a cancelled order (ücret iadesi). Order must be loaded with get_order first.",
          {"order_id": (S, "order id")}, pre=["order"], nxt=["send_email"]),
    _spec("track_shipment", "ecommerce", "read",
          "Get shipment / cargo status and ETA of a loaded order (kargo takip).",
          {"order_id": (S, "order id")}, pre=["order"], info=True),
    _spec("place_order", "ecommerce", "write",
          "Place a new order for a verified customer (sipariş ver). Product must be found with search_products.",
          {"customer_id": (S, "customer id"), "product_id": (S, "product id"),
           "quantity": (N, "quantity")}, pre=["customer", "product"]),
    _spec("change_shipping_address", "ecommerce", "write",
          "Change the delivery address of a loaded order that is still processing (teslimat adresi değiştir).",
          {"order_id": (S, "order id"), "address": (S, "new address")}, pre=["order"]),

    # ---- customer account ----
    _spec("find_customer", "account", "read",
          "Find and verify a customer by e-mail address (müşteri bul). Returns customer id.",
          {"email": (S, "customer e-mail")}, produces=["customer"],
          nxt=["get_order", "get_customer_profile", "place_order"]),
    _spec("get_customer_profile", "account", "read",
          "Load the full profile of a verified customer (müşteri profili): name, points, status.",
          {"customer_id": (S, "customer id")}, pre=["customer"], produces=["profile"],
          nxt=["update_email", "reset_password", "add_loyalty_points", "close_account"], info=True),
    _spec("update_email", "account", "write",
          "Change a customer's e-mail address (e-posta adresini güncelle). Profile must be loaded.",
          {"customer_id": (S, "customer id"), "new_email": (S, "new e-mail")}, pre=["profile"]),
    _spec("reset_password", "account", "write",
          "Reset a customer's password and send a reset link (şifre sıfırla). Profile must be loaded.",
          {"customer_id": (S, "customer id")}, pre=["profile"], nxt=["send_email"]),
    _spec("add_loyalty_points", "account", "write",
          "Add loyalty / bonus points to a customer account (sadakat puanı ekle). Profile must be loaded.",
          {"customer_id": (S, "customer id"), "points": (N, "points to add")}, pre=["profile"]),
    _spec("close_account", "account", "write",
          "Permanently close a customer account (hesabı kapat). Profile must be loaded.",
          {"customer_id": (S, "customer id")}, pre=["profile"]),

    # ---- e-mail ----
    _spec("search_email", "email", "read",
          "Search the mailbox by sender or subject keyword (e-posta ara). Returns e-mail ids.",
          {"query": (S, "sender or subject keyword")}, produces=["email"],
          nxt=["read_email", "reply_email", "delete_email", "forward_email"]),
    _spec("read_email", "email", "read",
          "Read the full body of an e-mail found with search_email (e-postayı oku).",
          {"email_id": (S, "e-mail id")}, pre=["email"], info=True),
    _spec("send_email", "email", "write",
          "Send a new e-mail (e-posta gönder).",
          {"to": (S, "recipient address"), "subject": (S, "subject"), "body": (S, "body")}),
    _spec("reply_email", "email", "write",
          "Reply to the sender of an e-mail found with search_email (yanıtla).",
          {"email_id": (S, "e-mail id"), "body": (S, "reply text")}, pre=["email"]),
    _spec("delete_email", "email", "write",
          "Move an e-mail found with search_email to trash (e-postayı sil).",
          {"email_id": (S, "e-mail id")}, pre=["email"]),
    _spec("forward_email", "email", "write",
          "Forward an e-mail found with search_email to another address (ilet).",
          {"email_id": (S, "e-mail id"), "to": (S, "recipient address")}, pre=["email"]),

    # ---- calendar ----
    _spec("list_events", "calendar", "read",
          "List calendar events on a date YYYY-MM-DD (etkinlikleri listele). Returns event ids.",
          {"date": (S, "YYYY-MM-DD")}, produces=["event"],
          nxt=["cancel_event", "reschedule_event", "invite_attendee"], info=True),
    _spec("create_calendar_event", "calendar", "write",
          "Create a calendar event / meeting (takvim etkinliği oluştur).",
          {"title": (S, "title"), "date": (S, "YYYY-MM-DD"), "time": (S, "HH:MM")},
          produces=["event"], nxt=["invite_attendee"]),
    _spec("cancel_event", "calendar", "write",
          "Cancel a calendar event found with list_events (etkinliği iptal et).",
          {"event_id": (S, "event id")}, pre=["event"]),
    _spec("reschedule_event", "calendar", "write",
          "Move a calendar event found with list_events to a new date/time (ertele).",
          {"event_id": (S, "event id"), "date": (S, "YYYY-MM-DD"), "time": (S, "HH:MM")},
          pre=["event"]),
    _spec("invite_attendee", "calendar", "write",
          "Invite a person by e-mail to a calendar event (katılımcı davet et).",
          {"event_id": (S, "event id"), "email": (S, "attendee e-mail")}, pre=["event"]),

    # ---- files ----
    _spec("search_files", "files", "read",
          "Search files by name keyword (dosya ara). Returns matching paths.",
          {"query": (S, "file name keyword")}, produces=["file"],
          nxt=["read_file", "move_file", "delete_file", "share_file"]),
    _spec("read_file", "files", "read",
          "Read the content of a file found with search_files (dosyayı oku).",
          {"path": (S, "file path")}, pre=["file"], info=True),
    _spec("move_file", "files", "write",
          "Move a file found with search_files into an existing folder (dosya taşı).",
          {"path": (S, "file path"), "dest_folder": (S, "destination folder")}, pre=["file"]),
    _spec("delete_file", "files", "write",
          "Delete a file found with search_files (dosya sil).",
          {"path": (S, "file path")}, pre=["file"]),
    _spec("create_folder", "files", "write",
          "Create a new folder (klasör oluştur).",
          {"path": (S, "folder path")}, nxt=["move_file"]),
    _spec("share_file", "files", "write",
          "Share a file found with search_files with a person by e-mail (dosya paylaş).",
          {"path": (S, "file path"), "email": (S, "e-mail")}, pre=["file"], nxt=["send_email"]),

    # ---- travel ----
    _spec("search_flights", "travel", "read",
          "Search flights between two cities on a date (uçuş ara). Returns flight ids and prices.",
          {"origin": (S, "origin city"), "destination": (S, "destination city"),
           "date": (S, "YYYY-MM-DD")}, produces=["flight"], nxt=["book_flight"], info=True),
    _spec("book_flight", "travel", "write",
          "Book a flight found with search_flights (uçuş rezervasyonu).",
          {"flight_id": (S, "flight id")}, pre=["flight"], nxt=["search_hotels"]),
    _spec("get_booking", "travel", "read",
          "Load an existing travel booking by booking id (rezervasyon getir).",
          {"booking_id": (S, "booking id")}, produces=["booking"], nxt=["cancel_booking"], info=True),
    _spec("cancel_booking", "travel", "write",
          "Cancel a travel booking loaded with get_booking (rezervasyon iptal).",
          {"booking_id": (S, "booking id")}, pre=["booking"]),
    _spec("search_hotels", "travel", "read",
          "Search hotels in a city for a check-in date (otel ara). Returns hotel ids and prices.",
          {"city": (S, "city"), "date": (S, "YYYY-MM-DD")}, produces=["hotel"], nxt=["book_hotel"]),
    _spec("book_hotel", "travel", "write",
          "Book a hotel found with search_hotels for N nights (otel rezervasyonu).",
          {"hotel_id": (S, "hotel id"), "nights": (N, "number of nights")}, pre=["hotel"]),

    # ---- notes ----
    _spec("create_note", "notes", "write",
          "Create a new note with title and content (not oluştur).",
          {"title": (S, "title"), "content": (S, "content")}, produces=["note"], nxt=["tag_note"]),
    _spec("search_notes", "notes", "read",
          "Search notes by title keyword (not ara). Returns note ids.",
          {"query": (S, "keyword")}, produces=["note"],
          nxt=["append_note", "delete_note", "tag_note"]),
    _spec("append_note", "notes", "write",
          "Append text to an existing note (nota ekle).",
          {"note_id": (S, "note id"), "content": (S, "text to append")}, pre=["note"]),
    _spec("delete_note", "notes", "write",
          "Delete a note (notu sil).", {"note_id": (S, "note id")}, pre=["note"]),
    _spec("tag_note", "notes", "write",
          "Add a tag/label to a note (etiketle).",
          {"note_id": (S, "note id"), "tag": (S, "tag")}, pre=["note"]),

    # ---- music ----
    _spec("search_songs", "music", "read",
          "Search songs by title or artist (şarkı ara). Returns song ids.",
          {"query": (S, "title or artist")}, produces=["song"], nxt=["play_song", "add_to_playlist"]),
    _spec("play_song", "music", "write",
          "Start playing a song found with search_songs (şarkı çal).",
          {"song_id": (S, "song id")}, pre=["song"], nxt=["set_volume"]),
    _spec("list_playlists", "music", "read",
          "List the user's playlists (çalma listelerini listele). Returns playlist ids.",
          {}, produces=["playlist"], nxt=["add_to_playlist"]),
    _spec("create_playlist", "music", "write",
          "Create a new empty playlist (çalma listesi oluştur).",
          {"name": (S, "playlist name")}, produces=["playlist"], nxt=["add_to_playlist"]),
    _spec("add_to_playlist", "music", "write",
          "Add a song to a playlist (listeye şarkı ekle).",
          {"playlist_id": (S, "playlist id"), "song_id": (S, "song id")}, pre=["playlist", "song"]),
    _spec("set_volume", "music", "write",
          "Set player volume 0-100 (ses seviyesi ayarla).", {"level": (N, "0-100")}),

    # ---- weather ----
    _spec("get_weather", "weather", "read",
          "Current weather for a city (hava durumu).", {"city": (S, "city")}, info=True),
    _spec("get_forecast", "weather", "read",
          "Multi-day weather forecast for a city (hava tahmini).",
          {"city": (S, "city"), "days": (N, "1-7")}, info=True),
    _spec("get_air_quality", "weather", "read",
          "Air quality index of a city (hava kalitesi).", {"city": (S, "city")}, info=True),

    # ---- calculator ----
    _spec("calculate", "calculator", "read",
          "Evaluate an arithmetic expression (hesap makinesi).",
          {"expression": (S, "e.g. 12*7+3")}, info=True),
    _spec("convert_currency", "calculator", "read",
          "Convert an amount between currencies TRY, USD, EUR, GBP (döviz çevir).",
          {"amount": (N, "amount"), "from_currency": (S, "e.g. USD"), "to_currency": (S, "e.g. TRY")},
          info=True),
    _spec("convert_units", "calculator", "read",
          "Convert between units km/mile, kg/lb, m/ft, l/gal, c/f (birim çevir).",
          {"value": (N, "value"), "from_unit": (S, "unit"), "to_unit": (S, "unit")}, info=True),
    _spec("percentage", "calculator", "read",
          "Compute percent of a value (yüzde hesapla), e.g. 18 percent of 250.",
          {"value": (N, "base value"), "percent": (N, "percent")}, info=True),
]

TOOLS: dict[str, ToolSpec] = {t.name: t for t in CATALOG}
DOMAINS = sorted({t.domain for t in CATALOG})
FINISH_TOOL = "finish"


def save_catalog(path: Path) -> None:
    path.write_text(json.dumps([t.model_dump() for t in CATALOG], indent=2, ensure_ascii=False),
                    encoding="utf-8")


# --------------------------------------------------------------------------
# Simulator
# --------------------------------------------------------------------------

FREE_TEXT_FIELDS = {"body", "content"}


class SimEnv:
    """Executes tools against a deep copy of an initial state."""

    def __init__(self, initial_state: dict[str, Any]):
        self.state = copy.deepcopy(initial_state)
        self.state.setdefault("reads", [])
        self.state.setdefault("_counters", {})
        self.facts: set[str] = set()

    # -- facts --------------------------------------------------------------
    def fact_kinds(self) -> set[str]:
        return {f.split(":", 1)[0] for f in self.facts}

    def _need(self, kind: str, ident: Any) -> None:
        if f"{kind}:{ident}" not in self.facts:
            raise PreconditionError(
                f"precondition failed: {kind} '{ident}' is not loaded in this episode")

    def _new_id(self, prefix: str) -> str:
        c = self.state["_counters"]
        c[prefix] = c.get(prefix, 0) + 1
        return f"{prefix}{100 + c[prefix]}"

    def _read(self, tool: str, key: str) -> None:
        self.state["reads"].append([tool, key])

    # -- dispatch -------------------------------------------------------------
    def call(self, tool: str, args: dict[str, Any] | None) -> dict[str, Any]:
        """Run a tool. Raises ToolError / PreconditionError on failure."""
        if tool not in TOOLS:
            raise ToolError(f"unknown tool '{tool}'")
        if not isinstance(args, dict):
            raise ToolError("arguments must be a JSON object")
        spec = TOOLS[tool]
        kinds = self.fact_kinds()
        for k in spec.preconditions:
            if k not in kinds:
                raise PreconditionError(f"precondition failed: requires a loaded {k}")
        fn: Callable = getattr(self, f"_t_{tool}")
        return fn(args)

    # ---- e-commerce ----
    def _order(self, args) -> tuple[str, dict]:
        oid = str(_arg(args, "order_id")).lstrip("#")
        if oid not in self.state["orders"]:
            raise ToolError(f"order {oid} not found")
        return oid, self.state["orders"][oid]

    def _t_search_products(self, a):
        q = norm_text(_arg(a, "query"))
        hits = [{"product_id": pid, "name": p["name"], "price": p["price"]}
                for pid, p in self.state["products"].items() if q in norm_text(p["name"])]
        for h in hits:
            self.facts.add(f"product:{h['product_id']}")
        return {"products": hits}

    def _t_get_order(self, a):
        oid, o = self._order(a)
        self._need("customer", o["customer_id"])
        self.facts.add(f"order:{oid}")
        pay = self.state["payments"].get(oid, {})
        return {"order_id": oid, "status": o["status"], "total": o["total"],
                "currency": "TRY", "refunded": pay.get("refunded", False)}

    def _t_cancel_order(self, a):
        oid, o = self._order(a)
        self._need("order", oid)
        if o["status"] in ("delivered", "cancelled"):
            raise ToolError(f"order {oid} cannot be cancelled (status={o['status']})")
        o["status"] = "cancelled"
        return {"order_id": oid, "status": "cancelled"}

    def _t_issue_refund(self, a):
        oid, o = self._order(a)
        self._need("order", oid)
        pay = self.state["payments"][oid]
        if o["status"] != "cancelled":
            raise ToolError("refund only allowed for cancelled orders")
        if pay["refunded"]:
            raise ToolError("payment already refunded")
        pay["refunded"] = True
        return {"order_id": oid, "refunded": True, "amount": pay["amount"]}

    def _t_track_shipment(self, a):
        oid, o = self._order(a)
        self._need("order", oid)
        self._read("track_shipment", oid)
        return {"order_id": oid, "status": o["status"], "carrier": "SimKargo", "eta_days": o.get("eta_days", 2)}

    def _t_place_order(self, a):
        cid = str(_arg(a, "customer_id"))
        pid = str(_arg(a, "product_id"))
        qty = _int_arg(a, "quantity")
        self._need("customer", cid)
        self._need("product", pid)
        if qty <= 0:
            raise ToolError("quantity must be positive")
        p = self.state["products"][pid]
        oid = self._new_id("9")
        self.state["orders"][oid] = {"customer_id": cid, "status": "processing",
                                     "items": [{"product_id": pid, "qty": qty}],
                                     "total": p["price"] * qty, "address": "default"}
        self.state["payments"][oid] = {"amount": p["price"] * qty, "refunded": False}
        return {"order_id": oid, "status": "processing", "total": p["price"] * qty}

    def _t_change_shipping_address(self, a):
        oid, o = self._order(a)
        self._need("order", oid)
        if o["status"] != "processing":
            raise ToolError("address can only change while processing")
        o["address"] = str(_arg(a, "address"))
        return {"order_id": oid, "address": o["address"]}

    # ---- account ----
    def _cust(self, a) -> tuple[str, dict]:
        cid = str(_arg(a, "customer_id"))
        if cid not in self.state["customers"]:
            raise ToolError(f"customer {cid} not found")
        return cid, self.state["customers"][cid]

    def _t_find_customer(self, a):
        email = norm_text(_arg(a, "email"))
        for cid, c in self.state["customers"].items():
            if norm_text(c["email"]) == email:
                self.facts.add(f"customer:{cid}")
                return {"customer_id": cid, "name": c["name"]}
        raise ToolError("no customer with that e-mail")

    def _t_get_customer_profile(self, a):
        cid, c = self._cust(a)
        self._need("customer", cid)
        self.facts.add(f"profile:{cid}")
        self._read("get_customer_profile", cid)
        return {"customer_id": cid, **{k: v for k, v in c.items()}}

    def _t_update_email(self, a):
        cid, c = self._cust(a)
        self._need("profile", cid)
        c["email"] = str(_arg(a, "new_email")).strip()
        return {"customer_id": cid, "email": c["email"]}

    def _t_reset_password(self, a):
        cid, c = self._cust(a)
        self._need("profile", cid)
        c["password_reset"] = True
        return {"customer_id": cid, "password_reset": True}

    def _t_add_loyalty_points(self, a):
        cid, c = self._cust(a)
        self._need("profile", cid)
        pts = _int_arg(a, "points")
        if pts <= 0:
            raise ToolError("points must be positive")
        c["loyalty_points"] += pts
        return {"customer_id": cid, "loyalty_points": c["loyalty_points"]}

    def _t_close_account(self, a):
        cid, c = self._cust(a)
        self._need("profile", cid)
        c["status"] = "closed"
        return {"customer_id": cid, "status": "closed"}

    # ---- e-mail ----
    def _email(self, a) -> tuple[str, dict]:
        eid = str(_arg(a, "email_id"))
        if eid not in self.state["emails"]:
            raise ToolError(f"e-mail {eid} not found")
        self._need("email", eid)
        return eid, self.state["emails"][eid]

    def _t_search_email(self, a):
        q = norm_text(_arg(a, "query"))
        hits = [{"email_id": eid, "from": e["from"], "subject": e["subject"]}
                for eid, e in self.state["emails"].items()
                if e["folder"] == "inbox" and (q in norm_text(e["from"]) or q in norm_text(e["subject"]))]
        for h in hits:
            self.facts.add(f"email:{h['email_id']}")
        return {"emails": hits}

    def _t_read_email(self, a):
        eid, e = self._email(a)
        self._read("read_email", eid)
        return {"email_id": eid, **e}

    def _t_send_email(self, a):
        msg = {"to": norm_text(_arg(a, "to")), "subject": str(_arg(a, "subject")),
               "body": str(_arg(a, "body")), "kind": "new", "ref": None}
        self.state["outbox"].append(msg)
        return {"sent": True}

    def _t_reply_email(self, a):
        eid, e = self._email(a)
        self.state["outbox"].append({"to": norm_text(e["from"]), "subject": "Re: " + e["subject"],
                                     "body": str(_arg(a, "body")), "kind": "reply", "ref": eid})
        return {"sent": True, "to": e["from"]}

    def _t_delete_email(self, a):
        eid, e = self._email(a)
        e["folder"] = "trash"
        return {"email_id": eid, "folder": "trash"}

    def _t_forward_email(self, a):
        eid, e = self._email(a)
        self.state["outbox"].append({"to": norm_text(_arg(a, "to")), "subject": "Fwd: " + e["subject"],
                                     "body": e["body"], "kind": "forward", "ref": eid})
        return {"sent": True}

    # ---- calendar ----
    def _event(self, a) -> tuple[str, dict]:
        evid = str(_arg(a, "event_id"))
        if evid not in self.state["events"]:
            raise ToolError(f"event {evid} not found")
        self._need("event", evid)
        return evid, self.state["events"][evid]

    def _t_list_events(self, a):
        d = str(_arg(a, "date")).strip()
        hits = [{"event_id": k, "title": e["title"], "time": e["time"]}
                for k, e in self.state["events"].items() if e["date"] == d and e["status"] == "active"]
        for h in hits:
            self.facts.add(f"event:{h['event_id']}")
        self._read("list_events", d)
        return {"date": d, "events": hits}

    def _t_create_calendar_event(self, a):
        evid = self._new_id("E")
        self.state["events"][evid] = {"title": str(_arg(a, "title")), "date": str(_arg(a, "date")).strip(),
                                      "time": str(_arg(a, "time")).strip(), "attendees": [], "status": "active"}
        self.facts.add(f"event:{evid}")
        return {"event_id": evid}

    def _t_cancel_event(self, a):
        evid, e = self._event(a)
        e["status"] = "cancelled"
        return {"event_id": evid, "status": "cancelled"}

    def _t_reschedule_event(self, a):
        evid, e = self._event(a)
        e["date"], e["time"] = str(_arg(a, "date")).strip(), str(_arg(a, "time")).strip()
        return {"event_id": evid, "date": e["date"], "time": e["time"]}

    def _t_invite_attendee(self, a):
        evid, e = self._event(a)
        em = norm_text(_arg(a, "email"))
        if em not in e["attendees"]:
            e["attendees"].append(em)
        return {"event_id": evid, "attendees": e["attendees"]}

    # ---- files ----
    def _file(self, a) -> tuple[str, dict]:
        p = str(_arg(a, "path")).strip()
        if p not in self.state["files"]:
            raise ToolError(f"file {p} not found")
        self._need("file", p)
        return p, self.state["files"][p]

    def _t_search_files(self, a):
        q = norm_text(_arg(a, "query"))
        hits = [p for p in self.state["files"] if q in norm_text(p)]
        for p in hits:
            self.facts.add(f"file:{p}")
        return {"paths": hits}

    def _t_read_file(self, a):
        p, f = self._file(a)
        self._read("read_file", p)
        return {"path": p, "content": f["content"]}

    def _t_move_file(self, a):
        p, f = self._file(a)
        dest = str(_arg(a, "dest_folder")).strip().rstrip("/")
        if dest not in self.state["folders"]:
            raise ToolError(f"folder {dest} does not exist")
        newp = dest + "/" + p.split("/")[-1]
        self.state["files"][newp] = self.state["files"].pop(p)
        self.facts.discard(f"file:{p}")
        self.facts.add(f"file:{newp}")
        return {"path": newp}

    def _t_delete_file(self, a):
        p, _ = self._file(a)
        del self.state["files"][p]
        self.facts.discard(f"file:{p}")
        return {"deleted": p}

    def _t_create_folder(self, a):
        p = str(_arg(a, "path")).strip().rstrip("/")
        if p not in self.state["folders"]:
            self.state["folders"].append(p)
            self.state["folders"].sort()
        return {"folder": p}

    def _t_share_file(self, a):
        p, f = self._file(a)
        em = norm_text(_arg(a, "email"))
        if em not in f["shared_with"]:
            f["shared_with"].append(em)
        return {"path": p, "shared_with": f["shared_with"]}

    # ---- travel ----
    def _t_search_flights(self, a):
        o, d, dt = norm_text(_arg(a, "origin")), norm_text(_arg(a, "destination")), str(_arg(a, "date")).strip()
        hits = [{"flight_id": k, "price": f["price"], "departure": f["dep"]}
                for k, f in self.state["flights"].items()
                if norm_text(f["origin"]) == o and norm_text(f["destination"]) == d and f["date"] == dt]
        for h in hits:
            self.facts.add(f"flight:{h['flight_id']}")
        self._read("search_flights", f"{o}|{d}|{dt}")
        return {"flights": hits}

    def _t_book_flight(self, a):
        fid = str(_arg(a, "flight_id"))
        self._need("flight", fid)
        bid = self._new_id("B")
        self.state["bookings"][bid] = {"kind": "flight", "ref": fid, "status": "confirmed"}
        return {"booking_id": bid}

    def _t_get_booking(self, a):
        bid = str(_arg(a, "booking_id"))
        if bid not in self.state["bookings"]:
            raise ToolError(f"booking {bid} not found")
        self.facts.add(f"booking:{bid}")
        self._read("get_booking", bid)
        return {"booking_id": bid, **self.state["bookings"][bid]}

    def _t_cancel_booking(self, a):
        bid = str(_arg(a, "booking_id"))
        if bid not in self.state["bookings"]:
            raise ToolError(f"booking {bid} not found")
        self._need("booking", bid)
        self.state["bookings"][bid]["status"] = "cancelled"
        return {"booking_id": bid, "status": "cancelled"}

    def _t_search_hotels(self, a):
        c, dt = norm_text(_arg(a, "city")), str(_arg(a, "date")).strip()
        hits = [{"hotel_id": k, "name": h["name"], "price_per_night": h["price"]}
                for k, h in self.state["hotels"].items() if norm_text(h["city"]) == c and h["date"] == dt]
        for h in hits:
            self.facts.add(f"hotel:{h['hotel_id']}")
        return {"hotels": hits}

    def _t_book_hotel(self, a):
        hid = str(_arg(a, "hotel_id"))
        self._need("hotel", hid)
        n = _int_arg(a, "nights")
        bid = self._new_id("B")
        self.state["bookings"][bid] = {"kind": "hotel", "ref": hid, "status": "confirmed", "nights": n}
        return {"booking_id": bid}

    # ---- notes ----
    def _note(self, a) -> tuple[str, dict]:
        nid = str(_arg(a, "note_id"))
        if nid not in self.state["notes"]:
            raise ToolError(f"note {nid} not found")
        self._need("note", nid)
        return nid, self.state["notes"][nid]

    def _t_create_note(self, a):
        nid = self._new_id("N")
        self.state["notes"][nid] = {"title": str(_arg(a, "title")), "content": str(_arg(a, "content")), "tags": []}
        self.facts.add(f"note:{nid}")
        return {"note_id": nid}

    def _t_search_notes(self, a):
        q = norm_text(_arg(a, "query"))
        hits = [{"note_id": k, "title": n["title"]} for k, n in self.state["notes"].items()
                if q in norm_text(n["title"])]
        for h in hits:
            self.facts.add(f"note:{h['note_id']}")
        return {"notes": hits}

    def _t_append_note(self, a):
        nid, n = self._note(a)
        n["content"] += "\n" + str(_arg(a, "content"))
        n["appended"] = True
        return {"note_id": nid}

    def _t_delete_note(self, a):
        nid, _ = self._note(a)
        del self.state["notes"][nid]
        return {"deleted": nid}

    def _t_tag_note(self, a):
        nid, n = self._note(a)
        t = norm_text(_arg(a, "tag")).lstrip("#")
        if t not in n["tags"]:
            n["tags"].append(t)
        return {"note_id": nid, "tags": n["tags"]}

    # ---- music ----
    def _t_search_songs(self, a):
        q = norm_text(_arg(a, "query"))
        hits = [{"song_id": k, "title": s["title"], "artist": s["artist"]}
                for k, s in self.state["songs"].items()
                if q in norm_text(s["title"]) or q in norm_text(s["artist"])]
        for h in hits:
            self.facts.add(f"song:{h['song_id']}")
        return {"songs": hits}

    def _t_play_song(self, a):
        sid = str(_arg(a, "song_id"))
        self._need("song", sid)
        self.state["player"]["now_playing"] = sid
        return {"now_playing": sid}

    def _t_list_playlists(self, a):
        out = [{"playlist_id": k, "name": p["name"]} for k, p in self.state["playlists"].items()]
        for p in out:
            self.facts.add(f"playlist:{p['playlist_id']}")
        return {"playlists": out}

    def _t_create_playlist(self, a):
        plid = self._new_id("P")
        self.state["playlists"][plid] = {"name": str(_arg(a, "name")), "songs": []}
        self.facts.add(f"playlist:{plid}")
        return {"playlist_id": plid}

    def _t_add_to_playlist(self, a):
        plid, sid = str(_arg(a, "playlist_id")), str(_arg(a, "song_id"))
        if plid not in self.state["playlists"]:
            raise ToolError(f"playlist {plid} not found")
        self._need("playlist", plid)
        self._need("song", sid)
        songs = self.state["playlists"][plid]["songs"]
        if sid not in songs:
            songs.append(sid)
        return {"playlist_id": plid, "songs": songs}

    def _t_set_volume(self, a):
        lvl = _int_arg(a, "level")
        if not 0 <= lvl <= 100:
            raise ToolError("volume must be 0-100")
        self.state["player"]["volume"] = lvl
        return {"volume": lvl}

    # ---- weather ----
    def _city(self, a) -> tuple[str, dict]:
        c = norm_text(_arg(a, "city"))
        for name, w in self.state["weather"].items():
            if norm_text(name) == c:
                return c, w
        raise ToolError(f"no weather data for {c}")

    def _t_get_weather(self, a):
        c, w = self._city(a)
        self._read("get_weather", c)
        return {"city": c, "temp_c": w["temp"], "condition": w["condition"]}

    def _t_get_forecast(self, a):
        c, w = self._city(a)
        days = max(1, min(7, _int_arg(a, "days")))
        self._read("get_forecast", f"{c}|{days}")
        return {"city": c, "forecast": w["forecast"][:days]}

    def _t_get_air_quality(self, a):
        c, w = self._city(a)
        self._read("get_air_quality", c)
        return {"city": c, "aqi": w["aqi"]}

    # ---- calculator ----
    def _t_calculate(self, a):
        v = safe_eval(_arg(a, "expression"))
        self._read("calculate", norm_num(v))
        return {"result": round(v, 4)}

    def _t_convert_currency(self, a):
        amt = _num_arg(a, "amount")
        f, t = str(_arg(a, "from_currency")).upper().strip(), str(_arg(a, "to_currency")).upper().strip()
        rates = self.state["rates"]  # value of 1 unit in TRY
        if f not in rates or t not in rates:
            raise ToolError("unsupported currency")
        v = amt * rates[f] / rates[t]
        self._read("convert_currency", f"{norm_num(amt)}|{f}|{t}")
        return {"amount": round(v, 2), "currency": t}

    def _t_convert_units(self, a):
        val = _num_arg(a, "value")
        v = convert_unit_value(val, _arg(a, "from_unit"), _arg(a, "to_unit"))
        self._read("convert_units", f"{norm_num(val)}|{norm_num(v)}")
        return {"value": round(v, 3)}

    def _t_percentage(self, a):
        val, pct = _num_arg(a, "value"), _num_arg(a, "percent")
        v = val * pct / 100
        self._read("percentage", norm_num(v))
        return {"result": round(v, 2)}


# --------------------------------------------------------------------------
# Success check
# --------------------------------------------------------------------------

def _scrub(obj: Any) -> Any:
    """Canonical form for state comparison. Free text is reduced to presence."""
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if k in ("reads", "_counters"):
                continue
            if k in FREE_TEXT_FIELDS:
                out[k] = bool(str(v).strip())
            else:
                out[k] = _scrub(v)
        return out
    if isinstance(obj, list):
        items = [_scrub(v) for v in obj]
        return sorted(items, key=lambda x: json.dumps(x, sort_keys=True, ensure_ascii=False))
    if isinstance(obj, str):
        return norm_text(obj)
    return obj


def state_signature(state: dict[str, Any]) -> str:
    return json.dumps(_scrub(state), sort_keys=True, ensure_ascii=False)


def check_success(final_state: dict[str, Any], expected_state: dict[str, Any],
                  required_reads: list[list[str]]) -> tuple[bool, str]:
    if state_signature(final_state) != state_signature(expected_state):
        return False, "final state differs from expected"
    have = {tuple(r) for r in final_state.get("reads", [])}
    missing = [r for r in required_reads if tuple(r) not in have]
    if missing:
        return False, f"missing required reads: {missing}"
    return True, "ok"
