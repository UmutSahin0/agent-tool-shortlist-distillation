"""Deterministic task generator.

60 template families x 5 instances = 300 tasks. Families (not instances) are
assigned to splits, so no template family appears in two splits:
per domain 6 families -> 4 train / 1 val / 1 test => 200 / 50 / 50 tasks.

Each instance gets its own randomly generated world (seeded), a natural
language instruction (Turkish, one of several paraphrases), the gold tool
sequence with arguments, and the expected final state obtained by executing
the gold sequence in the simulator.
"""
from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .environment import TOOLS, SimEnv, norm_text
from .schemas import GoldStep, Task

INSTANCES_PER_FAMILY = 5
SPLIT_SEED = 13

CITIES = ["Istanbul", "Ankara", "Izmir", "Antalya", "Bursa", "Trabzon", "Eskisehir", "Konya"]
FIRST = ["ayse", "mehmet", "zeynep", "can", "elif", "burak", "selin", "emre", "deniz", "ozan"]
LAST = ["yilmaz", "kaya", "demir", "sahin", "celik", "arslan", "dogan", "kurt"]
PRODUCTS = ["kablosuz kulaklik", "kahve makinesi", "kosu ayakkabisi", "laptop cantasi",
            "akilli saat", "masa lambasi", "yoga mati", "termos"]
EMAIL_SUBJECTS = ["fatura", "toplanti notlari", "proje teklifi", "kargo bildirimi",
                  "ise alim", "butce raporu", "seminer daveti", "sozlesme"]
EVENT_TITLES = ["Sprint planlama", "Musteri gorusmesi", "Doktor randevusu", "Ekip yemegi",
                "Butce toplantisi", "Yoga dersi", "Mulakat", "Urun demosu"]
FILE_NAMES = ["q3_rapor.pdf", "sunum_taslak.pptx", "maas_tablosu.xlsx", "sozlesme_v2.docx",
              "logo_final.png", "toplanti_notu.txt", "proje_plani.md", "fatura_ekim.pdf"]
FOLDERS = ["arsiv", "paylasilan", "finans", "projeler"]
NEW_FOLDERS = ["arsiv_2026", "eski_raporlar", "musteri_dosyalari", "yedek"]
NOTE_TITLES = ["Alisveris listesi", "Kitap onerileri", "Tatil plani", "Toplanti ozeti",
               "Fikirler", "Spor programi", "Tarifler", "Okunacaklar"]
SONGS = [("Yalniz Gece", "Mavi Deniz"), ("Ruzgar", "Kuzey"), ("Sonbahar", "Ela Kara"),
         ("Uzak Sehir", "Mavi Deniz"), ("Isik", "Kuzey"), ("Dalga", "Ozan Tas"),
         ("Yol Sarkisi", "Ela Kara"), ("Gokyuzu", "Ozan Tas")]
PLAYLIST_NAMES = ["Calisma", "Spor", "Yolculuk", "Sakin", "Parti"]
DATES = [f"2026-12-{d:02d}" for d in range(1, 29)]
TIMES = ["09:00", "10:30", "13:00", "14:30", "16:00", "18:00"]
TAGS = ["onemli", "is", "kisisel", "acil", "fikir"]
ADDRESSES = ["Ataturk Cad. No:12 Kadikoy Istanbul", "Kizilay Mah. 5. Sok. No:3 Ankara",
             "Alsancak Kordon No:44 Izmir", "Lara Yolu No:8 Antalya"]


def _seed(*parts: Any) -> int:
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:12], 16)


# ---------------------------------------------------------------------------
# World generation
# ---------------------------------------------------------------------------

def make_world(rng: random.Random) -> dict[str, Any]:
    customers, orders, payments = {}, {}, {}
    names = rng.sample([(f, l) for f in FIRST for l in LAST], 6)
    for i, (f, l) in enumerate(names):
        cid = f"C{i + 1}"
        customers[cid] = {"email": f"{f}.{l}@example.com", "name": f"{f.title()} {l.title()}",
                          "loyalty_points": rng.randrange(0, 500, 10), "status": "active",
                          "password_reset": False}
    products = {f"P{i + 1}": {"name": n, "price": rng.randrange(150, 3000, 50)}
                for i, n in enumerate(PRODUCTS)}
    statuses = ["processing", "processing", "shipped", "delivered", "cancelled"]
    for _ in range(12):
        oid = str(rng.randrange(1000, 9000))
        while oid in orders:
            oid = str(rng.randrange(1000, 9000))
        pid = rng.choice(list(products))
        qty = rng.randint(1, 3)
        st = rng.choice(statuses)
        orders[oid] = {"customer_id": rng.choice(list(customers)), "status": st,
                       "items": [{"product_id": pid, "qty": qty}],
                       "total": products[pid]["price"] * qty, "address": rng.choice(ADDRESSES),
                       "eta_days": rng.randint(1, 5)}
        payments[oid] = {"amount": products[pid]["price"] * qty, "refunded": False}
    senders = rng.sample([f"{f}@firma.com" for f in FIRST], 8)
    emails = {f"M{i + 1}": {"from": senders[i], "to": "ben@example.com",
                            "subject": EMAIL_SUBJECTS[i], "body": f"{EMAIL_SUBJECTS[i]} hakkinda detaylar.",
                            "folder": "inbox"} for i in range(8)}
    ev_dates = rng.sample(DATES, 6)
    events = {f"E{i + 1}": {"title": EVENT_TITLES[i], "date": ev_dates[i], "time": rng.choice(TIMES),
                            "attendees": [], "status": "active"} for i in range(6)}
    files = {f"{rng.choice(['belgeler', 'masaustu', 'indirilenler'])}/{n}":
             {"content": f"{n} icerigi", "shared_with": []} for n in FILE_NAMES}
    flights = {}
    for _ in range(14):
        o, d = rng.sample(CITIES, 2)
        dt = rng.choice(DATES)
        for _k in range(rng.randint(2, 3)):
            fid = f"TK{rng.randrange(100, 999)}"
            while fid in flights:
                fid = f"TK{rng.randrange(100, 999)}"
            flights[fid] = {"origin": o, "destination": d, "date": dt,
                            "price": rng.randrange(800, 4000, 25), "dep": rng.choice(TIMES)}
    hotels = {}
    for c in CITIES:
        for dt in rng.sample(DATES, 4):
            for _k in range(2):
                hid = f"H{len(hotels) + 1}"
                hotels[hid] = {"city": c, "date": dt, "name": f"{c} Otel {len(hotels) + 1}",
                               "price": rng.randrange(900, 5000, 100)}
    bookings = {f"R{rng.randrange(10000, 99999)}": {"kind": "flight", "ref": rng.choice(list(flights)),
                                                    "status": "confirmed"} for _ in range(4)}
    notes = {f"N{i + 1}": {"title": t, "content": f"{t} detaylari", "tags": []}
             for i, t in enumerate(rng.sample(NOTE_TITLES, 5))}
    songs = {f"S{i + 1}": {"title": t, "artist": a} for i, (t, a) in enumerate(SONGS)}
    playlists = {f"PL{i + 1}": {"name": n, "songs": []} for i, n in enumerate(rng.sample(PLAYLIST_NAMES, 2))}
    weather = {c: {"temp": rng.randint(-3, 30), "condition": rng.choice(["gunesli", "yagmurlu", "bulutlu", "karli"]),
                   "forecast": [rng.choice(["gunesli", "yagmurlu", "bulutlu"]) for _ in range(7)],
                   "aqi": rng.randint(15, 160)} for c in CITIES}
    rates = {"TRY": 1.0, "USD": 41.5, "EUR": 48.2, "GBP": 55.1}
    return {"customers": customers, "orders": orders, "payments": payments, "products": products,
            "emails": emails, "outbox": [], "events": events, "files": files, "folders": list(FOLDERS),
            "flights": flights, "hotels": hotels, "bookings": bookings, "notes": notes, "songs": songs,
            "playlists": playlists, "player": {"now_playing": None, "volume": 50},
            "weather": weather, "rates": rates, "reads": [], "_counters": {}}


# ---------------------------------------------------------------------------
# Family definitions
# ---------------------------------------------------------------------------
# A family's ``build(world, rng)`` returns (slots, gold_steps) where gold steps
# may reference ids that are only known after earlier steps run; such args are
# given as callables taking the result list.

Step = tuple[str, dict[str, Any] | Callable[[list[dict]], dict[str, Any]]]


@dataclass
class Family:
    name: str
    domain: str
    templates: list[str]
    build: Callable[[dict, random.Random], tuple[dict, list[Step]]]


def _cust_order(w, rng, statuses):
    cands = [(oid, o) for oid, o in w["orders"].items() if o["status"] in statuses]
    if not cands:  # force one order into a usable status
        oid = sorted(w["orders"])[0]
        w["orders"][oid]["status"] = statuses[0]
        cands = [(oid, w["orders"][oid])]
    oid, o = rng.choice(cands)
    return o["customer_id"], w["customers"][o["customer_id"]]["email"], oid


def _ecom_prefix(w, rng, statuses):
    cid, email, oid = _cust_order(w, rng, statuses)
    return ({"email": email, "order_id": oid, "cid": cid},
            [("find_customer", {"email": email}), ("get_order", {"order_id": oid})])


def b_ecom_cancel_refund(w, rng):
    s, st = _ecom_prefix(w, rng, ["processing", "shipped"])
    return s, st + [("cancel_order", {"order_id": s["order_id"]}), ("issue_refund", {"order_id": s["order_id"]})]


def b_ecom_track(w, rng):
    s, st = _ecom_prefix(w, rng, ["processing", "shipped"])
    return s, st + [("track_shipment", {"order_id": s["order_id"]})]


def b_ecom_address(w, rng):
    s, st = _ecom_prefix(w, rng, ["processing"])
    s["address"] = rng.choice(ADDRESSES)
    return s, st + [("change_shipping_address", {"order_id": s["order_id"], "address": s["address"]})]


def b_ecom_place(w, rng):
    cid = rng.choice(list(w["customers"]))
    pid = rng.choice(list(w["products"]))
    s = {"email": w["customers"][cid]["email"], "product": w["products"][pid]["name"], "qty": rng.randint(1, 4)}
    return s, [("find_customer", {"email": s["email"]}), ("search_products", {"query": s["product"]}),
               ("place_order", {"customer_id": cid, "product_id": pid, "quantity": s["qty"]})]


def b_ecom_refund_cancelled(w, rng):
    s, st = _ecom_prefix(w, rng, ["cancelled"])
    return s, st + [("issue_refund", {"order_id": s["order_id"]})]


def b_ecom_cancel_email(w, rng):
    s, st = _ecom_prefix(w, rng, ["processing", "shipped"])
    return s, st + [("cancel_order", {"order_id": s["order_id"]}),
                    ("send_email", {"to": s["email"], "subject": f"Siparis {s['order_id']} iptal edildi",
                                    "body": "Siparisiniz iptal edilmistir."})]


def _acct(w, rng):
    cid = rng.choice(list(w["customers"]))
    email = w["customers"][cid]["email"]
    return cid, {"email": email}, [("find_customer", {"email": email}),
                                   ("get_customer_profile", {"customer_id": cid})]


def b_acct_profile(w, rng):
    _, s, st = _acct(w, rng)
    return s, st


def b_acct_update_email(w, rng):
    cid, s, st = _acct(w, rng)
    s["new_email"] = f"{rng.choice(FIRST)}.yeni{rng.randint(1, 99)}@example.com"
    return s, st + [("update_email", {"customer_id": cid, "new_email": s["new_email"]})]


def b_acct_reset(w, rng):
    cid, s, st = _acct(w, rng)
    return s, st + [("reset_password", {"customer_id": cid})]


def b_acct_points(w, rng):
    cid, s, st = _acct(w, rng)
    s["points"] = rng.choice([50, 100, 150, 200, 250])
    return s, st + [("add_loyalty_points", {"customer_id": cid, "points": s["points"]})]


def b_acct_close(w, rng):
    cid, s, st = _acct(w, rng)
    return s, st + [("close_account", {"customer_id": cid})]


def b_acct_reset_notify(w, rng):
    cid, s, st = _acct(w, rng)
    return s, st + [("reset_password", {"customer_id": cid}),
                    ("send_email", {"to": s["email"], "subject": "Sifre sifirlama",
                                    "body": "Sifreniz sifirlandi."})]


def _mail(w, rng):
    eid = rng.choice(list(w["emails"]))
    e = w["emails"][eid]
    by_sender = rng.random() < 0.5
    q = e["from"].split("@")[0] if by_sender else e["subject"]
    return eid, {"query": q, "subject": e["subject"], "sender": e["from"]}, [("search_email", {"query": q})]


def b_mail_delete(w, rng):
    eid, s, st = _mail(w, rng)
    return s, st + [("delete_email", {"email_id": eid})]


def b_mail_read(w, rng):
    eid, s, st = _mail(w, rng)
    return s, st + [("read_email", {"email_id": eid})]


def b_mail_reply(w, rng):
    eid, s, st = _mail(w, rng)
    return s, st + [("reply_email", {"email_id": eid, "body": "Tesekkurler, aldim."})]


def b_mail_forward(w, rng):
    eid, s, st = _mail(w, rng)
    s["to"] = f"{rng.choice(FIRST)}@firma.com"
    return s, st + [("forward_email", {"email_id": eid, "to": s["to"]})]


def b_mail_send(w, rng):
    s = {"to": f"{rng.choice(FIRST)}@firma.com", "subject": rng.choice(EMAIL_SUBJECTS).title()}
    return s, [("send_email", {"to": s["to"], "subject": s["subject"], "body": "Merhaba, bilginize."})]


def b_mail_to_note(w, rng):
    eid, s, st = _mail(w, rng)
    s["title"] = f"{s['subject'].title()} ozeti"
    return s, st + [("read_email", {"email_id": eid}),
                    ("create_note", {"title": s["title"], "content": "e-posta ozeti"})]


def _event(w, rng):
    evid = rng.choice(list(w["events"]))
    e = w["events"][evid]
    return evid, {"date": e["date"], "title": e["title"]}, [("list_events", {"date": e["date"]})]


def b_cal_create(w, rng):
    s = {"title": rng.choice(EVENT_TITLES), "date": rng.choice(DATES), "time": rng.choice(TIMES)}
    return s, [("create_calendar_event", dict(s))]


def b_cal_list(w, rng):
    _, s, st = _event(w, rng)
    return s, st


def b_cal_cancel(w, rng):
    evid, s, st = _event(w, rng)
    return s, st + [("cancel_event", {"event_id": evid})]


def b_cal_reschedule(w, rng):
    evid, s, st = _event(w, rng)
    s["new_date"], s["new_time"] = rng.choice(DATES), rng.choice(TIMES)
    return s, st + [("reschedule_event", {"event_id": evid, "date": s["new_date"], "time": s["new_time"]})]


def b_cal_invite(w, rng):
    evid, s, st = _event(w, rng)
    s["email"] = f"{rng.choice(FIRST)}@firma.com"
    return s, st + [("invite_attendee", {"event_id": evid, "email": s["email"]})]


def b_cal_weather_event(w, rng):
    s = {"city": rng.choice(CITIES), "title": rng.choice(["Piknik", "Bisiklet turu", "Acik hava konseri"]),
         "date": rng.choice(DATES), "time": rng.choice(TIMES)}
    return s, [("get_weather", {"city": s["city"]}),
               ("create_calendar_event", {"title": s["title"], "date": s["date"], "time": s["time"]})]


def _file(w, rng):
    path = rng.choice(list(w["files"]))
    name = path.split("/")[-1]
    q = name.split(".")[0]
    return path, {"name": name, "query": q}, [("search_files", {"query": q})]


def b_file_move(w, rng):
    p, s, st = _file(w, rng)
    s["folder"] = rng.choice(FOLDERS)
    return s, st + [("move_file", {"path": p, "dest_folder": s["folder"]})]


def b_file_move_new(w, rng):
    p, s, st = _file(w, rng)
    s["folder"] = rng.choice(NEW_FOLDERS)
    return s, st + [("create_folder", {"path": s["folder"]}), ("move_file", {"path": p, "dest_folder": s["folder"]})]


def b_file_delete(w, rng):
    p, s, st = _file(w, rng)
    return s, st + [("delete_file", {"path": p})]


def b_file_read(w, rng):
    p, s, st = _file(w, rng)
    return s, st + [("read_file", {"path": p})]


def b_file_share(w, rng):
    p, s, st = _file(w, rng)
    s["email"] = f"{rng.choice(FIRST)}@firma.com"
    return s, st + [("share_file", {"path": p, "email": s["email"]})]


def b_file_share_notify(w, rng):
    p, s, st = _file(w, rng)
    s["email"] = f"{rng.choice(FIRST)}@firma.com"
    return s, st + [("share_file", {"path": p, "email": s["email"]}),
                    ("send_email", {"to": s["email"], "subject": f"{s['name']} paylasildi",
                                    "body": "Dosyayi seninle paylastim."})]


def _flight(w, rng):
    fid = rng.choice(list(w["flights"]))
    f = w["flights"][fid]
    group = [k for k, g in w["flights"].items()
             if (g["origin"], g["destination"], g["date"]) == (f["origin"], f["destination"], f["date"])]
    cheapest = min(group, key=lambda k: (w["flights"][k]["price"], k))
    s = {"origin": f["origin"], "destination": f["destination"], "date": f["date"]}
    return cheapest, s, [("search_flights", dict(s))]


def b_trv_search(w, rng):
    _, s, st = _flight(w, rng)
    return s, st


def b_trv_book_flight(w, rng):
    fid, s, st = _flight(w, rng)
    return s, st + [("book_flight", {"flight_id": fid})]


def b_trv_cancel_booking(w, rng):
    bid = rng.choice(list(w["bookings"]))
    return {"booking_id": bid}, [("get_booking", {"booking_id": bid}), ("cancel_booking", {"booking_id": bid})]


def _hotel(w, rng, city=None):
    cands = [k for k, h in w["hotels"].items() if city is None or h["city"] == city]
    hid = rng.choice(cands)
    h = w["hotels"][hid]
    group = [k for k, g in w["hotels"].items() if g["city"] == h["city"] and g["date"] == h["date"]]
    cheapest = min(group, key=lambda k: (w["hotels"][k]["price"], k))
    return cheapest, {"city": h["city"], "hdate": h["date"], "nights": rng.randint(1, 4)}


def b_trv_book_hotel(w, rng):
    hid, s = _hotel(w, rng)
    return s, [("search_hotels", {"city": s["city"], "date": s["hdate"]}),
               ("book_hotel", {"hotel_id": hid, "nights": s["nights"]})]


def b_trv_flight_hotel(w, rng):
    fid, s, st = _flight(w, rng)
    # make sure the destination has a hotel on the flight date
    hid = f"H{len(w['hotels']) + 1}"
    w["hotels"][hid] = {"city": s["destination"], "date": s["date"], "name": f"{s['destination']} Merkez Otel",
                        "price": 1000}
    s["nights"] = rng.randint(1, 4)
    hid2, _ = hid, None
    group = [k for k, g in w["hotels"].items() if g["city"] == s["destination"] and g["date"] == s["date"]]
    hid2 = min(group, key=lambda k: (w["hotels"][k]["price"], k))
    return s, st + [("book_flight", {"flight_id": fid}),
                    ("search_hotels", {"city": s["destination"], "date": s["date"]}),
                    ("book_hotel", {"hotel_id": hid2, "nights": s["nights"]})]


def b_trv_weather_flight(w, rng):
    fid, s, st = _flight(w, rng)
    return s, [("get_forecast", {"city": s["destination"], "days": 3})] + st + [("book_flight", {"flight_id": fid})]


def _note(w, rng):
    nid = rng.choice(list(w["notes"]))
    t = w["notes"][nid]["title"]
    return nid, {"title": t}, [("search_notes", {"query": t})]


def b_note_create(w, rng):
    s = {"title": f"{rng.choice(['Haftalik', 'Gunluk', 'Aylik'])} {rng.choice(['hedefler', 'gorevler', 'harcamalar'])}"}
    return s, [("create_note", {"title": s["title"], "content": "maddeler"})]


def b_note_append(w, rng):
    nid, s, st = _note(w, rng)
    s["text"] = rng.choice(["sut al", "faturalari ode", "kitap iade et"])
    return s, st + [("append_note", {"note_id": nid, "content": s["text"]})]


def b_note_delete(w, rng):
    nid, s, st = _note(w, rng)
    return s, st + [("delete_note", {"note_id": nid})]


def b_note_tag(w, rng):
    nid, s, st = _note(w, rng)
    s["tag"] = rng.choice(TAGS)
    return s, st + [("tag_note", {"note_id": nid, "tag": s["tag"]})]


def b_note_create_tag(w, rng):
    s = {"title": f"{rng.choice(['Proje', 'Ev', 'Okul'])} {rng.choice(['fikirleri', 'isleri', 'listesi'])}",
         "tag": rng.choice(TAGS)}
    return s, [("create_note", {"title": s["title"], "content": "icerik"}),
               ("tag_note", {"note_id": lambda r: r[0]["note_id"], "tag": s["tag"]})]


def b_note_calc(w, rng):
    a, b = rng.randint(12, 99), rng.randint(3, 40)
    s = {"expr": f"{a}*{b}", "title": f"Hesap {a}x{b}"}
    return s, [("calculate", {"expression": s["expr"]}), ("create_note", {"title": s["title"], "content": str(a * b)})]


def _song(w, rng):
    sid = rng.choice(list(w["songs"]))
    return sid, {"song": w["songs"][sid]["title"]}, [("search_songs", {"query": w["songs"][sid]["title"]})]


def b_mus_play(w, rng):
    sid, s, st = _song(w, rng)
    return s, st + [("play_song", {"song_id": sid})]


def b_mus_volume(w, rng):
    s = {"level": rng.choice([10, 20, 35, 60, 80])}
    return s, [("set_volume", {"level": s["level"]})]


def b_mus_new_playlist_add(w, rng):
    sid, s, st = _song(w, rng)
    s["playlist"] = rng.choice(["Kosu", "Odak", "Sabah", "Gece"])
    return s, [("create_playlist", {"name": s["playlist"]})] + st + [
        ("add_to_playlist", {"playlist_id": lambda r: r[0]["playlist_id"], "song_id": sid})]


def b_mus_add_existing(w, rng):
    sid, s, st = _song(w, rng)
    plid = rng.choice(list(w["playlists"]))
    s["playlist"] = w["playlists"][plid]["name"]
    return s, [("list_playlists", {})] + st + [("add_to_playlist", {"playlist_id": plid, "song_id": sid})]


def b_mus_play_volume(w, rng):
    sid, s, st = _song(w, rng)
    s["level"] = rng.choice([25, 40, 70, 90])
    return s, st + [("play_song", {"song_id": sid}), ("set_volume", {"level": s["level"]})]


def b_mus_create_playlist(w, rng):
    s = {"playlist": rng.choice(["Yaz hitleri", "Klasikler", "Hafta sonu", "Ders calisma"])}
    return s, [("create_playlist", {"name": s["playlist"]})]


def b_wx_current(w, rng):
    s = {"city": rng.choice(CITIES)}
    return s, [("get_weather", {"city": s["city"]})]


def b_wx_forecast(w, rng):
    s = {"city": rng.choice(CITIES), "days": rng.randint(2, 7)}
    return s, [("get_forecast", {"city": s["city"], "days": s["days"]})]


def b_wx_air(w, rng):
    s = {"city": rng.choice(CITIES)}
    return s, [("get_air_quality", {"city": s["city"]})]


def b_wx_compare(w, rng):
    c1, c2 = rng.sample(CITIES, 2)
    return {"c1": c1, "c2": c2}, [("get_weather", {"city": c1}), ("get_weather", {"city": c2})]


def b_wx_forecast_email(w, rng):
    s = {"city": rng.choice(CITIES), "days": rng.randint(2, 5), "to": f"{rng.choice(FIRST)}@firma.com"}
    return s, [("get_forecast", {"city": s["city"], "days": s["days"]}),
               ("send_email", {"to": s["to"], "subject": f"{s['city']} hava tahmini", "body": "tahmin"})]


def b_wx_weather_air(w, rng):
    s = {"city": rng.choice(CITIES)}
    return s, [("get_weather", {"city": s["city"]}), ("get_air_quality", {"city": s["city"]})]


def b_calc_basic(w, rng):
    a, b, c = rng.randint(10, 500), rng.randint(2, 30), rng.randint(1, 99)
    s = {"expr": f"{a}*{b}+{c}"}
    return s, [("calculate", {"expression": s["expr"]})]


def b_calc_currency(w, rng):
    f, t = rng.sample(["USD", "EUR", "GBP", "TRY"], 2)
    s = {"amount": rng.choice([50, 120, 300, 750, 1000]), "from": f, "to": t}
    return s, [("convert_currency", {"amount": s["amount"], "from_currency": f, "to_currency": t})]


def b_calc_units(w, rng):
    f, t = rng.choice([("km", "mile"), ("kg", "lb"), ("m", "ft"), ("l", "gal")])
    s = {"value": rng.choice([5, 12, 42, 100]), "from": f, "to": t}
    return s, [("convert_units", {"value": s["value"], "from_unit": f, "to_unit": t})]


def b_calc_percent(w, rng):
    s = {"value": rng.choice([250, 480, 1200, 3600]), "percent": rng.choice([8, 15, 18, 20, 35])}
    return s, [("percentage", {"value": s["value"], "percent": s["percent"]})]


def b_calc_currency_percent(w, rng):
    s = {"amount": rng.choice([100, 200, 500]), "from": rng.choice(["USD", "EUR"]),
         "percent": rng.choice([10, 18, 20])}
    v = round(s["amount"] * w["rates"][s["from"]] / w["rates"]["TRY"], 2)
    return s, [("convert_currency", {"amount": s["amount"], "from_currency": s["from"], "to_currency": "TRY"}),
               ("percentage", {"value": v, "percent": s["percent"]})]


def b_calc_order_currency(w, rng):
    s, st = _ecom_prefix(w, rng, ["processing", "shipped", "delivered"])
    total = w["orders"][s["order_id"]]["total"]
    return s, st + [("convert_currency", {"amount": total, "from_currency": "TRY", "to_currency": "USD"})]


FAMILIES: list[Family] = [
    # ecommerce
    Family("ecom_cancel_refund", "ecommerce", [
        "{email} musterisinin {order_id} numarali teslim edilmemis siparisini iptal et ve ucretini iade et.",
        "{order_id} nolu siparisi iptal edip parasini geri ode. Musteri e-postasi: {email}."], b_ecom_cancel_refund),
    Family("ecom_track", "ecommerce", [
        "{email} adresli musterinin {order_id} numarali siparisi nerede? Kargo durumunu ogren.",
        "Musteri ({email}) {order_id} siparisinin ne zaman gelecegini soruyor, kargoyu takip et."], b_ecom_track),
    Family("ecom_address", "ecommerce", [
        "{email} musterisinin {order_id} numarali siparisinin teslimat adresini '{address}' olarak degistir.",
        "Siparis {order_id} icin adres guncellemesi: yeni adres '{address}'. Musteri: {email}."], b_ecom_address),
    Family("ecom_place", "ecommerce", [
        "{email} musterisi adina {qty} adet '{product}' siparisi olustur.",
        "Musteri {email} icin '{product}' urununden {qty} tane satin al."], b_ecom_place),
    Family("ecom_refund_cancelled", "ecommerce", [
        "{email} musterisinin {order_id} numarali siparisi zaten iptal edilmis ama para iadesi yapilmamis; iadeyi yap.",
        "Iptal edilmis {order_id} siparisinin ucretini iade et (musteri {email})."], b_ecom_refund_cancelled),
    Family("ecom_cancel_email", "ecommerce", [
        "{email} musterisinin {order_id} siparisini iptal et ve musteriye iptali bildiren bir e-posta gonder.",
        "Siparis {order_id}'i iptal et, sonra {email} adresine iptal bilgisini mail at."], b_ecom_cancel_email),
    # account
    Family("acct_profile", "account", [
        "{email} e-postali musterinin profil bilgilerini getir.",
        "Musteri {email} hesabinin detaylarini (isim, puan, durum) goster."], b_acct_profile),
    Family("acct_update_email", "account", [
        "{email} musterisinin e-posta adresini {new_email} olarak guncelle.",
        "Musteri {email} artik {new_email} adresini kullanacak; hesabini guncelle."], b_acct_update_email),
    Family("acct_reset", "account", [
        "{email} musterisi sifresini unutmus, sifresini sifirla.",
        "Musteri {email} hesabina giremiyor; sifre sifirlama yap."], b_acct_reset),
    Family("acct_points", "account", [
        "{email} musterisinin hesabina {points} sadakat puani ekle.",
        "Musteri {email} icin {points} bonus puan tanimla."], b_acct_points),
    Family("acct_close", "account", [
        "{email} musterisi hesabini kapatmak istiyor, hesabi kapat.",
        "Musteri {email} uyeligini sonlandirmak istiyor; hesabini kalici olarak kapat."], b_acct_close),
    Family("acct_reset_notify", "account", [
        "{email} musterisinin sifresini sifirla ve kendisine bilgilendirme e-postasi gonder.",
        "Musteri {email} icin sifre sifirla, sonra ayni adrese bilgi maili at."], b_acct_reset_notify),
    # email
    Family("mail_delete", "email", [
        "Gelen kutusunda '{query}' ile ilgili e-postayi bul ve sil.",
        "'{query}' aramasiyla bulunan maili cop kutusuna tasi."], b_mail_delete),
    Family("mail_read", "email", [
        "'{query}' ile ilgili e-postayi bul ve icerigini oku.",
        "Gelen kutusundaki '{query}' mailinde ne yaziyor? Ac ve oku."], b_mail_read),
    Family("mail_reply", "email", [
        "'{query}' ile ilgili e-postayi bul ve gondericisine aldigini belirten bir yanit yaz.",
        "'{query}' mailine 'tesekkurler, aldim' diye cevap ver."], b_mail_reply),
    Family("mail_forward", "email", [
        "'{query}' ile ilgili e-postayi {to} adresine ilet.",
        "'{query}' mailini bul ve {to} kisisine forward et."], b_mail_forward),
    Family("mail_send", "email", [
        "{to} adresine '{subject}' konulu bir e-posta gonder.",
        "{to} kisisine konusu '{subject}' olan kisa bir mail yaz ve gonder."], b_mail_send),
    Family("mail_to_note", "email", [
        "'{query}' ile ilgili e-postayi bul, oku ve icerigini '{title}' baslikli bir nota kaydet.",
        "'{query}' mailini okuyup ozetini '{title}' adli yeni bir not olarak sakla."], b_mail_to_note),
    # calendar
    Family("cal_create", "calendar", [
        "{date} tarihinde saat {time} icin '{title}' adli bir takvim etkinligi olustur.",
        "Takvime {date} {time}'da '{title}' ekle."], b_cal_create),
    Family("cal_list", "calendar", [
        "{date} tarihinde takvimimde neler var? Etkinlikleri listele.",
        "{date} gunku programimi goster."], b_cal_list),
    Family("cal_cancel", "calendar", [
        "{date} tarihindeki '{title}' etkinligini iptal et.",
        "{date} gunu olan '{title}' toplantisini takvimden kaldir."], b_cal_cancel),
    Family("cal_reschedule", "calendar", [
        "{date} tarihindeki '{title}' etkinligini {new_date} saat {new_time}'a ertele.",
        "'{title}' ({date}) toplantisini {new_date} {new_time} olarak yeniden planla."], b_cal_reschedule),
    Family("cal_invite", "calendar", [
        "{date} tarihindeki '{title}' etkinligine {email} adresini davet et.",
        "{email} kisisini {date} gunku '{title}' toplantisina katilimci olarak ekle."], b_cal_invite),
    Family("cal_weather_event", "calendar", [
        "{city} icin hava durumuna bak, sonra {date} saat {time} icin '{title}' etkinligi olustur.",
        "Once {city} havasini kontrol et; ardindan takvime {date} {time} '{title}' ekle."], b_cal_weather_event),
    # files
    Family("file_move", "files", [
        "'{name}' dosyasini bul ve '{folder}' klasorune tasi.",
        "{name} adli dosyayi {folder} klasorune koy."], b_file_move),
    Family("file_move_new", "files", [
        "'{folder}' adinda yeni bir klasor olustur ve '{name}' dosyasini oraya tasi.",
        "{name} dosyasi icin {folder} isimli klasor ac ve dosyayi icine al."], b_file_move_new),
    Family("file_delete", "files", [
        "'{name}' dosyasini bul ve sil.",
        "Artik gerek olmayan {name} dosyasini kaldir."], b_file_delete),
    Family("file_read", "files", [
        "'{name}' dosyasini bul ve icerigini oku.",
        "{name} dosyasinda ne yaziyor? Ac ve goster."], b_file_read),
    Family("file_share", "files", [
        "'{name}' dosyasini {email} ile paylas.",
        "{email} kisisine {name} dosyasina erisim ver."], b_file_share),
    Family("file_share_notify", "files", [
        "'{name}' dosyasini {email} ile paylas ve ona dosyayi paylastigini bildiren bir e-posta gonder.",
        "{name} dosyasini {email} kisisiyle paylasip haber vermek icin mail at."], b_file_share_notify),
    # travel
    Family("trv_search", "travel", [
        "{date} tarihinde {origin}'dan {destination}'a giden ucuslari ara.",
        "{origin} - {destination} arasi {date} ucuslarini listele."], b_trv_search),
    Family("trv_book_flight", "travel", [
        "{date} tarihinde {origin}'dan {destination}'a giden en ucuz ucusu bul ve rezervasyon yap.",
        "{origin} -> {destination}, {date}: en uygun fiyatli ucusa bilet al."], b_trv_book_flight),
    Family("trv_cancel_booking", "travel", [
        "{booking_id} numarali seyahat rezervasyonunu iptal et.",
        "Rezervasyon {booking_id}'i getir ve iptal et."], b_trv_cancel_booking),
    Family("trv_book_hotel", "travel", [
        "{city}'da {hdate} giris tarihli en ucuz oteli bul ve {nights} gece icin rezervasyon yap.",
        "{hdate} tarihinde {city} icin en uygun otelde {nights} gecelik yer ayir."], b_trv_book_hotel),
    Family("trv_flight_hotel", "travel", [
        "{date} tarihinde {origin}'dan {destination}'a en ucuz ucusu ayirt, sonra {destination}'da ayni tarih icin en ucuz otelde {nights} gece rezervasyon yap.",
        "{origin}->{destination} {date} en ucuz ucus + {destination}'da {nights} gece en ucuz otel: ikisini de rezerve et."], b_trv_flight_hotel),
    Family("trv_weather_flight", "travel", [
        "{destination} icin 3 gunluk hava tahminine bak, sonra {date} tarihinde {origin}'dan {destination}'a en ucuz ucusu rezerve et.",
        "Once {destination}'nin 3 gunluk tahminini kontrol et; ardindan {origin}->{destination} {date} en ucuz bileti al."], b_trv_weather_flight),
    # notes
    Family("note_create", "notes", [
        "'{title}' baslikli yeni bir not olustur.",
        "Notlarima '{title}' adinda bir not ekle."], b_note_create),
    Family("note_append", "notes", [
        "'{title}' notunu bul ve sonuna '{text}' ekle.",
        "'{title}' notuma '{text}' maddesini yaz."], b_note_append),
    Family("note_delete", "notes", [
        "'{title}' notunu bul ve sil.",
        "Artik gerekmeyen '{title}' notunu kaldir."], b_note_delete),
    Family("note_tag", "notes", [
        "'{title}' notunu '{tag}' etiketiyle isaretle.",
        "'{title}' notuna '{tag}' etiketi ekle."], b_note_tag),
    Family("note_create_tag", "notes", [
        "'{title}' baslikli bir not olustur ve '{tag}' etiketi ekle.",
        "Yeni '{title}' notu ac, '{tag}' olarak etiketle."], b_note_create_tag),
    Family("note_calc", "notes", [
        "{expr} islemini hesapla ve sonucu '{title}' baslikli bir nota yaz.",
        "{expr} kac eder? Hesapla ve sonucu '{title}' notu olarak kaydet."], b_note_calc),
    # music
    Family("mus_play", "music", [
        "'{song}' sarkisini cal.",
        "Bana '{song}' parcasini ac."], b_mus_play),
    Family("mus_volume", "music", [
        "Ses seviyesini {level} yap.",
        "Muzik sesini {level} seviyesine ayarla."], b_mus_volume),
    Family("mus_new_playlist_add", "music", [
        "'{playlist}' adinda yeni bir calma listesi olustur ve '{song}' sarkisini ekle.",
        "Yeni '{playlist}' listesi ac, icine '{song}' koy."], b_mus_new_playlist_add),
    Family("mus_add_existing", "music", [
        "Mevcut '{playlist}' calma listeme '{song}' sarkisini ekle.",
        "'{song}' parcasini var olan '{playlist}' listesine at."], b_mus_add_existing),
    Family("mus_play_volume", "music", [
        "'{song}' sarkisini cal ve sesi {level} yap.",
        "'{song}' parcasini ac, ses seviyesini {level}'e getir."], b_mus_play_volume),
    Family("mus_create_playlist", "music", [
        "'{playlist}' adinda bos bir calma listesi olustur.",
        "Yeni bir '{playlist}' calma listesi ac."], b_mus_create_playlist),
    # weather
    Family("wx_current", "weather", [
        "{city}'da su an hava nasil?",
        "{city} icin guncel hava durumunu getir."], b_wx_current),
    Family("wx_forecast", "weather", [
        "{city} icin {days} gunluk hava tahminini getir.",
        "Onumuzdeki {days} gun {city}'da hava nasil olacak?"], b_wx_forecast),
    Family("wx_air", "weather", [
        "{city}'da hava kalitesi nasil?",
        "{city} icin hava kirliligi indeksini ogren."], b_wx_air),
    Family("wx_compare", "weather", [
        "{c1} ve {c2} sehirlerinin guncel hava durumlarini karsilastir.",
        "Su an {c1} mi daha sicak {c2} mi? Ikisinin de havasina bak."], b_wx_compare),
    Family("wx_forecast_email", "weather", [
        "{city} icin {days} gunluk hava tahminini al ve {to} adresine e-posta ile gonder.",
        "{to} kisisine {city}'nin {days} gunluk tahminini mail at."], b_wx_forecast_email),
    Family("wx_weather_air", "weather", [
        "{city}'nin hem guncel havasini hem de hava kalitesini kontrol et.",
        "{city}'da disari cikmak icin hava ve hava kalitesi uygun mu? Ikisine de bak."], b_wx_weather_air),
    # calculator
    Family("calc_basic", "calculator", [
        "{expr} isleminin sonucunu hesapla.",
        "{expr} kac eder?"], b_calc_basic),
    Family("calc_currency", "calculator", [
        "{amount} {from} kac {to} eder?",
        "{amount} {from} tutarini {to}'ye cevir."], b_calc_currency),
    Family("calc_units", "calculator", [
        "{value} {from} kac {to} eder?",
        "{value} {from} degerini {to} birimine cevir."], b_calc_units),
    Family("calc_percent", "calculator", [
        "{value} sayisinin yuzde {percent}'i kactir?",
        "{value} uzerinden %{percent} hesapla."], b_calc_percent),
    Family("calc_currency_percent", "calculator", [
        "{amount} {from} tutarini TRY'ye cevir ve cikan tutarin yuzde {percent}'ini hesapla.",
        "{amount} {from} kac TL eder? Sonra bu TL tutarinin %{percent}'ini bul."], b_calc_currency_percent),
    Family("calc_order_currency", "calculator", [
        "{email} musterisinin {order_id} numarali siparisinin toplam tutarini USD'ye cevir.",
        "Siparis {order_id} (musteri {email}) kac dolar tutuyor? TL tutarini USD'ye cevir."], b_calc_order_currency),
]

FAMILY_BY_NAME = {f.name: f for f in FAMILIES}


def family_splits(seed: int = SPLIT_SEED) -> dict[str, str]:
    """Assign whole families to splits: per domain 4 train, 1 val, 1 test."""
    out: dict[str, str] = {}
    rng = random.Random(seed)
    by_dom: dict[str, list[str]] = {}
    for f in FAMILIES:
        by_dom.setdefault(f.domain, []).append(f.name)
    for dom in sorted(by_dom):
        names = sorted(by_dom[dom])
        rng.shuffle(names)
        for i, n in enumerate(names):
            out[n] = "train" if i < 4 else ("val" if i == 4 else "test")
    return out


def _difficulty(n: int) -> str:
    return "easy" if n <= 1 else ("medium" if n <= 3 else "hard")


def build_task(fam: Family, idx: int, split: str) -> Task:
    rng = random.Random(_seed(fam.name, idx))
    world = make_world(rng)
    slots, steps = fam.build(world, rng)
    instruction = fam.templates[idx % len(fam.templates)].format(**slots)
    env = SimEnv(world)
    gold: list[GoldStep] = []
    results: list[dict] = []
    for tool, args in steps:
        a = {k: (v(results) if callable(v) else v) for k, v in (args(results) if callable(args) else args).items()}
        res = env.call(tool, a)  # gold must always succeed
        results.append(res)
        gold.append(GoldStep(tool=tool, arguments=a))
    required = [list(r) for r in env.state["reads"]
                if TOOLS[r[0]].informational and r[0] in {g.tool for g in gold}]
    # de-duplicate, keep order
    seen, req = set(), []
    for r in required:
        if tuple(r) not in seen:
            seen.add(tuple(r))
            req.append(r)
    return Task(task_id=f"{fam.name}-{idx}", template_family=fam.name, domain=fam.domain,
                difficulty=_difficulty(len(gold)), split=split, instruction=instruction,
                initial_state=world, gold_sequence=gold, expected_final_state=env.state,
                required_reads=req)


def generate_all() -> list[Task]:
    splits = family_splits()
    return [build_task(f, i, splits[f.name]) for f in FAMILIES for i in range(INSTANCES_PER_FAMILY)]


def write_tasks(data_dir: Path) -> dict[str, int]:
    tasks = generate_all()
    counts = {}
    for split in ("train", "val", "test"):
        rows = [t for t in tasks if t.split == split]
        counts[split] = len(rows)
        with open(data_dir / f"tasks_{split}.jsonl", "w", encoding="utf-8") as fh:
            for t in rows:
                fh.write(t.model_dump_json() + "\n")
    return counts


def load_tasks(data_dir: Path, split: str) -> list[Task]:
    with open(data_dir / f"tasks_{split}.jsonl", encoding="utf-8") as fh:
        return [Task.model_validate_json(line) for line in fh if line.strip()]


def subsample(tasks: list[Task], n: int | None) -> list[Task]:
    """Round-robin over families so a subsample covers as many families as possible."""
    if n is None or n >= len(tasks):
        return tasks
    by_fam: dict[str, list[Task]] = {}
    for t in tasks:
        by_fam.setdefault(t.template_family, []).append(t)
    fams = sorted(by_fam)
    out, i = [], 0
    while len(out) < n:
        f = fams[i % len(fams)]
        j = i // len(fams)
        if j < len(by_fam[f]):
            out.append(by_fam[f][j])
        i += 1
    return out


def instruction_skeleton(text: str) -> str:
    """Instruction with digits, quoted spans and e-mail addresses masked (leakage tests)."""
    import re
    s = re.sub(r"'[^']*'", "'X'", norm_text(text))
    s = re.sub(r"\S+@\S+", "EMAIL", s)
    s = re.sub(r"\d+", "N", s)
    for c in CITIES:
        s = s.replace(norm_text(c), "CITY")
    return s
