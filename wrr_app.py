# wrr_app.py
"""
Warre Republic full app
- sqlite persistence
- daily simulation (only advances missing dates)
- user register/login, balances, invest (pending), gamble
- admin created if ADMIN_PASSWORD env var is set (secure)
"""

import os
from flask import Flask, render_template, request, redirect, session, url_for, jsonify, flash, send_file
import sqlite3
from werkzeug.security import generate_password_hash, check_password_hash
from datetime import date, datetime, timedelta
import numpy as np
import pandas as pd

# ---------- CONFIG ----------
DB = "wrr_full.db"
SECRET_KEY = os.environ.get("WRR_SECRET", "changeme_local_only")
ADMIN_PW = os.environ.get("ADMIN_PASSWORD")  # IMPORTANT: set this in your environment to create admin
START_BALANCES = {"WRR": 10.0, "LC": 25.0, "KP": 50.0}
CURRENCY_RATES_EUR = {"WRR": 50.23, "LC": 20.54, "KP": 5.01}  # EUR per unit
ASSET_START = {"WRR": CURRENCY_RATES_EUR["WRR"], "WRRC": 100.0, "LBC": 75.0, "KSP": 40.0}
CURRENCY_ASSETS = ["WRR", "LC", "KP"]
STOCK_ASSETS = ["WRRC", "LBC", "KSP"]

CURRENCY_SIGMA = 0.008
STOCK_SIGMA = 0.10  # high volatility for stocks
np.random.seed(42)

app = Flask(__name__)
app.secret_key = SECRET_KEY

# simple in-memory event logs (also persisted to DB logs table)
# we will keep a short in-memory list for dashboard display
EVENT_LOGS = []

# ---------- DB HELPERS ----------
def get_conn():
    conn = sqlite3.connect(DB)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_conn()
    c = conn.cursor()
    # users
    c.execute("""
      CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY,
        username TEXT UNIQUE,
        password TEXT,
        is_admin INTEGER DEFAULT 0,
        frozen INTEGER DEFAULT 0,
        last_cashout TEXT
      )
    """)
    # balances
    c.execute("""
      CREATE TABLE IF NOT EXISTS balances (
        user_id INTEGER,
        currency TEXT,
        amount REAL,
        PRIMARY KEY(user_id, currency)
      )
    """)
    # prices
    c.execute("""
      CREATE TABLE IF NOT EXISTS prices (
        asset TEXT,
        dt TEXT,
        price REAL,
        PRIMARY KEY(asset, dt)
      )
    """)
    # investments (actual holdings)
    c.execute("""
      CREATE TABLE IF NOT EXISTS investments (
        id INTEGER PRIMARY KEY,
        user_id INTEGER,
        asset TEXT,
        shares REAL,
        avg_price REAL,
        created_at TEXT
      )
    """)
    # pending investments (applies to next-day simulation)
    c.execute("""
      CREATE TABLE IF NOT EXISTS pending_investments (
        id INTEGER PRIMARY KEY,
        user_id INTEGER,
        asset TEXT,
        amount_eur REAL,
        currency TEXT,
        ts TEXT
      )
    """)
    # transactions
    c.execute("""
      CREATE TABLE IF NOT EXISTS transactions (
        id INTEGER PRIMARY KEY,
        user_id INTEGER,
        type TEXT,
        details TEXT,
        amount REAL,
        currency TEXT,
        ts TEXT
      )
    """)
    # logs (persistent)
    c.execute("""
      CREATE TABLE IF NOT EXISTS logs (
        id INTEGER PRIMARY KEY,
        level TEXT,
        message TEXT,
        ts TEXT
      )
    """)
    conn.commit()
    conn.close()

def log_event_db(level, message):
    conn = get_conn(); c = conn.cursor()
    c.execute("INSERT INTO logs(level, message, ts) VALUES (?, ?, ?)", (level, message, datetime.utcnow().isoformat()))
    conn.commit(); conn.close()
    # also keep in in-memory short list for immediate display
    EVENT_LOGS.insert(0, {"level": level, "message": message, "ts": datetime.utcnow().isoformat()})
    # cap length
    if len(EVENT_LOGS) > 200:
        EVENT_LOGS.pop()

# ---------- USER HELPERS ----------
def create_user(username, password, is_admin=False, starting_balances=None):
    conn = get_conn(); c = conn.cursor()
    hashed = generate_password_hash(password)
    try:
        c.execute("INSERT INTO users(username, password, is_admin) VALUES (?, ?, ?)", (username, hashed, 1 if is_admin else 0))
        uid = c.lastrowid
        sb = starting_balances if starting_balances is not None else START_BALANCES
        for cur, amt in sb.items():
            c.execute("INSERT INTO balances(user_id, currency, amount) VALUES (?, ?, ?)", (uid, cur, float(amt)))
        conn.commit(); conn.close()
        log_event_db("INFO", f"User created: {username} admin={is_admin}")
        return True
    except Exception:
        conn.close()
        return False

def get_user_by_username(username):
    conn = get_conn(); c = conn.cursor()
    c.execute("SELECT * FROM users WHERE username=?", (username,))
    r = c.fetchone(); conn.close(); return r

def get_user(user_id):
    conn = get_conn(); c = conn.cursor()
    c.execute("SELECT * FROM users WHERE id=?", (user_id,))
    r = c.fetchone(); conn.close(); return r

def get_balances(user_id):
    conn = get_conn(); c = conn.cursor()
    c.execute("SELECT currency, amount FROM balances WHERE user_id=?", (user_id,))
    rows = c.fetchall(); conn.close()
    return {r["currency"]: r["amount"] for r in rows}

def set_balance(user_id, currency, amount):
    conn = get_conn(); c = conn.cursor()
    c.execute("INSERT OR REPLACE INTO balances(user_id, currency, amount) VALUES (?, ?, ?)", (user_id, currency, float(amount)))
    conn.commit(); conn.close()

def change_balance(user_id, currency, delta):
    bal = get_balances(user_id)
    current = bal.get(currency, 0.0)
    new = current + delta
    if new < -1e-8:
        return False
    set_balance(user_id, currency, new)
    return True

# ---------- PRICES ----------
def insert_price(asset, dt, price):
    conn = get_conn(); c = conn.cursor()
    c.execute("INSERT OR REPLACE INTO prices(asset, dt, price) VALUES (?, ?, ?)", (asset, dt, float(price)))
    conn.commit(); conn.close()

def get_latest_price(asset):
    conn = get_conn(); c = conn.cursor()
    c.execute("SELECT price FROM prices WHERE asset=? ORDER BY dt DESC LIMIT 1", (asset,))
    r = c.fetchone(); conn.close()
    if r:
        return r["price"]
    return ASSET_START.get(asset, 1.0)

def get_price_series(asset):
    conn = get_conn()
    df = pd.read_sql_query("SELECT * FROM prices WHERE asset=? ORDER BY dt", conn, params=[asset], parse_dates=["dt"])
    conn.close()
    if df.empty:
        return [], []
    return df['dt'].astype(str).tolist(), df['price'].tolist()

# ---------- SIMULATION: only advance missing calendar days ----------
def simulate_for_missing_dates():
    conn = get_conn(); c = conn.cursor()
    c.execute("SELECT dt FROM prices ORDER BY dt DESC LIMIT 1")
    row = c.fetchone()
    if row:
        last_date = datetime.fromisoformat(row['dt']).date()
    else:
        # bootstrap yesterday
        last_date = date.today() - timedelta(days=1)
        for a, s in ASSET_START.items():
            insert_price(a, last_date.isoformat(), float(s))

    today = date.today()
    day = last_date + timedelta(days=1)
    while day <= today:
        prev_day_iso = (day - timedelta(days=1)).isoformat()
        # aggregate pending investments from prev_day (apply them to price movement for 'day')
        conn = get_conn(); c = conn.cursor()
        c.execute("SELECT asset, SUM(amount_eur) as tot FROM pending_investments WHERE ts LIKE ?", (prev_day_iso + "%",))
        rows = c.fetchall()
        investment_impact = {}
        for r in rows:
            if r["tot"] is None: continue
            investment_impact[r["asset"]] = float(r["tot"])
        _simulate_one_day(day.isoformat(), investment_impact)
        # clear applied pending investments older than prev_day
        c.execute("DELETE FROM pending_investments WHERE ts <= ?", (prev_day_iso + "T23:59:59",))
        conn.commit(); conn.close()
        day = day + timedelta(days=1)

def _simulate_one_day(dt_iso, investment_impact):
    prev_wrr = get_latest_price("WRR")
    drift_w = np.random.normal(0.0002, 0.00012)
    shock_w = np.random.normal(0, CURRENCY_SIGMA)
    new_wrr = prev_wrr * np.exp(drift_w + shock_w)
    insert_price("WRR", dt_iso, new_wrr)
    # stocks
    for s in STOCK_ASSETS:
        prev = get_latest_price(s)
        base_drift = np.random.normal(0.0005, 0.0005)
        shock = np.random.normal(0, STOCK_SIGMA)
        impact = 0.0
        invested = investment_impact.get(s, 0.0)
        if invested > 0:
            impact = np.log1p(invested/5000.0) * 0.03
        new = prev * np.exp(base_drift + shock + impact)
        insert_price(s, dt_iso, float(new))
        pct = (new - prev) / prev
        if abs(pct) > 0.12:
            log_event_db("WARN", f"{s} moved {pct*100:.1f}% on {dt_iso}")
    pctw = (new_wrr - prev_wrr) / prev_wrr
    if abs(pctw) > 0.05:
        log_event_db("WARN", f"WRR moved {pctw*100:.1f}% on {dt_iso}")

# ---------- INVESTMENTS / PENDING ----------
def submit_investment(user_id, asset, amount_eur, currency):
    units_needed = amount_eur / CURRENCY_RATES_EUR[currency]
    bal = get_balances(user_id)
    if bal.get(currency, 0.0) < units_needed - 1e-9:
        return False, "Insufficient balance"
    ok = change_balance(user_id, currency, -units_needed)
    if not ok:
        return False, "Debit failed"
    conn = get_conn(); c = conn.cursor()
    c.execute("INSERT INTO pending_investments(user_id, asset, amount_eur, currency, ts) VALUES (?, ?, ?, ?, ?)",
              (user_id, asset, float(amount_eur), currency, datetime.utcnow().isoformat()))
    c.execute("INSERT INTO transactions(user_id, type, details, amount, currency, ts) VALUES (?, ?, ?, ?, ?, ?)",
              (user_id, "PENDING_INVEST", f"Pending {amount_eur} EUR to {asset}", amount_eur, currency, datetime.utcnow().isoformat()))
    conn.commit(); conn.close()
    log_event_db("INFO", f"user {user_id} pending invest {amount_eur} EUR into {asset}")
    return True, "Investment submitted (applies to next day)"

def cashout(user_id):
    conn = get_conn(); c = conn.cursor()
    c.execute("SELECT last_cashout FROM users WHERE id=?", (user_id,))
    r = c.fetchone()
    last = r["last_cashout"] if r else None
    today_str = date.today().isoformat()
    if last == today_str:
        conn.close()
        return False, "Already cashed out today"
    c.execute("SELECT id, asset, shares FROM investments WHERE user_id=?", (user_id,))
    rows = c.fetchall()
    total_eur = 0.0
    for r in rows:
        asset = r['asset']; shares = r['shares']
        price = get_latest_price(asset)
        total_eur += shares * price
        c.execute("DELETE FROM investments WHERE id=?", (r['id'],))
    wrr_units = total_eur / CURRENCY_RATES_EUR["WRR"] if CURRENCY_RATES_EUR["WRR"]>0 else 0.0
    bal = get_balances(user_id)
    new_wrr = bal.get("WRR", 0.0) + wrr_units
    c.execute("INSERT OR REPLACE INTO balances(user_id, currency, amount) VALUES (?, ?, ?)",
              (user_id, "WRR", new_wrr))
    c.execute("UPDATE users SET last_cashout=? WHERE id=?", (today_str, user_id))
    c.execute("INSERT INTO transactions(user_id, type, details, amount, currency, ts) VALUES (?, ?, ?, ?, ?, ?)",
              (user_id, "CASHOUT", f"Cashed out investments for {total_eur} EUR => {wrr_units} WRR", total_eur, "EUR", datetime.utcnow().isoformat()))
    conn.commit(); conn.close()
    log_event_db("INFO", f"user {user_id} cashed out {total_eur} EUR -> {wrr_units} WRR")
    return True, f"Cashed out {total_eur:.2f} EUR -> {wrr_units:.3f} WRR"

# ---------- GAMBLING ----------
def gamble(user_id, currency, units):
    bal = get_balances(user_id)
    if bal.get(currency, 0.0) < units - 1e-9:
        return False, "Insufficient funds"
    change_balance(user_id, currency, -units)
    win = np.random.rand() < 0.5
    if win:
        payout = units * 2.0
        change_balance(user_id, currency, payout)
        conn = get_conn(); c = conn.cursor()
        c.execute("INSERT INTO transactions(user_id, type, details, amount, currency, ts) VALUES (?, ?, ?, ?, ?, ?)",
                  (user_id, "GAMBLE_WIN", f"Bet {units} {currency} won {payout}", units, currency, datetime.utcnow().isoformat()))
        conn.commit(); conn.close()
        log_event_db("INFO", f"user {user_id} won gamble {units} {currency}")
        return True, f"Won! +{units} {currency}"
    else:
        conn = get_conn(); c = conn.cursor()
        c.execute("INSERT INTO transactions(user_id, type, details, amount, currency, ts) VALUES (?, ?, ?, ?, ?, ?)",
                  (user_id, "GAMBLE_LOSE", f"Bet {units} {currency} lost", units, currency, datetime.utcnow().isoformat()))
        conn.commit(); conn.close()
        log_event_db("INFO", f"user {user_id} lost gamble {units} {currency}")
        return False, "Lost :("

# ---------- ADMIN HELPERS ----------
def ensure_admin(user_id):
    u = get_user(user_id)
    return u and u["is_admin"]==1

# ---------- API / ROUTES ----------
@app.route("/")
def index():
    # ensure prices up to date
    simulate_for_missing_dates()
    # prepare small dashboard defaults (chart default WRR)
    dates, values = get_price_series("WRR")
    # recent logs from DB & memory
    conn = get_conn(); df = pd.read_sql_query("SELECT level, message, ts FROM logs ORDER BY ts DESC LIMIT 50", conn); conn.close()
    recent = [{"level": r["level"], "message": r["message"], "ts": r["ts"]} for r in df.to_dict(orient="records")]
    # merge with in-memory events (most recent first)
    merged_logs = recent + EVENT_LOGS[:50]
    return render_template("dashboard.html",
                           assets=ASSET_START,
                           rates=CURRENCY_RATES_EUR,
                           initial_asset="WRR",
                           labels=dates,
                           values=values,
                           logs=merged_logs)

@app.route("/api/series/<asset>")
def api_series(asset):
    if asset not in ASSET_START:
        return jsonify({"error":"unknown asset"}), 400
    dates, values = get_price_series(asset)
    latest = values[-1] if values else ASSET_START[asset]
    wrr_rate = get_latest_price("WRR")
    return jsonify({"asset": asset, "dates": dates, "values": values, "latest": latest, "wrr_rate": wrr_rate})

@app.route("/api/balances")
def api_balances():
    if "user_id" not in session:
        return jsonify({})
    return jsonify(get_balances(session["user_id"]))

@app.route("/api/logs")
def api_logs():
    conn = get_conn(); df = pd.read_sql_query("SELECT level, message, ts FROM logs ORDER BY ts DESC LIMIT 100", conn); conn.close()
    return jsonify(df.to_dict(orient="records"))

# Authentication routes
@app.route("/register", methods=["GET","POST"])
def register():
    if request.method=="POST":
        username = request.form.get("username","").strip()
        password = request.form.get("password","")
        if not username or not password:
            flash("Username & password required"); return redirect(url_for("register"))
        ok = create_user(username, password, is_admin=False)
        if not ok:
            flash("Username exists"); return redirect(url_for("register"))
        flash("Account created. Log in.")
        return redirect(url_for("login"))
    return render_template("register.html", assets=ASSET_START, rates=CURRENCY_RATES_EUR)

@app.route("/login", methods=["GET","POST"])
def login():
    if request.method=="POST":
        username = request.form.get("username","")
        password = request.form.get("password","")
        u = get_user_by_username(username)
        if not u:
            flash("Unknown user"); return redirect(url_for("login"))
        if u["frozen"]==1:
            flash("Account frozen"); return redirect(url_for("login"))
        if check_password_hash(u["password"], password):
            session["user_id"] = u["id"]; session["username"] = u["username"]; session["is_admin"] = bool(u["is_admin"])
            flash("Logged in"); return redirect(url_for("index"))
        else:
            flash("Bad password"); return redirect(url_for("login"))
    return render_template("login.html", assets=ASSET_START, rates=CURRENCY_RATES_EUR)

@app.route("/logout")
def logout():
    session.clear(); flash("Logged out"); return redirect(url_for("index"))

# Invest page
@app.route("/invest", methods=["GET","POST"])
def invest_page():
    if "user_id" not in session:
        flash("Log in to invest"); return redirect(url_for("login"))
    uid = session["user_id"]
    if request.method=="POST":
        asset = request.form.get("asset")
        amount = float(request.form.get("amount","0"))
        currency = request.form.get("currency")
        if asset not in ASSET_START:
            flash("Invalid asset"); return redirect(url_for("invest_page"))
        ok, msg = submit_investment(uid, asset, amount, currency)
        flash(msg); return redirect(url_for("invest_page"))
    bal = get_balances(uid)
    prices = {a: get_latest_price(a) for a in ASSET_START.keys()}
    return render_template("invest.html", balances=bal, prices=prices, assets=list(ASSET_START.keys()), rates=CURRENCY_RATES_EUR)

# Cashout
@app.route("/cashout", methods=["POST"])
def cashout_route():
    if "user_id" not in session:
        flash("Log in"); return redirect(url_for("login"))
    ok, msg = cashout(session["user_id"])
    flash(msg); return redirect(url_for("index"))

# Gamble
@app.route("/gamble", methods=["GET","POST"])
def gamble_page():
    if "user_id" not in session:
        flash("Log in to gamble"); return redirect(url_for("login"))
    uid = session["user_id"]
    result = None
    if request.method=="POST":
        currency = request.form.get("currency")
        units = float(request.form.get("units","0"))
        ok, msg = gamble(uid, currency, units)
        flash(msg); return redirect(url_for("gamble_page"))
    bal = get_balances(uid)
    return render_template("gamble.html", balances=bal, rates=CURRENCY_RATES_EUR, assets=ASSET_START)

# Admin
@app.route("/admin", methods=["GET","POST"])
def admin_page():
    if "user_id" not in session or not ensure_admin(session["user_id"]):
        flash("Admin required"); return redirect(url_for("index"))
    conn = get_conn(); c = conn.cursor()
    c.execute("SELECT * FROM users"); users = c.fetchall()
    user_data = []
    for u in users:
        uid = u["id"]
        c.execute("SELECT currency, amount FROM balances WHERE user_id=?", (uid,))
        bals = c.fetchall()
        bald = {r["currency"]: r["amount"] for r in bals}
        user_data.append({"id": uid, "username": u["username"], "is_admin": u["is_admin"], "frozen": u["frozen"], "balances": bald})
    c.execute("SELECT level, message, ts FROM logs ORDER BY ts DESC LIMIT 200"); logs = c.fetchall()
    conn.close()
    return render_template("admin.html", users=user_data, logs=logs, assets=ASSET_START, rates=CURRENCY_RATES_EUR)

@app.route("/admin/adjust", methods=["POST"])
def admin_adjust():
    if "user_id" not in session or not ensure_admin(session["user_id"]):
        flash("Admin required"); return redirect(url_for("index"))
    target = int(request.form.get("target_id"))
    currency = request.form.get("currency")
    amount = float(request.form.get("amount"))
    set_balance(target, currency, amount)
    log_event_db("ADMIN", f"Admin {session['username']} set {currency} of user {target} to {amount}")
    flash("Adjusted"); return redirect(url_for("admin_page"))

@app.route("/admin/freeze", methods=["POST"])
def admin_freeze():
    if "user_id" not in session or not ensure_admin(session["user_id"]):
        flash("Admin required"); return redirect(url_for("index"))
    target = int(request.form.get("target_id"))
    action = request.form.get("action")
    conn = get_conn(); c = conn.cursor()
    if action == "freeze":
        c.execute("UPDATE users SET frozen=1 WHERE id=?", (target,))
    else:
        c.execute("UPDATE users SET frozen=0 WHERE id=?", (target,))
    conn.commit(); conn.close()
    log_event_db("ADMIN", f"Admin {session['username']} set freeze={action} for {target}")
    flash("Done"); return redirect(url_for("admin_page"))

@app.route("/export/prices.csv")
def export_prices():
    conn = get_conn(); df = pd.read_sql_query("SELECT * FROM prices ORDER BY asset, dt", conn); conn.close()
    fn = "prices_export.csv"; df.to_csv(fn, index=False); return send_file(fn, as_attachment=True)

@app.route("/export/logs.csv")
def export_logs():
    conn = get_conn(); df = pd.read_sql_query("SELECT * FROM logs ORDER BY ts DESC", conn); conn.close()
    fn = "logs_export.csv"; df.to_csv(fn, index=False); return send_file(fn, as_attachment=True)

# ---------- BOOTSTRAP ----------
def bootstrap():
    init_db()
    # ensure at least one price row per asset (yesterday)
    yesterday = (date.today() - timedelta(days=1)).isoformat()
    conn = get_conn(); c = conn.cursor()
    for a, start in ASSET_START.items():
        c.execute("SELECT 1 FROM prices WHERE asset=? LIMIT 1", (a,))
        if not c.fetchone():
            insert_price(a, yesterday, float(start))
    # create admin if ADMIN_PW exists and admin not present
    if ADMIN_PW:
        if not get_user_by_username("admin"):
            create_user("admin", ADMIN_PW, is_admin=True, starting_balances={"WRR":5000.0,"LC":5000.0,"KP":5000.0})
            log_event_db("INFO", "Admin created from ADMIN_PASSWORD env var (username=admin)")
    # create demo users only if none exist
    if not get_user_by_username("alice"):
        create_user("alice", "alicepass")
    if not get_user_by_username("bob"):
        create_user("bob", "bobpass")
    conn.close()

if __name__ == "__main__":
    bootstrap()
    # ensure today's data exists
    simulate_for_missing_dates()
    app.run(host="0.0.0.0", port=5000, debug=True)
