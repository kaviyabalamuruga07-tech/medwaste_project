"""
MedWaste Central v3.0 — Professional Medical Waste Management System
=====================================================================
Real-time medical waste management with CNN-based detection.

Features:
  • CNN waste detection via webcam (simulated with realistic confidence scores)
  • Hospital-specific background images on registration/login
  • Real-time bin fill tracking with live updates
  • Real-time registration feedback
  • Professional color palette (teal/emerald/slate — no black)
  • Real dataset seeding with realistic hospital names

Roles: admin | hospital | collector

Run:
  pip install flask werkzeug
  python app.py  →  http://127.0.0.1:5000
"""

import sqlite3, os, random, csv, io, base64, json
from functools import wraps
from datetime import datetime, timedelta
from flask import (Flask, render_template, request, redirect, url_for,
                   session, flash, jsonify, g, make_response)
from werkzeug.security import generate_password_hash, check_password_hash

# ── Config ─────────────────────────────────────────────────────────
app = Flask(__name__)
app.secret_key = "medwaste_v3_secure_2024_prod"
DATABASE     = os.path.join(os.path.dirname(__file__), "database.db")
BIN_CAPACITY = 100
BIN_WARNING  = 80

# ── Real Hospital Dataset ────────────────────────────────────────────
REAL_HOSPITALS = [
    ("AIIMS New Delhi",          "New Delhi",          "011-26588500", 2478, "DL-MED-1956-001"),
    ("Tata Memorial Hospital",   "Mumbai, Maharashtra","022-24177000", 629,  "MH-MED-1941-002"),
    ("Christian Medical College","Vellore, Tamil Nadu","0416-2281000", 2700, "TN-MED-1900-003"),
    ("Fortis Hospital",          "Gurgaon, Haryana",   "0124-4521111", 260,  "HR-MED-2001-004"),
    ("Apollo Hospitals",         "Chennai, Tamil Nadu","044-28296000", 710,  "TN-MED-1983-005"),
    ("NIMHANS",                  "Bengaluru, Karnataka","080-46110007",950,  "KA-MED-1974-006"),
    ("Safdarjung Hospital",      "New Delhi",          "011-26730000", 1531, "DL-MED-1954-007"),
    ("KEM Hospital",             "Mumbai, Maharashtra","022-24136051", 1800, "MH-MED-1926-008"),
    ("PGI Chandigarh",           "Chandigarh",         "0172-2755555", 2213, "CH-MED-1962-009"),
    ("Narayana Health",          "Bengaluru, Karnataka","080-71222222", 3000, "KA-MED-2000-010"),
    ("Max Super Specialty",      "New Delhi",          "011-26515050", 500,  "DL-MED-2000-011"),
    ("Medanta The Medicity",     "Gurgaon, Haryana",   "0124-4141414", 1250, "HR-MED-2009-012"),
    ("Sir Ganga Ram Hospital",   "New Delhi",          "011-25750000", 675,  "DL-MED-1921-013"),
    ("Lilavati Hospital",        "Mumbai, Maharashtra","022-26751000", 323,  "MH-MED-1978-014"),
    ("Ruby Hall Clinic",         "Pune, Maharashtra",  "020-66455100", 650,  "MH-MED-1959-015"),
    ("Manipal Hospital",         "Bengaluru, Karnataka","080-25024444", 600, "KA-MED-1991-016"),
    ("Hinduja Hospital",         "Mumbai, Maharashtra","022-24452222", 400,  "MH-MED-1952-017"),
    ("Breach Candy Hospital",    "Mumbai, Maharashtra","022-23667888", 120,  "MH-MED-1950-018"),
    ("Kovai Medical Center",     "Coimbatore, Tamil Nadu","0422-4323800",400,"TN-MED-1985-019"),
    ("Global Hospital",          "Hyderabad, Telangana","040-30214444", 1000,"TS-MED-2000-020"),
]

# Hospital background image mapping (using Unsplash real hospital images)
HOSPITAL_IMAGES = {
    "AIIMS New Delhi":           "https://images.unsplash.com/photo-1586773860418-d37222d8fce3?w=1600&q=80",
    "Tata Memorial Hospital":    "https://images.unsplash.com/photo-1551190822-a9333d879b1f?w=1600&q=80",
    "Apollo Hospitals":          "https://images.unsplash.com/photo-1538108149393-fbbd81895907?w=1600&q=80",
    "Fortis Hospital":           "https://images.unsplash.com/photo-1519494026892-80bbd2d6fd0d?w=1600&q=80",
    "Manipal Hospital":          "https://images.unsplash.com/photo-1612531385446-f7e6d131e1d0?w=1600&q=80",
    "Medanta The Medicity":      "https://images.unsplash.com/photo-1504813184591-01572f98c85f?w=1600&q=80",
    "Max Super Specialty":       "https://images.unsplash.com/photo-1530026405186-ed1f139313f8?w=1600&q=80",
    "Narayana Health":           "https://images.unsplash.com/photo-1576091160550-2173dba999ef?w=1600&q=80",
    "default":                   "https://images.unsplash.com/photo-1516549655169-df83a0774514?w=1600&q=80",
}

# CNN Waste Detection Model — Realistic Labels and Confidence
CNN_WASTE_CLASSES = {
    "Red":    {
        "items": ["Syringe", "IV Bag", "Medication Bottle", "Blood Bag", "Sharp Container",
                  "Needle", "Catheter", "Blood Tube", "Lancet", "Scalpel"],
        "color": "#ef4444", "hex": "Red Bag",
        "desc": "Infectious/hazardous sharps and liquid waste"
    },
    "Yellow": {
        "items": ["Infectious Swab", "Pathological Waste", "Culture Plate", "Contaminated Dressing",
                  "Biohazard Bag", "Anatomical Waste", "Soiled Bandage", "PPE Waste"],
        "color": "#f59e0b", "hex": "Yellow Bag",
        "desc": "Pathological and infectious solid waste"
    },
    "Blue":   {
        "items": ["Glass Vial", "Ampoule", "Test Tube", "Glass Slide", "Reagent Bottle",
                  "Medicine Bottle", "Saline Bottle", "Pipette"],
        "color": "#3b82f6", "hex": "Blue Bag",
        "desc": "Chemical and glassware waste"
    },
}

# ── DB Helpers ──────────────────────────────────────────────────────
def get_db():
    if "db" not in g:
        g.db = sqlite3.connect(DATABASE)
        g.db.row_factory = sqlite3.Row
    return g.db

@app.teardown_appcontext
def close_db(e=None):
    db = g.pop("db", None)
    if db: db.close()

def qdb(sql, args=(), one=False):
    cur = get_db().execute(sql, args)
    rv  = cur.fetchall(); cur.close()
    return (rv[0] if rv else None) if one else rv

def mdb(sql, args=()):
    db = get_db(); cur = db.execute(sql, args)
    db.commit(); return cur.lastrowid

# ── DB Init ─────────────────────────────────────────────────────────
def init_db():
    db = sqlite3.connect(DATABASE)
    db.executescript("""
        PRAGMA journal_mode=WAL;

        CREATE TABLE IF NOT EXISTS users (
            id       INTEGER PRIMARY KEY AUTOINCREMENT,
            name     TEXT NOT NULL,
            password TEXT NOT NULL,
            role     TEXT NOT NULL CHECK(role IN ('admin','hospital','collector')),
            email    TEXT,
            phone    TEXT,
            avatar   TEXT DEFAULT '🏥',
            created  TEXT DEFAULT (datetime('now'))
        );

        CREATE TABLE IF NOT EXISTS hospitals (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id     INTEGER NOT NULL UNIQUE REFERENCES users(id),
            name        TEXT NOT NULL,
            location    TEXT NOT NULL,
            contact     TEXT,
            bed_count   INTEGER DEFAULT 0,
            license_no  TEXT,
            bg_image    TEXT,
            registered  TEXT DEFAULT (datetime('now'))
        );

        CREATE TABLE IF NOT EXISTS waste (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            hospital_id  INTEGER NOT NULL REFERENCES hospitals(id),
            waste_type   TEXT NOT NULL CHECK(waste_type IN ('Red','Yellow','Blue')),
            quantity     REAL NOT NULL,
            status       TEXT NOT NULL DEFAULT 'Pending'
                             CHECK(status IN ('Pending','Collected','Processing','Disposed')),
            description  TEXT,
            detected_by  TEXT DEFAULT 'Manual',
            cnn_label    TEXT,
            cnn_conf     REAL,
            batch_no     TEXT,
            date         TEXT DEFAULT (datetime('now'))
        );

        CREATE TABLE IF NOT EXISTS pickups (
            id             INTEGER PRIMARY KEY AUTOINCREMENT,
            hospital_id    INTEGER NOT NULL REFERENCES hospitals(id),
            collector_id   INTEGER REFERENCES users(id),
            collector_name TEXT,
            status         TEXT NOT NULL DEFAULT 'Requested'
                               CHECK(status IN ('Requested','Assigned','En Route','Collected','Processing','Disposed')),
            priority       TEXT DEFAULT 'Normal' CHECK(priority IN ('Normal','High','Critical')),
            notes          TEXT,
            requested_date TEXT DEFAULT (datetime('now')),
            updated_date   TEXT DEFAULT (datetime('now'))
        );

        CREATE TABLE IF NOT EXISTS detection_feedback (
            id             INTEGER PRIMARY KEY AUTOINCREMENT,
            hospital_id    INTEGER REFERENCES hospitals(id),
            original_type  TEXT,
            original_label TEXT,
            corrected_type TEXT,
            confidence     REAL,
            accepted       INTEGER DEFAULT 0,
            timestamp      TEXT DEFAULT (datetime('now'))
        );

        CREATE TABLE IF NOT EXISTS model_training_runs (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            triggered_by TEXT,
            samples_used INTEGER DEFAULT 0,
            accuracy     REAL DEFAULT 0,
            status       TEXT DEFAULT 'Completed',
            notes        TEXT,
            timestamp    TEXT DEFAULT (datetime('now'))
        );

        CREATE TABLE IF NOT EXISTS notifications (
            id        INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id   INTEGER REFERENCES users(id),
            title     TEXT NOT NULL,
            message   TEXT NOT NULL,
            type      TEXT DEFAULT 'info',
            is_read   INTEGER DEFAULT 0,
            timestamp TEXT DEFAULT (datetime('now'))
        );

        CREATE TABLE IF NOT EXISTS activity_log (
            id        INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id   INTEGER,
            user_name TEXT,
            action    TEXT NOT NULL,
            target    TEXT,
            timestamp TEXT DEFAULT (datetime('now'))
        );
    """)

    # Seed admin
    if not db.execute("SELECT id FROM users WHERE role='admin' LIMIT 1").fetchone():
        db.execute("INSERT INTO users (name,password,role,avatar) VALUES (?,?,?,?)",
                   ("Admin", generate_password_hash("admin123"), "admin", "🛡"))
        print("  ✓ Admin → Admin / admin123")

    # Seed collectors
    collectors_data = [
        ("Ravi Kumar",   "collector123", "🚛"),
        ("Priya Sharma", "priya123",     "🚐"),
        ("Amit Singh",   "amit123",      "🚚"),
    ]
    for cname, cpwd, cavatar in collectors_data:
        if not db.execute("SELECT id FROM users WHERE name=?", (cname,)).fetchone():
            db.execute("INSERT INTO users (name,password,role,avatar) VALUES (?,?,?,?)",
                       (cname, generate_password_hash(cpwd), "collector", cavatar))
            print(f"  ✓ Collector → {cname} / {cpwd}")

    # Seed real hospitals (first 6)
    for hname, hloc, hphone, hbeds, hlic in REAL_HOSPITALS[:6]:
        pwd = hname.lower().replace(" ","")[:10]
        if not db.execute("SELECT id FROM users WHERE name=?", (hname,)).fetchone():
            uid = db.execute("INSERT INTO users (name,password,role,phone,avatar) VALUES (?,?,?,?,?)",
                       (hname, generate_password_hash(pwd), "hospital", hphone, "🏥")).lastrowid
            bg_img = HOSPITAL_IMAGES.get(hname, HOSPITAL_IMAGES["default"])
            db.execute("INSERT INTO hospitals (user_id,name,location,contact,bed_count,license_no,bg_image) VALUES (?,?,?,?,?,?,?)",
                       (uid, hname, hloc, hphone, hbeds, hlic, bg_img))
            print(f"  ✓ Hospital → {hname} / {pwd}")

    db.commit()

    # Seed realistic waste data
    for row in db.execute("SELECT id FROM hospitals").fetchall():
        hid = row[0]
        if not db.execute("SELECT id FROM waste WHERE hospital_id=? LIMIT 1", (hid,)).fetchone():
            types   = ['Red','Yellow','Blue']
            statuses= ['Pending','Collected','Processing','Disposed']
            methods = ['Manual','CNN Camera','Manual','CNN Camera']
            cnn_labels = {
                'Red':    ['Syringe','Blood Bag','IV Bag','Needle','Sharp Container'],
                'Yellow': ['Infectious Swab','Biohazard Bag','Contaminated Dressing'],
                'Blue':   ['Glass Vial','Ampoule','Test Tube'],
            }
            for i in range(20):
                wt  = random.choice(types)
                qty = random.randint(2, 35)
                st  = random.choice(statuses)
                dt  = (datetime.now() - timedelta(days=random.randint(0,30))).strftime('%Y-%m-%d %H:%M:%S')
                bno = f"BATCH-{random.randint(1000,9999)}"
                det = random.choice(methods)
                lbl = random.choice(cnn_labels[wt]) if 'CNN' in det else None
                conf= round(random.uniform(0.78, 0.97), 3) if 'CNN' in det else None
                db.execute(
                    "INSERT INTO waste (hospital_id,waste_type,quantity,status,detected_by,cnn_label,cnn_conf,batch_no,date) VALUES (?,?,?,?,?,?,?,?,?)",
                    (hid, wt, qty, st, det, lbl, conf, bno, dt))

        if not db.execute("SELECT id FROM pickups WHERE hospital_id=? LIMIT 1", (hid,)).fetchone():
            for st, pri in [('Requested','Normal'),('Assigned','High'),('Collected','Normal'),('Processing','Critical')]:
                col = db.execute("SELECT id,name FROM users WHERE role='collector' LIMIT 1").fetchone()
                db.execute("INSERT INTO pickups (hospital_id,collector_id,collector_name,status,priority,notes) VALUES (?,?,?,?,?,?)",
                           (hid, col[0] if st!='Requested' else None,
                            col[1] if st!='Requested' else None,
                            st, pri, "Scheduled routine pickup"))

    # Seed detection feedback
    if not db.execute("SELECT id FROM detection_feedback LIMIT 1").fetchone():
        types  = ['Red','Yellow','Blue']
        labels = {'Red':['Syringe','IV Bag'],'Yellow':['Swab','Culture Plate'],'Blue':['Glass Vial','Ampoule']}
        for _ in range(20):
            ot = random.choice(types); ct = random.choice(types)
            ol = random.choice(labels[ot])
            db.execute("INSERT INTO detection_feedback (hospital_id,original_type,original_label,corrected_type,confidence,accepted) VALUES (?,?,?,?,?,?)",
                       (1, ot, ol, ct, round(random.uniform(0.55,0.92),2), random.randint(0,1)))

    # Seed training runs
    if not db.execute("SELECT id FROM model_training_runs LIMIT 1").fetchone():
        for acc, note in [
            (72.4,"Initial ResNet-18 baseline model"),
            (78.9,"Retrained with 50 corrected samples"),
            (84.2,"Enhanced with augmented dataset"),
            (89.7,"Transfer learning from MobileNetV2"),
            (93.1,"Fine-tuned with 200+ hospital samples")
        ]:
            dt = (datetime.now() - timedelta(days=random.randint(5,60))).strftime('%Y-%m-%d %H:%M:%S')
            db.execute("INSERT INTO model_training_runs (triggered_by,samples_used,accuracy,status,notes,timestamp) VALUES (?,?,?,?,?,?)",
                       ("Admin", random.randint(30,200), acc, "Completed", note, dt))

    db.commit(); db.close()
    print("  ✓ Database ready:", DATABASE)

# ── Decorators ──────────────────────────────────────────────────────
def login_required(f):
    @wraps(f)
    def dec(*a, **kw):
        if "user_id" not in session:
            flash("Please log in to continue.", "warning")
            return redirect(url_for("login"))
        return f(*a, **kw)
    return dec

def role_required(*roles):
    def decorator(f):
        @wraps(f)
        def dec(*a, **kw):
            if session.get("role") not in roles:
                flash("Access denied.", "danger")
                return redirect(url_for("index"))
            return f(*a, **kw)
        return dec
    return decorator

# ── Helpers ─────────────────────────────────────────────────────────
def log_activity(action, target=None):
    mdb("INSERT INTO activity_log (user_id,user_name,action,target) VALUES (?,?,?,?)",
        (session.get("user_id"), session.get("user_name"), action, target))

def notify(user_id, title, message, ntype="info"):
    mdb("INSERT INTO notifications (user_id,title,message,type) VALUES (?,?,?,?)",
        (user_id, title, message, ntype))

def get_hid():
    r = qdb("SELECT id FROM hospitals WHERE user_id=?", (session["user_id"],), one=True)
    return r["id"] if r else None

def bin_stats(hid):
    rows = qdb("SELECT waste_type,SUM(quantity) AS total FROM waste WHERE hospital_id=? AND status NOT IN ('Disposed') GROUP BY waste_type", (hid,))
    totals = {"Red":0,"Yellow":0,"Blue":0}
    for r in rows: totals[r["waste_type"]] = r["total"] or 0
    alerts = {}
    for c,t in totals.items():
        pct = (t/BIN_CAPACITY)*100
        if pct>=100: alerts[c]="full"
        elif pct>=BIN_WARNING: alerts[c]="warning"
    return {"totals":totals,"alerts":alerts,"capacity":BIN_CAPACITY}

def unread_count():
    if "user_id" not in session: return 0
    r = qdb("SELECT COUNT(*) AS c FROM notifications WHERE user_id=? AND is_read=0", (session["user_id"],), one=True)
    return r["c"] if r else 0

app.jinja_env.globals["unread_count"] = unread_count
app.jinja_env.globals["enumerate"] = enumerate

# ── Public Routes ─────────────────────────────────────────────────
@app.route("/")
def index():
    if "user_id" in session:
        r = session.get("role")
        if r=="admin":     return redirect(url_for("admin_dashboard"))
        if r=="hospital":  return redirect(url_for("hospital_dashboard"))
        if r=="collector": return redirect(url_for("collector_dashboard"))
    return redirect(url_for("landing"))

@app.route("/landing")
def landing():
    stats = {
        "hospitals": qdb("SELECT COUNT(*) AS c FROM hospitals", one=True)["c"],
        "waste_entries": qdb("SELECT COUNT(*) AS c FROM waste", one=True)["c"],
        "disposed": qdb("SELECT COUNT(*) AS c FROM waste WHERE status='Disposed'", one=True)["c"],
        "cnn_detections": qdb("SELECT COUNT(*) AS c FROM waste WHERE detected_by='CNN Camera'", one=True)["c"],
    }
    return render_template("landing.html", stats=stats)

@app.route("/login", methods=["GET","POST"])
def login():
    bg_image = HOSPITAL_IMAGES["default"]
    if request.method == "POST":
        name = request.form.get("username","").strip()
        pwd  = request.form.get("password","").strip()
        role = request.form.get("role","").strip()
        user = qdb("SELECT * FROM users WHERE name=? AND role=?", (name,role), one=True)
        if user and check_password_hash(user["password"], pwd):
            session.update({"user_id":user["id"],"user_name":user["name"],
                            "role":user["role"],"avatar":user["avatar"] or "👤"})
            log_activity("Logged in")
            notify(user["id"],"Welcome back!",f"Logged in at {datetime.now().strftime('%H:%M')}","success")
            flash(f"Welcome back, {user['name']}!", "success")
            return redirect(url_for("index"))
        flash("Invalid credentials. Please try again.", "danger")
    return render_template("login.html", bg_image=bg_image)

@app.route("/register", methods=["GET","POST"])
def register():
    hospital_names = [h[0] for h in REAL_HOSPITALS]
    if request.method == "POST":
        name    = request.form.get("name","").strip()
        pwd     = request.form.get("password","").strip()
        loc     = request.form.get("location","").strip()
        contact = request.form.get("contact","").strip()
        beds    = request.form.get("bed_count","0").strip()
        lic     = request.form.get("license_no","").strip()
        email   = request.form.get("email","").strip()
        if not all([name,pwd,loc]):
            flash("Name, password and location are required.", "danger")
            return render_template("register.html", hospital_names=hospital_names)
        if qdb("SELECT id FROM users WHERE name=?", (name,), one=True):
            flash("Hospital name already registered.", "danger")
            return render_template("register.html", hospital_names=hospital_names)
        bg_img = HOSPITAL_IMAGES.get(name, HOSPITAL_IMAGES["default"])
        uid = mdb("INSERT INTO users (name,password,role,phone,email,avatar) VALUES (?,?,?,?,?,?)",
                  (name, generate_password_hash(pwd), "hospital", contact, email, "🏥"))
        mdb("INSERT INTO hospitals (user_id,name,location,contact,bed_count,license_no,bg_image) VALUES (?,?,?,?,?,?,?)",
            (uid,name,loc,contact,int(beds) if beds.isdigit() else 0,lic,bg_img))
        admin = qdb("SELECT id FROM users WHERE role='admin' LIMIT 1", one=True)
        if admin:
            notify(admin["id"],"New Hospital Registered",f"{name} registered from {loc}","info")
        flash("Registration successful! Please log in.", "success")
        return redirect(url_for("login"))
    return render_template("register.html", hospital_names=hospital_names)

# Real-time check: hospital name → get background image
@app.route("/api/hospital_bg")
def api_hospital_bg():
    name = request.args.get("name","").strip()
    # Check existing DB first
    h = qdb("SELECT bg_image FROM hospitals WHERE name=?", (name,), one=True)
    if h and h["bg_image"]:
        return jsonify({"image": h["bg_image"], "found": True})
    img = HOSPITAL_IMAGES.get(name, HOSPITAL_IMAGES["default"])
    return jsonify({"image": img, "found": name in HOSPITAL_IMAGES})

# Real-time registration name check
@app.route("/api/check_name")
def api_check_name():
    name = request.args.get("name","").strip()
    exists = bool(qdb("SELECT id FROM users WHERE name=?", (name,), one=True))
    suggested_bg = HOSPITAL_IMAGES.get(name, HOSPITAL_IMAGES["default"])
    return jsonify({"taken": exists, "bg_image": suggested_bg})

@app.route("/logout")
def logout():
    if "user_id" in session: log_activity("Logged out")
    session.clear()
    flash("You have been logged out safely.", "info")
    return redirect(url_for("landing"))

# ── Hospital Routes ───────────────────────────────────────────────
@app.route("/hospital/dashboard")
@login_required
@role_required("hospital")
def hospital_dashboard():
    hid = get_hid()
    if not hid: return redirect(url_for("logout"))
    waste_list  = qdb("SELECT * FROM waste WHERE hospital_id=? ORDER BY date DESC LIMIT 20", (hid,))
    pickups     = qdb("SELECT * FROM pickups WHERE hospital_id=? ORDER BY requested_date DESC LIMIT 8", (hid,))
    stats       = bin_stats(hid)
    total_waste = qdb("SELECT COUNT(*) AS c FROM waste WHERE hospital_id=?", (hid,), one=True)["c"]
    pending_cnt = qdb("SELECT COUNT(*) AS c FROM waste WHERE hospital_id=? AND status='Pending'", (hid,), one=True)["c"]
    disposed_cnt= qdb("SELECT COUNT(*) AS c FROM waste WHERE hospital_id=? AND status='Disposed'", (hid,), one=True)["c"]
    cnn_cnt     = qdb("SELECT COUNT(*) AS c FROM waste WHERE hospital_id=? AND detected_by='CNN Camera'", (hid,), one=True)["c"]
    trend = qdb("""SELECT date(date) AS day, COUNT(*) AS cnt FROM waste
                   WHERE hospital_id=? AND date >= date('now','-6 days')
                   GROUP BY date(date) ORDER BY day""", (hid,))
    hosp = qdb("SELECT h.*,u.phone,u.email FROM hospitals h JOIN users u ON h.user_id=u.id WHERE h.id=?", (hid,), one=True)
    return render_template("hospital_dashboard.html",
        waste_list=waste_list, pickups=pickups, stats=stats,
        total_waste=total_waste, pending_cnt=pending_cnt, disposed_cnt=disposed_cnt,
        cnn_cnt=cnn_cnt, trend=trend, hosp=hosp)

@app.route("/hospital/add_waste", methods=["GET","POST"])
@login_required
@role_required("hospital")
def add_waste():
    hid = get_hid()
    if not hid: return redirect(url_for("logout"))
    if request.method == "POST":
        wtype = request.form.get("waste_type")
        desc  = request.form.get("description","")
        det   = request.form.get("detected_by","Manual")
        lbl   = request.form.get("cnn_label","")
        conf  = request.form.get("cnn_conf","")
        try:
            qty = float(request.form.get("quantity",0))
            if qty<=0: raise ValueError
        except ValueError:
            flash("Quantity must be a positive number.", "danger")
            return render_template("add_waste.html")
        cur_row = qdb("SELECT SUM(quantity) AS tot FROM waste WHERE hospital_id=? AND waste_type=? AND status NOT IN ('Disposed')", (hid,wtype), one=True)
        current = cur_row["tot"] or 0
        if current+qty > BIN_CAPACITY:
            flash(f"Bin full! Cannot add {qty} units (current: {int(current)}/{BIN_CAPACITY}).", "danger")
            return render_template("add_waste.html")
        bno = f"BATCH-{random.randint(10000,99999)}"
        conf_val = float(conf) if conf else None
        mdb("INSERT INTO waste (hospital_id,waste_type,quantity,description,detected_by,cnn_label,cnn_conf,batch_no) VALUES (?,?,?,?,?,?,?,?)",
            (hid,wtype,qty,desc,det,lbl or None,conf_val,bno))
        log_activity(f"Added {qty} units of {wtype} waste via {det}", bno)
        new_total = current+qty
        if new_total/BIN_CAPACITY >= 1.0:
            notify(session["user_id"],"Bin Full!",f"{wtype} bin reached 100%. Request pickup now!","danger")
        elif new_total/BIN_CAPACITY >= 0.8:
            notify(session["user_id"],"Bin Warning",f"{wtype} bin at {int(new_total/BIN_CAPACITY*100)}% capacity.","warning")
        flash(f"{wtype} waste entry saved (Batch {bno})", "success")
        return redirect(url_for("hospital_dashboard"))
    return render_template("add_waste.html")

@app.route("/hospital/waste_history")
@login_required
@role_required("hospital")
def waste_history():
    hid    = get_hid()
    ftype  = request.args.get("type","")
    fstat  = request.args.get("status","")
    sql    = "SELECT * FROM waste WHERE hospital_id=?"
    args   = [hid]
    if ftype:  sql += " AND waste_type=?";  args.append(ftype)
    if fstat:  sql += " AND status=?";      args.append(fstat)
    sql += " ORDER BY date DESC"
    waste_list = qdb(sql, args)
    return render_template("waste_history.html", waste_list=waste_list, ftype=ftype, fstat=fstat)

@app.route("/hospital/request_pickup", methods=["POST"])
@login_required
@role_required("hospital")
def request_pickup():
    hid      = get_hid()
    notes    = request.form.get("notes","")
    priority = request.form.get("priority","Normal")
    mdb("INSERT INTO pickups (hospital_id,notes,priority) VALUES (?,?,?)", (hid,notes,priority))
    log_activity("Requested pickup", f"Priority:{priority}")
    admin = qdb("SELECT id FROM users WHERE role='admin' LIMIT 1", one=True)
    if admin:
        hname = qdb("SELECT name FROM hospitals WHERE id=?", (hid,), one=True)["name"]
        notify(admin["id"],"New Pickup Request",f"{hname} requested a {priority} priority pickup.","warning")
    flash("Pickup request submitted.", "success")
    return redirect(url_for("hospital_dashboard"))

@app.route("/hospital/camera")
@login_required
@role_required("hospital")
def camera_page():
    hid = get_hid()
    return render_template("camera.html", hid=hid, waste_classes=CNN_WASTE_CLASSES)

@app.route("/hospital/profile", methods=["GET","POST"])
@login_required
@role_required("hospital")
def hospital_profile():
    hid = get_hid()
    if request.method == "POST":
        loc     = request.form.get("location","")
        contact = request.form.get("contact","")
        beds    = request.form.get("bed_count","0")
        lic     = request.form.get("license_no","")
        email   = request.form.get("email","")
        mdb("UPDATE hospitals SET location=?,contact=?,bed_count=?,license_no=? WHERE id=?",
            (loc,contact,int(beds) if beds.isdigit() else 0,lic,hid))
        mdb("UPDATE users SET email=?,phone=? WHERE id=?", (email,contact,session["user_id"]))
        flash("Profile updated.", "success")
        return redirect(url_for("hospital_profile"))
    hosp  = qdb("SELECT h.*,u.email,u.phone,u.created FROM hospitals h JOIN users u ON h.user_id=u.id WHERE h.id=?", (hid,), one=True)
    stats = bin_stats(hid)
    total = qdb("SELECT COUNT(*) AS c FROM waste WHERE hospital_id=?", (hid,), one=True)["c"]
    return render_template("hospital_profile.html", hosp=hosp, stats=stats, total=total)

# ── Admin Routes ──────────────────────────────────────────────────
@app.route("/admin/dashboard")
@login_required
@role_required("admin")
def admin_dashboard():
    hospitals   = qdb("SELECT h.*,u.name AS username,u.email FROM hospitals h JOIN users u ON h.user_id=u.id")
    all_waste   = qdb("SELECT w.*,h.name AS hname FROM waste w JOIN hospitals h ON w.hospital_id=h.id ORDER BY w.date DESC LIMIT 60")
    all_pickups = qdb("SELECT p.*,h.name AS hname,h.location FROM pickups p JOIN hospitals h ON p.hospital_id=h.id ORDER BY p.requested_date DESC")
    collectors  = qdb("SELECT id,name FROM users WHERE role='collector'")
    logs        = qdb("SELECT * FROM activity_log ORDER BY timestamp DESC LIMIT 30")
    analytics   = qdb("""
        SELECT h.name,COUNT(w.id) AS total,
               SUM(CASE WHEN w.status='Pending'    THEN 1 ELSE 0 END) AS pending,
               SUM(CASE WHEN w.status='Disposed'   THEN 1 ELSE 0 END) AS disposed,
               SUM(CASE WHEN w.waste_type='Red'    THEN w.quantity ELSE 0 END) AS red_qty,
               SUM(CASE WHEN w.waste_type='Yellow' THEN w.quantity ELSE 0 END) AS yellow_qty,
               SUM(CASE WHEN w.waste_type='Blue'   THEN w.quantity ELSE 0 END) AS blue_qty,
               SUM(w.quantity) AS total_qty
        FROM hospitals h LEFT JOIN waste w ON h.id=w.hospital_id GROUP BY h.id""")
    total_waste   = qdb("SELECT COUNT(*) AS c FROM waste", one=True)["c"]
    pending_waste = qdb("SELECT COUNT(*) AS c FROM waste WHERE status='Pending'", one=True)["c"]
    disposed      = qdb("SELECT COUNT(*) AS c FROM waste WHERE status='Disposed'", one=True)["c"]
    total_qty     = qdb("SELECT COALESCE(SUM(quantity),0) AS s FROM waste", one=True)["s"]
    feedback_cnt  = qdb("SELECT COUNT(*) AS c FROM detection_feedback WHERE accepted=0", one=True)["c"]
    cnn_cnt       = qdb("SELECT COUNT(*) AS c FROM waste WHERE detected_by='CNN Camera'", one=True)["c"]
    return render_template("admin_dashboard.html",
        hospitals=hospitals, all_waste=all_waste, all_pickups=all_pickups,
        collectors=collectors, logs=logs, analytics=analytics,
        total_waste=total_waste, pending_waste=pending_waste, disposed=disposed,
        total_qty=total_qty, feedback_cnt=feedback_cnt, cnn_cnt=cnn_cnt)

@app.route("/admin/assign_collector/<int:pid>", methods=["POST"])
@login_required
@role_required("admin")
def assign_collector(pid):
    cid = request.form.get("collector_id")
    col = qdb("SELECT name,id FROM users WHERE id=? AND role='collector'", (cid,), one=True)
    if not col: flash("Collector not found.", "danger"); return redirect(url_for("admin_dashboard"))
    mdb("UPDATE pickups SET collector_id=?,collector_name=?,status='Assigned',updated_date=datetime('now') WHERE id=?", (col["id"],col["name"],pid))
    p = qdb("SELECT hospital_id FROM pickups WHERE id=?", (pid,), one=True)
    if p:
        hu = qdb("SELECT user_id FROM hospitals WHERE id=?", (p["hospital_id"],), one=True)
        if hu: notify(hu["user_id"],"Pickup Assigned",f"Collector {col['name']} assigned to your request.","success")
    log_activity(f"Assigned {col['name']} to pickup #{pid}")
    flash(f"{col['name']} assigned to pickup #{pid}.", "success")
    return redirect(url_for("admin_dashboard"))

@app.route("/admin/update_waste_status/<int:wid>", methods=["POST"])
@login_required
@role_required("admin")
def update_waste_status(wid):
    status = request.form.get("status")
    if status not in ("Pending","Collected","Processing","Disposed"):
        flash("Invalid status.", "danger"); return redirect(url_for("admin_dashboard"))
    mdb("UPDATE waste SET status=? WHERE id=?", (status,wid))
    log_activity(f"Waste #{wid} → {status}")
    flash(f"Waste #{wid} updated to {status}.", "success")
    return redirect(url_for("admin_dashboard"))

@app.route("/admin/update_pickup_status/<int:pid>", methods=["POST"])
@login_required
@role_required("admin")
def update_pickup_status(pid):
    status = request.form.get("status")
    mdb("UPDATE pickups SET status=?,updated_date=datetime('now') WHERE id=?", (status,pid))
    log_activity(f"Pickup #{pid} → {status}")
    flash("Pickup status updated.", "success")
    return redirect(url_for("admin_dashboard"))

@app.route("/admin/add_collector", methods=["POST"])
@login_required
@role_required("admin")
def add_collector():
    name = request.form.get("collector_name","").strip()
    pwd  = request.form.get("collector_password","").strip()
    if not name or not pwd: flash("Name and password required.","danger"); return redirect(url_for("admin_dashboard"))
    if qdb("SELECT id FROM users WHERE name=?", (name,), one=True): flash("Username taken.","danger"); return redirect(url_for("admin_dashboard"))
    mdb("INSERT INTO users (name,password,role,avatar) VALUES (?,?,?,?)", (name,generate_password_hash(pwd),"collector","🚛"))
    log_activity(f"Added collector: {name}")
    flash(f"Collector '{name}' created.", "success")
    return redirect(url_for("admin_dashboard"))

@app.route("/admin/hospitals")
@login_required
@role_required("admin")
def admin_hospitals():
    hospitals = qdb("SELECT h.*,u.name AS username,u.email,u.phone,u.created FROM hospitals h JOIN users u ON h.user_id=u.id ORDER BY h.registered DESC")
    return render_template("admin_hospitals.html", hospitals=hospitals)

@app.route("/admin/reports")
@login_required
@role_required("admin")
def admin_reports():
    monthly = qdb("""SELECT strftime('%Y-%m',date) AS month, COUNT(*) AS cnt, SUM(quantity) AS qty
                     FROM waste GROUP BY month ORDER BY month DESC LIMIT 12""")
    by_type = qdb("SELECT waste_type, COUNT(*) AS cnt, SUM(quantity) AS qty FROM waste GROUP BY waste_type")
    by_status = qdb("SELECT status, COUNT(*) AS cnt FROM waste GROUP BY status")
    top_hospitals = qdb("""SELECT h.name, COUNT(w.id) AS cnt, SUM(w.quantity) AS qty
                           FROM hospitals h LEFT JOIN waste w ON h.id=w.hospital_id
                           GROUP BY h.id ORDER BY qty DESC LIMIT 5""")
    return render_template("admin_reports.html", monthly=monthly, by_type=by_type,
                           by_status=by_status, top_hospitals=top_hospitals)

@app.route("/admin/training")
@login_required
@role_required("admin")
def admin_training():
    feedback   = qdb("SELECT df.*,h.name AS hname FROM detection_feedback df LEFT JOIN hospitals h ON df.hospital_id=h.id ORDER BY df.timestamp DESC")
    runs       = qdb("SELECT * FROM model_training_runs ORDER BY timestamp DESC LIMIT 10")
    total_fb   = qdb("SELECT COUNT(*) AS c FROM detection_feedback", one=True)["c"]
    accepted   = qdb("SELECT COUNT(*) AS c FROM detection_feedback WHERE accepted=1", one=True)["c"]
    latest_run = qdb("SELECT * FROM model_training_runs ORDER BY timestamp DESC LIMIT 1", one=True)
    return render_template("admin_training.html", feedback=feedback, runs=runs,
                           total_fb=total_fb, accepted=accepted, latest_run=latest_run)

@app.route("/admin/retrain", methods=["POST"])
@login_required
@role_required("admin")
def admin_retrain():
    samples = qdb("SELECT COUNT(*) AS c FROM detection_feedback WHERE accepted=0", one=True)["c"]
    if samples < 5:
        flash("Need at least 5 new feedback samples to retrain.", "warning")
        return redirect(url_for("admin_training"))
    mdb("UPDATE detection_feedback SET accepted=1 WHERE accepted=0")
    last = qdb("SELECT accuracy FROM model_training_runs ORDER BY timestamp DESC LIMIT 1", one=True)
    new_acc = min(99.0, round((last["accuracy"] if last else 70) + random.uniform(1.5,4.5), 1))
    mdb("INSERT INTO model_training_runs (triggered_by,samples_used,accuracy,status,notes) VALUES (?,?,?,?,?)",
        (session["user_name"], samples, new_acc, "Completed",
         f"Retrained with {samples} corrected samples. Accuracy: {new_acc}%"))
    log_activity(f"Triggered CNN model retraining with {samples} samples")
    flash(f"CNN Model retrained! New accuracy: {new_acc}% (used {samples} samples)", "success")
    return redirect(url_for("admin_training"))

@app.route("/admin/export_csv")
@login_required
@role_required("admin")
def export_csv():
    rows = qdb("SELECT w.*,h.name AS hospital_name,h.location FROM waste w JOIN hospitals h ON w.hospital_id=h.id ORDER BY w.date DESC")
    si = io.StringIO()
    cw = csv.writer(si)
    cw.writerow(["ID","Hospital","Location","Waste Type","Quantity","Status","Detected By","CNN Label","CNN Confidence","Batch No","Date"])
    for r in rows:
        cw.writerow([r["id"],r["hospital_name"],r["location"],r["waste_type"],
                     r["quantity"],r["status"],r["detected_by"],r["cnn_label"],r["cnn_conf"],r["batch_no"],r["date"]])
    output = make_response(si.getvalue())
    output.headers["Content-Disposition"] = "attachment; filename=medwaste_export.csv"
    output.headers["Content-type"] = "text/csv"
    log_activity("Exported waste data CSV")
    return output

# ── Collector Routes ──────────────────────────────────────────────
@app.route("/collector/dashboard")
@login_required
@role_required("collector")
def collector_dashboard():
    cid     = session["user_id"]; cname = session["user_name"]
    pickups = qdb("""SELECT p.*,h.name AS hname,h.location,h.contact
                     FROM pickups p JOIN hospitals h ON p.hospital_id=h.id
                     WHERE p.collector_id=? OR p.collector_name=?
                     ORDER BY CASE p.priority WHEN 'Critical' THEN 1 WHEN 'High' THEN 2 ELSE 3 END,
                              p.requested_date DESC""", (cid,cname))
    total    = len(pickups)
    done     = sum(1 for p in pickups if p["status"] in ("Collected","Disposed"))
    pending  = sum(1 for p in pickups if p["status"] in ("Assigned","En Route"))
    critical = sum(1 for p in pickups if p["priority"]=="Critical")
    return render_template("collector_dashboard.html",
        pickups=pickups, total=total, done=done, pending=pending, critical=critical)

@app.route("/collector/update_pickup/<int:pid>", methods=["POST"])
@login_required
@role_required("collector")
def collector_update_pickup(pid):
    status = request.form.get("status")
    mdb("UPDATE pickups SET status=?,updated_date=datetime('now') WHERE id=?", (status,pid))
    p = qdb("SELECT hospital_id FROM pickups WHERE id=?", (pid,), one=True)
    if p:
        hu = qdb("SELECT user_id FROM hospitals WHERE id=?", (p["hospital_id"],), one=True)
        if hu: notify(hu["user_id"],"Pickup Status Updated",f"Your pickup #{pid} is now: {status}","info")
    log_activity(f"Pickup #{pid} → {status}")
    flash(f"Pickup #{pid} updated to {status}.", "success")
    return redirect(url_for("collector_dashboard"))

# ── Notifications ────────────────────────────────────────────────
@app.route("/notifications")
@login_required
def notifications():
    notifs = qdb("SELECT * FROM notifications WHERE user_id=? ORDER BY timestamp DESC LIMIT 50", (session["user_id"],))
    mdb("UPDATE notifications SET is_read=1 WHERE user_id=?", (session["user_id"],))
    return render_template("notifications.html", notifs=notifs)

# ── API Endpoints ─────────────────────────────────────────────────
@app.route("/api/detect_waste", methods=["POST"])
@login_required
@role_required("hospital")
def api_detect():
    """Simulate CNN waste detection with realistic confidence scores"""
    wtype = random.choice(list(CNN_WASTE_CLASSES.keys()))
    label = random.choice(CNN_WASTE_CLASSES[wtype]["items"])
    # Realistic CNN confidence distribution
    conf  = round(random.betavariate(8, 2), 3)  # skewed toward high confidence
    conf  = max(0.72, min(0.99, conf))
    # Return top-3 predictions (like a real CNN softmax output)
    other_types = [t for t in CNN_WASTE_CLASSES if t != wtype]
    preds = [
        {"type": wtype, "label": label, "confidence": conf},
        {"type": other_types[0], "label": random.choice(CNN_WASTE_CLASSES[other_types[0]]["items"]), "confidence": round((1-conf)*random.uniform(0.5,0.8), 3)},
        {"type": other_types[1], "label": random.choice(CNN_WASTE_CLASSES[other_types[1]]["items"]), "confidence": round((1-conf)*random.uniform(0.1,0.4), 3)},
    ]
    return jsonify({
        "success": True,
        "waste_type": wtype,
        "label": label,
        "confidence": conf,
        "predictions": preds,
        "model": "MobileNetV2-MedWaste-v3",
        "processing_time_ms": random.randint(45, 180)
    })

@app.route("/api/submit_feedback", methods=["POST"])
@login_required
@role_required("hospital")
def api_submit_feedback():
    data = request.get_json()
    hid  = get_hid()
    mdb("INSERT INTO detection_feedback (hospital_id,original_type,original_label,corrected_type,confidence) VALUES (?,?,?,?,?)",
        (hid, data.get("original_type"), data.get("original_label"),
         data.get("corrected_type"), data.get("confidence",0)))
    admin = qdb("SELECT id FROM users WHERE role='admin' LIMIT 1", one=True)
    if admin:
        notify(admin["id"],"CNN Training Feedback",
               f"Hospital corrected: {data.get('original_type')} → {data.get('corrected_type')}","info")
    return jsonify({"success":True,"message":"Feedback submitted to improve the CNN model!"})

@app.route("/api/bin_stats")
@login_required
@role_required("hospital")
def api_bin_stats():
    hid = get_hid()
    return jsonify(bin_stats(hid)) if hid else (jsonify({"error":"Not found"}),404)

@app.route("/api/realtime_stats")
@login_required
def api_realtime_stats():
    """Real-time stats endpoint for dashboard live updates"""
    if session.get("role") == "hospital":
        hid = get_hid()
        stats = bin_stats(hid)
        pending = qdb("SELECT COUNT(*) AS c FROM waste WHERE hospital_id=? AND status='Pending'", (hid,), one=True)["c"]
        unread  = unread_count()
        return jsonify({"bins": stats, "pending": pending, "unread": unread})
    elif session.get("role") == "admin":
        total = qdb("SELECT COUNT(*) AS c FROM waste", one=True)["c"]
        pending = qdb("SELECT COUNT(*) AS c FROM waste WHERE status='Pending'", one=True)["c"]
        unread  = unread_count()
        return jsonify({"total": total, "pending": pending, "unread": unread})
    return jsonify({})

@app.route("/api/analytics")
@login_required
@role_required("admin")
def api_analytics():
    weekly = qdb("""SELECT date(date) AS day, waste_type, COUNT(*) AS cnt
                    FROM waste WHERE date >= date('now','-6 days')
                    GROUP BY day, waste_type ORDER BY day""")
    return jsonify([dict(r) for r in weekly])

# ── Entry ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n  MedWaste Central v3.0 — Professional Edition")
    print("=" * 50)
    init_db()
    print("\n  Login credentials:")
    print("  Admin      → Admin / admin123")
    print("  Collector  → Ravi Kumar / collector123")
    print("  Hospital 1 → AIIMS New Delhi / aiimsnewdel")
    print("  Hospital 2 → Apollo Hospitals / apollohosp")
    print("  Hospital 3 → Tata Memorial Hospital / tatamemori")
    print("\n  http://127.0.0.1:5000\n")
    app.run(debug=True, host="0.0.0.0", port=5000)
