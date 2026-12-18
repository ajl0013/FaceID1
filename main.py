import os
import re
import time
import sqlite3
import tempfile
import threading
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import cv2
import numpy as np
import requests

BOT_TOKEN = os.environ.get("BOT_TOKEN", "9225780497:AAHPe8pLOr_U9xou16LOq34w1M_PvxCkhHk").strip()
REPORT_CHAT_ID = os.environ.get("REPORT_CHAT_ID", "9162238366").strip()
API_URL = f"https://api.telegram.org/bot{BOT_TOKEN}"

try:
    TZ = ZoneInfo("Asia/Tashkent")
except ZoneInfoNotFoundError:
    TZ = timezone(timedelta(hours=5))

# Demo sozlamalar
DARS_BOSHLANISHI = "08:00"
KUNLIK_HISOBOT_VAQTI = "16:53"  # HH:MM formatida
SIX_MONTHS_DAYS = 180
CONFIDENCE_THRESHOLD = 72.0

BASE_DIR = "school_face_system"
FACES_DIR = os.path.join(BASE_DIR, "faces")
DB_FILE = os.path.join(BASE_DIR, "school_attendance.sqlite")
os.makedirs(FACES_DIR, exist_ok=True)

if not hasattr(cv2, "face"):
    raise RuntimeError("'pip install opencv-contrib-python' ni o'rnating!")

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)
recognizer = cv2.face.LBPHFaceRecognizer_create()

model_lock = threading.Lock()
db_lock = threading.Lock()
state_lock = threading.Lock()
is_trained = False
student_map = {}

# { chat_id: {"step": "wait_name" | "wait_grade" | "wait_video", "name": ..., "grade": ...} }
user_states = {}


def init_db():
    with db_lock:
        conn = sqlite3.connect(DB_FILE)
        cur = conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS students (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                full_name TEXT NOT NULL,
                grade TEXT NOT NULL,
                folder_key TEXT UNIQUE NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS attendance (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id INTEGER NOT NULL,
                att_date TEXT NOT NULL,
                arrival_time TEXT,
                arrival_status TEXT,
                departure_time TEXT,
                UNIQUE(student_id, att_date),
                FOREIGN KEY(student_id) REFERENCES students(id)
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS daily_report_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                report_date TEXT UNIQUE NOT NULL,
                sent_at TEXT NOT NULL
            )
        """)
        conn.commit()
        conn.close()


def safe_key(text: str) -> str:
    cleaned = re.sub(r"[^\w\s-]", "", text, flags=re.UNICODE).strip()
    return re.sub(r"\s+", "_", cleaned) or "student"


def train_model():
    global is_trained, student_map
    with model_lock:
        with db_lock:
            conn = sqlite3.connect(DB_FILE)
            cur = conn.cursor()
            cur.execute("SELECT id, full_name, grade, folder_key, updated_at FROM students")
            rows = cur.fetchall()
            conn.close()

        images, labels, new_map = [], [], {}
        for sid, full_name, grade, folder_key, updated_at in rows:
            new_map[sid] = {
                "full_name": full_name,
                "grade": grade,
                "updated_at": updated_at,
            }
            person_dir = os.path.join(FACES_DIR, folder_key)
            if not os.path.isdir(person_dir):
                continue
            for fname in sorted(os.listdir(person_dir)):
                if fname.lower().endswith(".jpg"):
                    img = cv2.imread(os.path.join(person_dir, fname), cv2.IMREAD_GRAYSCALE)
                    if img is not None:
                        images.append(cv2.resize(img, (200, 200)))
                        labels.append(sid)

        if images:
            recognizer.train(images, np.array(labels, dtype=np.int32))
            is_trained = True
        else:
            is_trained = False
        student_map = new_map


def is_older_than_6_months(updated_at_iso: str, now_dt: datetime) -> bool:
    try:
        dt = datetime.fromisoformat(updated_at_iso)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=TZ)
        return (now_dt - dt) >= timedelta(days=SIX_MONTHS_DAYS)
    except Exception:
        return False


def extract_faces_from_video(video_path: str, max_frames: int = 8):
    cap = cv2.VideoCapture(video_path)
    crops = []
    frame_idx = 0
    step = 4

    while cap.isOpened() and len(crops) < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_idx % step == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.2, 5, minSize=(60, 60))
            if len(faces) > 0:
                x, y, w, h = max(faces, key=lambda r: r[2] * r[3])
                roi = cv2.resize(gray[y : y + h, x : x + w], (200, 200))
                crops.append(roi)
        frame_idx += 1

    cap.release()
    return crops


def check_arrival_status(now_dt: datetime):
    sh, sm = map(int, DARS_BOSHLANISHI.split(":"))
    start_dt = now_dt.replace(hour=sh, minute=sm, second=0, microsecond=0)
    if now_dt > start_dt:
        return "KECH KELDI", "⏰"
    return "ERTA / VAQTIDA KELDI", "✅"


def tg_request(method: str, timeout: int = 30, **kwargs):
    resp = requests.post(f"{API_URL}/{method}", json=kwargs, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    if not data.get("ok"):
        raise RuntimeError(f"Telegram API xatosi ({method}): {data}")
    return data


def send_msg(chat_id, text: str):
    if not BOT_TOKEN:
        print("BOT_TOKEN yo'q. Xabar:\n" + text)
        return
    max_len = 3800
    for i in range(0, len(text), max_len):
        tg_request("sendMessage", chat_id=chat_id, text=text[i : i + max_len])


def download_video_note(file_id: str) -> str:
    info = tg_request("getFile", file_id=file_id)
    file_path = info["result"]["file_path"]
    dl_url = f"https://api.telegram.org/file/bot{BOT_TOKEN}/{file_path}"
    resp = requests.get(dl_url, timeout=30)
    resp.raise_for_status()
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    tmp.write(resp.content)
    tmp.close()
    return tmp.name


def save_student_video(full_name: str, grade: str, crops: list, now_dt: datetime):
    with db_lock:
        conn = sqlite3.connect(DB_FILE)
        cur = conn.cursor()
        cur.execute(
            "SELECT id, folder_key FROM students WHERE LOWER(full_name)=LOWER(?) AND LOWER(grade)=LOWER(?)",
            (full_name, grade),
        )
        row = cur.fetchone()
        now_iso = now_dt.isoformat()

        if row:
            sid, folder_key = row
            cur.execute("UPDATE students SET updated_at=? WHERE id=?", (now_iso, sid))
        else:
            folder_key = safe_key(f"{full_name}_{grade}_{int(time.time())}")
            cur.execute(
                "INSERT INTO students(full_name, grade, folder_key, created_at, updated_at) VALUES(?,?,?,?,?)",
                (full_name, grade, folder_key, now_iso, now_iso),
            )
            sid = cur.lastrowid

        conn.commit()
        conn.close()

    person_dir = os.path.join(FACES_DIR, folder_key)
    os.makedirs(person_dir, exist_ok=True)
    for idx, roi in enumerate(crops[:5]):
        cv2.imwrite(os.path.join(person_dir, f"face_{int(time.time())}_{idx}.jpg"), roi)

    train_model()


def recognize_student_from_crops(crops: list):
    with model_lock:
        if not is_trained:
            return None
        votes = {}
        for roi in crops:
            sid, conf = recognizer.predict(roi)
            if conf < CONFIDENCE_THRESHOLD and sid in student_map:
                votes[sid] = votes.get(sid, 0) + 1
        if not votes:
            return None
        best_sid = max(votes, key=votes.get)
        return best_sid, dict(student_map[best_sid])


def handle_attendance_video(chat_id: int, file_id: str):
    with model_lock:
        trained_now = is_trained
    if not trained_now:
        send_msg(chat_id, "⚠️ Bazada o'quvchi yo'q. Avval /add orqali o'quvchi qo'shing.")
        return

    now_dt = datetime.now(TZ)
    tmp_path = None
    try:
        tmp_path = download_video_note(file_id)
        crops = extract_faces_from_video(tmp_path)
        if not crops:
            send_msg(chat_id, "❌ Dumaloq videoda yuz topilmadi. Yuzni aniqroq ko'rsatib qayta yuboring.")
            return

        result = recognize_student_from_crops(crops)
        if not result:
            send_msg(chat_id, "❌ Noma'lum o'quvchi — baza bilan mos kelmadi.")
            return

        sid, info = result
        att_date = now_dt.strftime("%Y-%m-%d")
        att_time = now_dt.strftime("%H:%M:%S")

        with db_lock:
            conn = sqlite3.connect(DB_FILE)
            cur = conn.cursor()
            cur.execute(
                "SELECT arrival_time, arrival_status, departure_time FROM attendance WHERE student_id=? AND att_date=?",
                (sid, att_date),
            )
            row = cur.fetchone()

            if row is None:
                arrival_status, badge = check_arrival_status(now_dt)
                cur.execute(
                    """
                    INSERT INTO attendance(student_id, att_date, arrival_time, arrival_status, departure_time)
                    VALUES(?,?,?,?,NULL)
                    """,
                    (sid, att_date, att_time, arrival_status),
                )
                conn.commit()
                conn.close()

                msg = (
                    f"{badge} {info['full_name']} ({info['grade']}-sinf)\n"
                    f"Holat: {arrival_status}\n"
                    f"Kelgan vaqt: {att_time} (dars {DARS_BOSHLANISHI})"
                )
            else:
                arrival_time, arrival_status, departure_time = row
                if departure_time is None:
                    cur.execute(
                        "UPDATE attendance SET departure_time=? WHERE student_id=? AND att_date=?",
                        (att_time, sid, att_date),
                    )
                    conn.commit()
                    conn.close()

                    msg = (
                        f"🚪 {info['full_name']} ({info['grade']}-sinf)\n"
                        f"Holat: MAKTABDAN CHIQDI\n"
                        f"Kelgan vaqt: {arrival_time} ({arrival_status})\n"
                        f"Chiqgan vaqt: {att_time}"
                    )
                else:
                    conn.close()
                    msg = (
                        f"ℹ️ {info['full_name']} ({info['grade']}-sinf)\n"
                        f"Bugun ham kelish ({arrival_time}), ham chiqish ({departure_time}) qayd etilgan."
                    )

        if is_older_than_6_months(info["updated_at"], now_dt):
            msg += (
                f"\n\n🔄 Eslatma: {info['full_name']} ({info['grade']}-sinf) yuzi 6 oydan ko'proq oldin olingan. "
                f"/add orqali yangi dumaloq video olib yangilang."
            )

        send_msg(chat_id, msg)
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


def build_class_report_text(grade_filter: str | None, now_dt: datetime) -> str:
    att_date = now_dt.strftime("%Y-%m-%d")
    display_date = now_dt.strftime("%d.%m.%Y")

    with db_lock:
        conn = sqlite3.connect(DB_FILE)
        cur = conn.cursor()
        if grade_filter:
            cur.execute(
                """
                SELECT s.full_name, s.grade, a.arrival_time, a.arrival_status, a.departure_time
                FROM students s
                LEFT JOIN attendance a
                    ON s.id = a.student_id AND a.att_date = ?
                WHERE LOWER(s.grade) = LOWER(?)
                ORDER BY s.full_name ASC
                """,
                (att_date, grade_filter.strip()),
            )
        else:
            cur.execute(
                """
                SELECT s.full_name, s.grade, a.arrival_time, a.arrival_status, a.departure_time
                FROM students s
                LEFT JOIN attendance a
                    ON s.id = a.student_id AND a.att_date = ?
                ORDER BY s.grade ASC, s.full_name ASC
                """,
                (att_date,),
            )
        rows = cur.fetchall()
        conn.close()

    if not rows:
        if grade_filter:
            return f"⚠️ {grade_filter}-sinf bo'yicha bazada o'quvchi topilmadi."
        return "⚠️ Bazada hali o'quvchilar kiritilmagan."

    grouped = {}
    for full_name, grade, arr_time, arr_status, dep_time in rows:
        grouped.setdefault(grade, []).append((full_name, arr_time, arr_status, dep_time))

    if grade_filter:
        title = f"📊 {rows[0][1]}-SINF DAVOMAT HISOBOTI"
    else:
        title = "🏫 KUNLIK UMUMIY DAVOMAT HISOBOTI (BARCHA SINFLAR)"

    lines = [
        title,
        f"📅 Sana: {display_date} | 🕒 Vaqt: {now_dt.strftime('%H:%M:%S')}",
        f"👥 Jami o'quvchilar: {len(rows)} ta | Sinflar: {len(grouped)} ta",
    ]

    for grade, members in grouped.items():
        early_or_ontime = []
        late_students = []
        left_school = []
        not_arrived = []

        for full_name, arr_time, arr_status, dep_time in members:
            if not arr_time:
                not_arrived.append(full_name)
            else:
                if arr_status == "KECH KELDI":
                    late_students.append(f"{full_name} ({arr_time})")
                else:
                    early_or_ontime.append(f"{full_name} ({arr_time})")
                if dep_time:
                    left_school.append(f"{full_name} ({dep_time})")

        lines.extend([
            "",
            "━━━━━━━━━━━━━━",
            f"📘 {grade}-sinf ({len(members)} nafar):",
            f"✅ Erta/vaqtida ({len(early_or_ontime)}): " + (", ".join(early_or_ontime) if early_or_ontime else "Yo'q"),
            f"⏰ Kech kelgan ({len(late_students)}): " + (", ".join(late_students) if late_students else "Yo'q"),
            f"🚪 Chiqib ketgan ({len(left_school)}): " + (", ".join(left_school) if left_school else "Yo'q"),
            f"❌ Kelmagan ({len(not_arrived)}): " + (", ".join(not_arrived) if not_arrived else "Yo'q"),
        ])

    return "\n".join(lines)


def send_class_report(chat_id: int, grade_query: str):
    target_grade = grade_query.strip()
    if not target_grade:
        send_msg(chat_id, "⚠️ Sinfni yozing. Masalan: /sinf 9-A yoki barcha sinf uchun /hisobot")
        return
    report_text = build_class_report_text(target_grade, datetime.now(TZ))
    send_msg(chat_id, report_text)


def send_6_months_report(chat_id: int):
    now_dt = datetime.now(TZ)
    with model_lock:
        snapshot = list(student_map.values())

    outdated = [
        f"• {info['full_name']} ({info['grade']}-sinf)"
        for info in snapshot
        if is_older_than_6_months(info["updated_at"], now_dt)
    ]
    if not outdated:
        send_msg(chat_id, "✅ 6 oydan oshgan va yangilanishi kerak bo'lgan o'quvchi yo'q.")
    else:
        send_msg(
            chat_id,
            "🔄 6 oydan oshgan o'quvchilar (yangi dumaloq video oling):\n" + "\n".join(outdated),
        )


def try_send_scheduled_daily_report(now_dt: datetime):
    if not REPORT_CHAT_ID:
        return
    target_hhmm = KUNLIK_HISOBOT_VAQTI.strip()
    current_hhmm = now_dt.strftime("%H:%M")
    if current_hhmm != target_hhmm:
        return

    report_date = now_dt.strftime("%Y-%m-%d")
    with db_lock:
        conn = sqlite3.connect(DB_FILE)
        cur = conn.cursor()
        cur.execute("SELECT 1 FROM daily_report_log WHERE report_date=?", (report_date,))
        already_sent = cur.fetchone() is not None
        if already_sent:
            conn.close()
            return

        cur.execute(
            "INSERT OR IGNORE INTO daily_report_log(report_date, sent_at) VALUES(?,?)",
            (report_date, now_dt.isoformat()),
        )
        conn.commit()
        conn.close()

    report_text = build_class_report_text(None, now_dt)
    target_chat = int(REPORT_CHAT_ID) if REPORT_CHAT_ID.lstrip("-").isdigit() else REPORT_CHAT_ID
    send_msg(target_chat, report_text)


def scheduler_loop():
    while True:
        try:
            try_send_scheduled_daily_report(datetime.now(TZ))
        except Exception as e:
            print("Avto-hisobot xatosi:", e)
        time.sleep(15)


def run_polling():
    if not BOT_TOKEN:
        raise RuntimeError(
            "BOT_TOKEN muhit o'zgaruvchisini kiriting! Masalan: $env:BOT_TOKEN=\"123456:ABC...\""
        )

    init_db()
    train_model()

    sched_thread = threading.Thread(target=scheduler_loop, daemon=True)
    sched_thread.start()

    offset = None
    print(f"Umumiy Maktab Face ID bot ishga tushdi. Avto-hisobot vaqti: {KUNLIK_HISOBOT_VAQTI}")

    while True:
        try:
            res = tg_request("getUpdates", timeout=25, offset=offset)
            for upd in res.get("result", []):
                offset = upd["update_id"] + 1
                msg = upd.get("message") or {}
                chat_id = msg.get("chat", {}).get("id")
                if not chat_id:
                    continue

                text = (msg.get("text") or "").strip()

                with state_lock:
                    current_state = dict(user_states[chat_id]) if chat_id in user_states else None

                if text == "/start":
                    with state_lock:
                        user_states.pop(chat_id, None)
                    send_msg(
                        chat_id,
                        "🏫 Maktab Face ID Bot (Dumaloq video)\n\n"
                        "/add — O'quvchi qo'shish yoki 6 oylik yuzni yangilash\n"
                        "/sinf 9-A — Bitta sinf bo'yicha davomat hisoboti\n"
                        "/hisobot — Barcha sinflar bo'yicha hozirgi umumiy hisobot\n"
                        "/check_6m — 6 oydan oshgan o'quvchilarni ko'rish\n"
                        "/cancel — Jarayonni bekor qilish\n\n"
                        f"Avtomatik umumiy hisobot vaqti: {KUNLIK_HISOBOT_VAQTI}\n"
                        "Davomat: bolaning yuzini dumaloq video qilib yuboring "
                        "(1-video: kelish, 2-video: chiqish).",
                    )
                elif text == "/cancel":
                    with state_lock:
                        user_states.pop(chat_id, None)
                    send_msg(chat_id, "❌ Jarayon bekor qilindi.")
                elif text == "/add":
                    with state_lock:
                        user_states[chat_id] = {"step": "wait_name"}
                    send_msg(chat_id, "1/3 O'quvchining ism-familiyasini yozing (masalan: Aliyev Vali):")
                elif text == "/hisobot":
                    send_msg(chat_id, build_class_report_text(None, datetime.now(TZ)))
                elif text == "/check_6m":
                    send_6_months_report(chat_id)
                elif text.lower().startswith("/sinf"):
                    parts = text.split(maxsplit=1)
                    grade_arg = parts[1] if len(parts) > 1 else ""
                    send_class_report(chat_id, grade_arg)
                elif current_state and current_state.get("step") == "wait_name":
                    if not text:
                        send_msg(chat_id, "Iltimos, ism-familiya kiriting:")
                    else:
                        with state_lock:
                            user_states[chat_id] = {"step": "wait_grade", "name": text}
                        send_msg(chat_id, "2/3 Sinfini yozing (masalan: 9-A):")
                elif current_state and current_state.get("step") == "wait_grade":
                    if not text:
                        send_msg(chat_id, "Iltimos, sinfni kiriting:")
                    else:
                        with state_lock:
                            user_states[chat_id] = {
                                "step": "wait_video",
                                "name": current_state["name"],
                                "grade": text,
                            }
                        send_msg(
                            chat_id,
                            f"3/3 Endi {current_state['name']} ({text}-sinf) yuzini DUMALOQ VIDEO qilib yuboring.\n"
                            "(Bekor qilish: /cancel)",
                        )
                elif "video_note" in msg:
                    file_id = msg["video_note"]["file_id"]
                    if current_state and current_state.get("step") == "wait_video":
                        tmp_path = None
                        try:
                            tmp_path = download_video_note(file_id)
                            crops = extract_faces_from_video(tmp_path)
                            if not crops:
                                send_msg(chat_id, "❌ Videoda yuz topilmadi. Qayta dumaloq video yuboring.")
                                continue
                            save_student_video(
                                current_state["name"],
                                current_state["grade"],
                                crops,
                                datetime.now(TZ),
                            )
                            send_msg(
                                chat_id,
                                f"✅ Saqlandi: {current_state['name']} ({current_state['grade']}-sinf)\n"
                                f"Kadrlar soni: {min(len(crops), 5)} ta.",
                            )
                            with state_lock:
                                user_states.pop(chat_id, None)
                        finally:
                            if tmp_path and os.path.exists(tmp_path):
                                os.remove(tmp_path)
                    else:
                        handle_attendance_video(chat_id, file_id)
                else:
                    if current_state and current_state.get("step") == "wait_video":
                        send_msg(chat_id, "⚠️ Iltimos, DUMALOQ VIDEO yuboring.")
        except Exception as e:
            print("Polling xatosi:", e)
            time.sleep(2)


if __name__ == "__main__":
    run_polling()