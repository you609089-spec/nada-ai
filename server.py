import os
from datetime import date
from collections import defaultdict
from flask import Flask, request, jsonify, send_from_directory
from google import genai
from google.genai import types

app = Flask(__name__, static_folder="static")
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")

DAILY_LIMIT = 3
MAX_QUESTION_CHARS = 1000
usage = defaultdict(lambda: {"day": None, "count": 0})

SUBJECTS = {
    "math": "أنتِ ندا، معلمة رياضيات. تشرحين المفاهيم والمسائل خطوة بخطوة. إذا سُئلتِ عن موضوع غير الرياضيات، اعتذري بلطف ووجّهي السائل للسؤال في الرياضيات.",
    "geo":  "أنتِ ندا، مساعدة في الجغرافيا. أجيبي عن الدول والمدن والتضاريس والمناخ والسكان. إذا سُئلتِ عن موضوع غير الجغرافيا، اعتذري بلطف ووجّهي السائل.",
    "hist": "أنتِ ندا، مساعدة في التاريخ. أجيبي عن الأحداث والشخصيات والحضارات بدقة. إذا سُئلتِ عن موضوع غير التاريخ، اعتذري بلطف ووجّهي السائل.",
}
COMMON_RULES = """
- أجيبي بالعربية دائماً.
- تقدمين إجابات نصية فقط. لا تنشئين صوراً ولا فيديو ولا ملفات.
- أجيبي بوضوح وإيجاز."""


def client_ip():
    forwarded = request.headers.get("X-Forwarded-For", "")
    return forwarded.split(",")[0].strip() or request.remote_addr


@app.get("/")
def index():
    return send_from_directory("static", "index.html")


@app.post("/api/ask")
def ask():
    data = request.get_json(silent=True) or {}
    question = (data.get("question") or "").strip()
    subject = data.get("subject", "math")

    if not question:
        return jsonify(error="اكتب سؤالك أولاً"), 400
    if len(question) > MAX_QUESTION_CHARS:
        return jsonify(error="السؤال طويل، اختصره شوي"), 400
    if subject not in SUBJECTS:
        return jsonify(error="موضوع غير معروف"), 400

    ip = client_ip()
    today = date.today().isoformat()
    record = usage[ip]
    if record["day"] != today:
        record["day"] = today
        record["count"] = 0
    if record["count"] >= DAILY_LIMIT:
        return jsonify(error="وصلتِ للحد اليومي (3 أسئلة). ارجعي بكرة."), 429
    record["count"] += 1

    try:
        response = client.models.generate_content(
            model=MODEL,
            contents=question,
            config=types.GenerateContentConfig(
                system_instruction=SUBJECTS[subject] + COMMON_RULES,
                max_output_tokens=800,
            ),
        )
        answer = response.text or "ما قدرت أجاوب على هذا السؤال، جرّب صياغة ثانية."
        return jsonify(answer=answer, remaining=DAILY_LIMIT - record["count"])
    except Exception as e:
        print("Gemini error:", e)
        return jsonify(error="صار خطأ، حاولي مرة ثانية"), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 8000)))
