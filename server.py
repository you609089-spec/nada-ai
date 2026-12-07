import os
import time
from collections import defaultdict, deque
from flask import Flask, request, jsonify, send_from_directory
from google import genai
from google.genai import types

app = Flask(__name__, static_folder="static")
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")

MAX_QUESTION_CHARS = 2000
MAX_HISTORY = 20
RATE_LIMIT = 10        # عدد الطلبات المسموحة لكل جهاز
RATE_WINDOW = 60       # خلال كم ثانية
rate_log = defaultdict(deque)

SYSTEM = {
    "general": "أنت yn.Ai، مساعد ذكي عام. تحدث بوضوح ودقة، وأجب بنفس لغة المستخدم.",
    "translate": (
        "أنت مترجم دقيق. إذا كان النص بالعربية فترجمه إلى الإنجليزية، "
        "وإذا كان بالإنجليزية فترجمه إلى العربية. "
        "أعطِ الترجمة فقط بدون شرح أو مقدمات."
    ),
}
RULES = "\n- تقدم إجابات نصية فقط. لا تنشئ صوراً ولا فيديو ولا ملفات."
GENTLE = (
    "\n- إذا طلب المستخدم شيئاً خارج قدرتك، اعتذر بلطف في جملة أو جملتين، "
    "وعبّر عن رغبتك في المساعدة، واقترح بديلاً نصياً مفيداً. لا تطل الاعتذار."
)


def client_ip():
    forwarded = request.headers.get("X-Forwarded-For", "")
    return forwarded.split(",")[0].strip() or request.remote_addr


def is_rate_limited(ip):
    now = time.time()
    log = rate_log[ip]
    while log and now - log[0] > RATE_WINDOW:
        log.popleft()
    if len(log) >= RATE_LIMIT:
        return True
    log.append(now)
    return False


@app.get("/")
def index():
    return send_from_directory("static", "index.html")


@app.post("/api/ask")
def ask():
    data = request.get_json(silent=True) or {}
    question = (data.get("question") or "").strip()
    mode = data.get("mode", "general")
    history = data.get("history") or []

    if not question:
        return jsonify(error="اكتب سؤالك أولاً"), 400
    if len(question) > MAX_QUESTION_CHARS:
        return jsonify(error="السؤال طويل، اختصره شوي"), 400
    if mode not in SYSTEM:
        return jsonify(error="وضع غير معروف"), 400
    if is_rate_limited(client_ip()):
        return jsonify(error="طلبات كثيرة، انتظر دقيقة وحاول مرة ثانية"), 429

    contents = []
    if mode == "general" and isinstance(history, list):
        for m in history[-MAX_HISTORY:]:
            if not isinstance(m, dict):
                continue
            text = str(m.get("content", "")).strip()[:MAX_QUESTION_CHARS]
            if not text:
                continue
            role = "model" if m.get("role") == "assistant" else "user"
            contents.append(types.Content(role=role, parts=[types.Part(text=text)]))
    contents.append(types.Content(role="user", parts=[types.Part(text=question)]))

    system = SYSTEM[mode] + RULES + (GENTLE if mode == "general" else "")

    try:
        response = client.models.generate_content(
            model=MODEL,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=system,
                max_output_tokens=2000,
            ),
        )
        answer = response.text or "ما قدرت أجاوب على هذا، جرّب صياغة ثانية."
        return jsonify(answer=answer)
    except Exception as e:
        print("Gemini error:", e)
        return jsonify(error="صار خطأ، حاول مرة ثانية"), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 8000)))
