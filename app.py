from flask import Flask, request, jsonify, send_file, render_template
from flask_cors import CORS
from werkzeug.utils import secure_filename
import os
import pathlib
import traceback

# --------- Media / AI Tools ---------
from moviepy.editor import VideoFileClip
import whisper
from transformers import pipeline

# --------- PDF Generation ---------
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph
from reportlab.lib.styles import ParagraphStyle


# ------------------------------------
#        FLASK CONFIGURATION
# ------------------------------------
app = Flask(__name__, template_folder="templates")
CORS(app, origins=["http://127.0.0.1:8000", "http://localhost:8000"])

BASE_DIR = pathlib.Path(__file__).parent.resolve()
UPLOAD_DIR = BASE_DIR / "uploads"
OUTPUT_DIR = BASE_DIR

os.makedirs(UPLOAD_DIR, exist_ok=True)

ALLOWED_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".flv"}
app.config["MAX_CONTENT_LENGTH"] = 600 * 1024 * 1024  # 600MB upload limit


# ------------------------------------
#     LOAD AI MODELS ONLY ONCE
# ------------------------------------
print("\n🤖 Loading AI models (only once)...")
whisper_model = whisper.load_model("base")

summarizer = pipeline(
    "summarization",
    model="pszemraj/long-t5-tglobal-base-16384-book-summary",
    tokenizer="pszemraj/long-t5-tglobal-base-16384-book-summary",
    device_map="auto"
)
print("✅ Models Ready!\n")


# ------------------------------------
#             HELPERS
# ------------------------------------
def allowed_file(filename: str) -> bool:
    return pathlib.Path(filename).suffix.lower() in ALLOWED_EXTENSIONS


def video_to_audio(video_path: str) -> str:
    audio_path = str(pathlib.Path(video_path).with_suffix(".wav"))
    print(f"🎬 Extracting audio → {audio_path}")
    VideoFileClip(video_path).audio.write_audiofile(audio_path, logger=None)
    return audio_path


def transcribe_audio(audio_path: str) -> str:
    print("📝 Transcribing with Whisper...")
    result = whisper_model.transcribe(audio_path)
    return result.get("text", "")


def summarize_long_text(text: str) -> str:
    print("📚 Summarizing text (chunk processing)...")

    words = text.split()
    chunks = [' '.join(words[i:i + 8000]) for i in range(0, len(words), 8000)]

    summaries = [
        summarizer(chunk, max_length=400, min_length=80, do_sample=False)[0]['summary_text']
        for chunk in chunks
    ]

    if len(summaries) > 1:
        print("🔗 Merging chunk summaries...")
        combined = " ".join(summaries)
        return summarizer(combined, max_length=900, min_length=150, do_sample=False)[0]['summary_text']

    return summaries[0]


def format_summary_as_bullets(text: str) -> str:
    import re
    sentences = re.split(r'(?<=[.?!])\s+', text)
    return "<br/><br/>".join([f"• {s.strip()}" for s in sentences if len(s) > 3])


def generate_pdfs(transcript, summary_html, base_name):
    transcript_pdf = OUTPUT_DIR / f"{base_name}_transcript.pdf"
    summary_pdf = OUTPUT_DIR / f"{base_name}_summary.pdf"

    style = ParagraphStyle(name="Normal", fontSize=11, leading=15)

    SimpleDocTemplate(str(transcript_pdf), pagesize=A4).build([
        Paragraph("<b>FULL TRANSCRIPT</b><br/><br/>", style),
        Paragraph(transcript.replace("\n", "<br/>"), style)
    ])

    SimpleDocTemplate(str(summary_pdf), pagesize=A4).build([
        Paragraph("<b>MEETING SUMMARY</b><br/><br/>", style),
        Paragraph(summary_html, style)
    ])

    print(f"📄 PDFs Saved: {transcript_pdf}, {summary_pdf}")
    return str(transcript_pdf.resolve()), str(summary_pdf.resolve())


def process_video(video_path):
    print(f"🚀 Processing: {video_path}")
    audio = video_to_audio(video_path)
    transcript = transcribe_audio(audio)
    summary = summarize_long_text(transcript)
    summary_html = format_summary_as_bullets(summary)
    base = pathlib.Path(video_path).stem
    return generate_pdfs(transcript, summary_html, base)


# ------------------------------------
#              ROUTES
# ------------------------------------

@app.route("/")
def home():
    return render_template("index.html")


@app.post("/upload")
def upload_video():
    try:
        if "file" not in request.files:
            return jsonify({"error": "No file uploaded"}), 400

        file = request.files["file"]
        if not file.filename:
            return jsonify({"error": "No file selected"}), 400

        filename = secure_filename(file.filename)

        if not allowed_file(filename):
            return jsonify({"error": "Unsupported format"}), 400

        save_path = UPLOAD_DIR / filename
        file.save(str(save_path))

        transcript_pdf, summary_pdf = process_video(str(save_path))

        return jsonify({
            "transcript_pdf": os.path.basename(transcript_pdf),
            "summary_pdf": os.path.basename(summary_pdf),
            "transcript_download_url": f"/download?file={os.path.basename(transcript_pdf)}",
            "summary_download_url": f"/download?file={os.path.basename(summary_pdf)}"
        })

    except Exception as e:
        return jsonify({"error": str(e), "trace": traceback.format_exc()}), 500


@app.get("/download")
def download_file_api():
    file_name = request.args.get("file")
    if not file_name:
        return jsonify({"error": "Missing filename"}), 400

    safe_file = secure_filename(file_name)
    file_path = OUTPUT_DIR / safe_file

    if not file_path.exists():
        return jsonify({"error": "File not found"}), 404

    return send_file(str(file_path), as_attachment=True)


# ------------------------------------
#            START SERVER
# ------------------------------------
if __name__ == "__main__":
    print("🚀 Server running: http://127.0.0.1:5000")
    print(f"📂 Upload Folder: {UPLOAD_DIR}")
    print(f"📂 Output Folder: {OUTPUT_DIR}")
    app.run(host="0.0.0.0", port=5000, debug=True)