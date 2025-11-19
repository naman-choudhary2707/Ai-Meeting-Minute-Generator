from moviepy.editor import VideoFileClip
import whisper
import os
from transformers import pipeline
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import ParagraphStyle


def video_to_audio(video_path):
    base, ext = os.path.splitext(video_path)
    audio_path = base + ".wav"

    print("🎬 Extracting audio from video...")
    video = VideoFileClip(video_path)
    video.audio.write_audiofile(audio_path)

    print(f"✅ Audio extracted: {audio_path}")
    return audio_path


def transcribe_audio(audio_path):
    print("🤖 Loading Whisper model (base)...")
    model = whisper.load_model("base")

    print("📝 Transcribing audio, please wait...")
    result = model.transcribe(audio_path)

    transcript = result["text"]
    print("\n✅ TRANSCRIPTION COMPLETE\n")
    return transcript


def summarize_text(text):
    summarizer = pipeline(
        "summarization",
        model="pszemraj/long-t5-tglobal-base-16384-book-summary",
        tokenizer="pszemraj/long-t5-tglobal-base-16384-book-summary",
        device_map="auto"
    )

    print("\n🧠 Summarizing text...")
    summary = summarizer(text, max_length=2000, min_length=100, do_sample=False)[0]['summary_text']

    print("\n📌 Formatting summary into bullet points...")
    bullet_points = ""

    for sentence in summary.split("."):
        sentence = sentence.strip()
        if len(sentence) > 3:
            bullet_points += f"• {sentence}.<br/><br/>"

    print("\n✅ BULLET SUMMARY READY\n")
    return bullet_points


def generate_separate_pdfs(transcript, summary, base_filename):
    style = ParagraphStyle(name="Normal", fontSize=11, leading=16)

    transcript_pdf = f"{base_filename}_transcript.pdf"
    doc1 = SimpleDocTemplate(transcript_pdf, pagesize=A4)
    transcript_elements = [
        Paragraph("<b>FULL TRANSCRIPT</b><br/><br/>", style),
        Paragraph(transcript.replace("\n", "<br/>"), style)
    ]
    doc1.build(transcript_elements)
    print(f"📄 Transcript PDF created: {transcript_pdf}")

    summary_pdf = f"{base_filename}_summary.pdf"
    doc2 = SimpleDocTemplate(summary_pdf, pagesize=A4)
    summary_elements = [
        Paragraph("<b>MEETING SUMMARY (Bullet Format)</b><br/><br/>", style),
        Paragraph(summary, style)
    ]
    doc2.build(summary_elements)
    print(f"📄 Summary PDF created: {summary_pdf}")

    return transcript_pdf, summary_pdf


def process_video(video_file):
    print("🔧 Processing started...")

    audio_file = video_to_audio(video_file)
    transcript = transcribe_audio(audio_file)
    summary = summarize_text(transcript)

    base_name = os.path.splitext(os.path.basename(video_file))[0]

    transcript_pdf, summary_pdf = generate_separate_pdfs(transcript, summary, base_name)

    transcript_pdf = os.path.abspath(transcript_pdf)
    summary_pdf = os.path.abspath(summary_pdf)

    print("✅ PROCESS COMPLETED")

    return transcript_pdf, summary_pdf
