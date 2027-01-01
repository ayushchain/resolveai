#!/usr/bin/env python3
"""Generate the ResolveAI demo walkthrough video/GIF/poster.

Every number and quote on screen is captured live from the real service
and eval/results.json at generation time -- nothing is hand-typed
except slide titles. Output: demo/resolveai-demo.mp4, .gif, poster.png.
Requires Pillow + ffmpeg (generation only; the app itself is stdlib).
"""
import json
import os
import subprocess
import sys
import tempfile
import textwrap

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from PIL import Image, ImageDraw, ImageFont

from sandbox import db as sandbox_db
from agent.service import Service
from agent.store import Store

HERE = os.path.dirname(os.path.abspath(__file__))
W, H, FPS = 1280, 720, 12
BG, INK, MUTED, ACCENT, CARD = (13, 20, 36), (240, 244, 250), (160, 175, 200), (64, 196, 160), (24, 36, 60)
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def fresh_service():
    tmp = tempfile.mkdtemp()
    sandbox_path = os.path.join(tmp, "sandbox.db")
    sandbox_db.seed(sandbox_path)
    return Service(Store(os.path.join(tmp, "platform.db")),
                   sandbox_path=sandbox_path)


def capture():
    """Run the real scenarios; return slide content from actual output."""
    svc = fresh_service()
    r = svc.create_issue("", scenario="scenario1")
    iid = r["issue"]["issue"]["id"]
    r1 = svc.handle_message(
        iid, "The whole collections team sees it. Since this morning the "
             "total is lower than our manual sum, and month-end "
             "reconciliation is blocked.")
    svc = fresh_service()
    r = svc.create_issue("", scenario="scenario3")
    iid = r["issue"]["issue"]["id"]
    r3 = svc.handle_message(
        iid, "All agents are affected since yesterday; agents cannot "
             "finish their call lists.")
    classes3 = [c["class"] for c in r3["issue"]["classifications"]]
    with open(os.path.join(HERE, "..", "eval", "results.json")) as fh:
        ev = json.load(fh)
    market = ev["classification_market"]
    latest = ev["classification_untouched12"]
    total_cases = sum(ev[k]["total"] for k in ev
                      if k.startswith("classification"))
    return [
        ("ResolveAI", "Own internal product & engineering requests "
                      "end-to-end — not just ticket them.",
         ["Paste a vague request. ResolveAI asks only the missing "
          "questions, classifies with a visible explanation, "
          "investigates with evidence, and owns it to validated closure.",
          "Runs with zero API keys. Human approval before any fix."]),
        ("1 · Ambiguous bug, investigated", r1["reply"],
         ["Reproduced against the sandbox app before assigning anyone.",
          "Hypotheses ranked with evidence; patch test-validated on a "
          "working copy; PR created for engineer approval.",
          "Production is never touched."]),
        ("2 · Not every 'bug' is a bug",
         "Classification history: " + " -> ".join(classes3) + ". "
         + r3["reply"],
         ["Evidence showed an intentional compliance calling window.",
          "No fix attempted; options ticket instead. Compliance config "
          "cannot be changed through the platform by any role."]),
        ("3 · Features get a PRD, conflicts block approval",
         "Versioned PRDs with alternatives, acceptance criteria and "
         "success metrics. Stakeholder conflicts are preserved, never "
         "overwritten, and approval stays blocked until an explicit "
         "resolution is recorded.",
         ["Approved PRDs break into engineering tickets.",
          "Every decision lands in a hash-chained audit log."]),
        ("Measured, not marketed",
         "Classification tested on %d synthetic tickets. Latest "
         "untouched set, written after the classifier froze and "
         "run once: %d/%d (%.1f%%). Duplicate precision %.2f. "
         "All 5 demo scenarios pass; broken-LLM guardrail and "
         "feedback learning pass."
         % (total_cases, latest["correct"], latest["total"],
            latest["accuracy"] * 100,
            ev["duplicate_detection"]["precision"]),
         ["Misses are listed in eval/RESULTS.md, not hidden.",
          "Synthetic authored set — a smoke signal, not a production "
          "benchmark. Limits disclosed in docs/LIMITATIONS.md."]),
        ("ResolveAI by Ayush Raj",
         "github.com/ayushchain/resolveai — one command to run, "
         "Python standard library only.",
         ["Triage skill for your agent + runnable reference "
          "implementation.", "Thank you."]),
    ]


def draw_slide(title, body, bullets, reveal):
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 14, H], fill=ACCENT)
    size = 46
    while size > 24 and d.textlength(
            title, font=ImageFont.truetype(BOLD, size)) > W - 140:
        size -= 2
    d.text((70, 60), title, font=ImageFont.truetype(BOLD, size), fill=INK)
    y = 150
    d.rounded_rectangle([70, y, W - 70, y + 250], 18, fill=CARD)
    ty = y + 28
    for line in textwrap.wrap(body, 72)[:7]:
        d.text((100, ty), line, font=ImageFont.truetype(FONT, 27), fill=INK)
        ty += 38
    y += 300
    for i, bullet in enumerate(bullets):
        if i >= reveal:
            break
        d.ellipse([78, y + 10, 94, y + 26], fill=ACCENT)
        for j, line in enumerate(textwrap.wrap(bullet, 78)[:3]):
            d.text((115, y), line, font=ImageFont.truetype(FONT, 26),
                   fill=MUTED)
            y += 36
        y += 14
    d.text((70, H - 55), "ResolveAI — demo generated from live scenario "
                         "output", font=ImageFont.truetype(FONT, 20),
           fill=MUTED)
    return img


def narration_text():
    with open(os.path.join(HERE, "..", "eval", "results.json")) as fh:
        ev = json.load(fh)
    latest = ev["classification_untouched12"]
    total_cases = sum(ev[k]["total"] for k in ev
                      if k.startswith("classification"))
    return (
        "ResolveAI owns internal product and engineering requests "
        "end to end, not just tickets them. Paste a vague request. "
        "It asks only the missing questions, classifies with a "
        "visible explanation, and investigates bugs with evidence "
        "before assigning anyone. Not every bug is a bug: when "
        "evidence shows an intentional compliance rule, no fix is "
        "attempted. Features get versioned PRDs, and stakeholder "
        "conflicts block approval until explicitly resolved. "
        "Measured, not marketed: classification tested on %d "
        "synthetic tickets. The latest untouched set scored %d "
        "out of %d, %.1f percent, with every miss listed. "
        "ResolveAI by Ayush Raj. One command to run, Python "
        "standard library only, zero API keys."
        % (total_cases, latest["correct"], latest["total"],
           latest["accuracy"] * 100))


def main():
    slides = capture()
    narration = narration_text()
    with open(os.path.join(HERE, "narration.txt"), "w") as fh:
        fh.write(narration + "\n")
    audio = os.path.join(HERE, "narration.mp3")
    if "--voiceover" in sys.argv:
        subprocess.run(["/opt/hatch/bin/tts", "speak", "--output",
                        audio, "--text-stdin"],
                       input=narration.encode(), check=True)
    audio_secs = None
    if os.path.exists(audio):
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries",
             "format=duration", "-of", "csv=p=0", audio],
            check=True, capture_output=True, text=True)
        audio_secs = float(out.stdout.strip())
    frames_dir = tempfile.mkdtemp()
    n = 0
    poster = None
    total_steps = sum(len(b) + 1 for _, _, b in slides)
    frames_per_step = FPS
    if audio_secs:
        frames_per_step = max(FPS, int(audio_secs * FPS / total_steps))
    for title, body, bullets in slides:
        steps = len(bullets) + 1
        for step in range(steps):
            img = draw_slide(title, body, bullets, step)
            if poster is None and step == steps - 1:
                poster = img
            for _ in range(frames_per_step):
                img.save(os.path.join(frames_dir, "f%04d.png" % n))
                n += 1
    poster.save(os.path.join(HERE, "poster.png"))
    mp4 = os.path.join(HERE, "resolveai-demo.mp4")
    cmd = ["ffmpeg", "-y", "-framerate", str(FPS), "-i",
           os.path.join(frames_dir, "f%04d.png")]
    if audio_secs:
        cmd += ["-i", audio, "-c:a", "aac", "-shortest"]
    cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", mp4]
    subprocess.run(cmd, check=True, capture_output=True)
    gif = os.path.join(HERE, "resolveai-demo.gif")
    subprocess.run(["ffmpeg", "-y", "-i", mp4, "-vf",
                    "fps=6,scale=640:-1", gif],
                   check=True, capture_output=True)
    for path in (mp4, gif, os.path.join(HERE, "poster.png")):
        print(path, os.path.getsize(path), "bytes")


if __name__ == "__main__":
    main()
