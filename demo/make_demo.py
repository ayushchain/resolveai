#!/usr/bin/env python3
"""Generate the ResolveAI demo walkthrough video/GIF/poster.

Every number and scenario quote on screen is captured live from the
real service and eval/results.json at generation time -- nothing is
hand-typed except slide titles and explanatory copy. The headline is
the twenty-fifth, harder, untouched realistic set (classification_
realistic25): the honest number for messy Hinglish/English-mixed
tickets, with its misses and weakest category shown, not hidden.
All evaluation tickets are authored/synthetic, not real customer data.

Output: demo/resolveai-demo.mp4, resolveai-demo.gif, poster.png,
narration.txt (and narration.mp3 with --voiceover).
Requires Pillow + ffmpeg (generation only; the app itself is stdlib).
The poster and demo carry no personal or college information.
"""
import json
import os
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from PIL import Image, ImageDraw, ImageFont

from sandbox import db as sandbox_db
from agent.service import Service
from agent.store import Store

HERE = os.path.dirname(os.path.abspath(__file__))
W, H, FPS = 1280, 720, 12
BG_TOP, BG_BOT = (10, 17, 32), (16, 32, 54)
INK, MUTED, FAINT = (242, 246, 252), (168, 184, 208), (120, 138, 165)
ACCENT, ACCENT2, WARN = (64, 214, 170), (96, 165, 250), (251, 191, 36)
CARD, CARD_LINE = (23, 38, 63), (44, 66, 102)


def _font_path(name, fallback):
    path = "/usr/share/fonts/opentype/inter/" + name
    return path if os.path.exists(path) else fallback


FONT = _font_path("Inter-Regular.otf",
                  "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
MEDIUM = _font_path("Inter-Medium.otf", FONT)
BOLD = _font_path("Inter-Bold.otf",
                  "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")


def font(path, size):
    return ImageFont.truetype(path, size)


def fresh_service():
    tmp = tempfile.mkdtemp()
    sandbox_path = os.path.join(tmp, "sandbox.db")
    sandbox_db.seed(sandbox_path)
    return Service(Store(os.path.join(tmp, "platform.db")),
                   sandbox_path=sandbox_path)


def eval_numbers():
    """Headline numbers, read from the generated eval report only."""
    with open(os.path.join(HERE, "..", "eval", "results.json")) as fh:
        ev = json.load(fh)
    latest = ev["classification_realistic25"]
    per = latest["per_category"]
    weakest = min(per, key=lambda c: per[c]["recall"])
    return {
        "total_cases": sum(ev[k]["total"] for k in ev
                           if k.startswith("classification")),
        "n_sets": sum(1 for k in ev if k.startswith("classification")),
        "correct": latest["correct"],
        "total": latest["total"],
        "accuracy": latest["accuracy"] * 100,
        "misses": latest["total"] - latest["correct"],
        "weakest": weakest,
        "weakest_recall": per[weakest]["recall"],
        "duplicate_precision": per["duplicate"]["precision"],
    }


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
    n = eval_numbers()
    return [
        ("ResolveAI", "THE REAL PROBLEM",
         "Internal requests don't arrive as clean tickets. They arrive "
         "messy — Hinglish and English mixed, half the context missing.",
         ["A duplicate follow-up reads like a fresh bug.",
          "A config or admin change reads like a defect.",
          "An intentional compliance rule gets \"fixed\"."]),
        ("Own the request, don't just ticket it", "HOW IT WORKS",
         "Paste the vague request. ResolveAI asks only the missing "
         "questions, then classifies it — bug, feature, enhancement, "
         "config or duplicate — with a visible explanation.",
         ["Investigates bugs with evidence before assigning anyone.",
          "Follows up until the requester validates closure.",
          "Human approval before any fix. Production never touched.",
          "Learns from corrections — bounded, so one fix can't "
          "poison future triage.",
          "Honest confidence: weak signals report low, never "
          "near-certain."]),
        ("Ambiguous bug, investigated", "LIVE SCENARIO OUTPUT",
         r1["reply"],
         ["Reproduced against the sandbox app first — root cause, "
          "not a guess.",
          "Hypotheses ranked with evidence; patch test-validated on "
          "a working copy.",
          "PR created for engineer approval. Nothing auto-merged."]),
        ("Not every \"bug\" is a bug", "LIVE SCENARIO OUTPUT",
         "Classification history: " + " -> ".join(classes3) + ". "
         + r3["reply"],
         ["Evidence showed an intentional compliance calling window.",
          "No fix attempted — an options ticket instead.",
          "Compliance config cannot be changed through the platform "
          "by any role."]),
        ("Features get a PRD. Conflicts block approval.",
         "PRODUCT, NOT JUST TRIAGE",
         "Versioned PRDs with alternatives, acceptance criteria and "
         "success metrics. Stakeholder conflicts are preserved, never "
         "overwritten, and approval stays blocked until an explicit "
         "resolution is recorded.",
         ["Approved PRDs break into engineering tickets.",
          "Every decision lands in a hash-chained audit log."]),
        ("Measured, not marketed", "HONEST NUMBERS",
         "Classification tested on {total_cases:,} synthetic tickets "
         "across {n_sets} sets. Hardest test yet — a brand-new, "
         "untouched set of {total} harder messy Hinglish/English-mixed "
         "cases, run once: {correct}/{total} = {accuracy:.1f}%. "
         "Duplicate precision {duplicate_precision:.2f}.".format(**n),
         ["Weakest spot, stated plainly: {weakest} recall "
          "{weakest_recall:.2f}. All {misses} misses are listed in "
          "eval/RESULTS.md, not hidden.".format(**n),
          "Authored/synthetic tickets, not real customer data — a "
          "smoke signal, not a production benchmark. Limits in "
          "docs/LIMITATIONS.md."]),
        ("ResolveAI Triage", "WHAT YOU GET",
         "A triage skill for your agent, plus a runnable reference "
         "implementation: one command to run, Python standard library "
         "only, zero API keys.",
         ["Explained classification, evidence-first investigation, "
          "versioned PRDs, guardrails and audit trail.",
          "Built for messy real-world phrasing — and honest about "
          "where it still misses."]),
    ]


def wrap(d, text, fnt, max_width):
    lines, cur = [], ""
    for word in text.split():
        trial = (cur + " " + word).strip()
        if d.textlength(trial, font=fnt) <= max_width or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = word
    if cur:
        lines.append(cur)
    return lines


def background(w=W, h=H):
    img = Image.new("RGB", (w, h), BG_TOP)
    d = ImageDraw.Draw(img)
    for y in range(h):
        t = y / max(h - 1, 1)
        d.line([(0, y), (w, y)], fill=tuple(
            int(BG_TOP[i] + (BG_BOT[i] - BG_TOP[i]) * t) for i in range(3)))
    d.rectangle([0, 0, w, 6], fill=ACCENT)
    return img


def draw_slide(title, kicker, body, bullets, reveal, index, total):
    img = background()
    d = ImageDraw.Draw(img)
    x, maxw = 72, W - 144
    d.text((x, 52), kicker, font=font(BOLD, 19), fill=ACCENT)
    size = 48
    while size > 30 and d.textlength(title, font=font(BOLD, size)) > maxw:
        size -= 2
    d.text((x, 86), title, font=font(BOLD, size), fill=INK)
    body_font = font(FONT, 28)
    lines = wrap(d, body, body_font, maxw - 64)
    card_h = 56 + len(lines) * 40
    y = 168
    d.rounded_rectangle([x, y, x + maxw, y + card_h], 18,
                        fill=CARD, outline=CARD_LINE, width=2)
    ty = y + 28
    for line in lines:
        d.text((x + 32, ty), line, font=body_font, fill=INK)
        ty += 40
    y += card_h + 34
    for i, bullet in enumerate(bullets):
        if i >= reveal:
            break
        d.ellipse([x + 4, y + 10, x + 20, y + 26], fill=ACCENT)
        for line in wrap(d, bullet, font(FONT, 26), maxw - 52):
            d.text((x + 42, y), line, font=font(FONT, 26), fill=MUTED)
            y += 37
        y += 12
    d.text((x, H - 52), "ResolveAI — demo generated from live scenario "
                         "output and eval/results.json",
           font=font(FONT, 19), fill=FAINT)
    label = "%d / %d" % (index + 1, total)
    d.text((W - x - d.textlength(label, font=font(FONT, 19)), H - 52),
           label, font=font(FONT, 19), fill=FAINT)
    bar_w = int(maxw * (index + 1) / total)
    d.rounded_rectangle([x, H - 22, x + maxw, H - 16], 3, fill=CARD_LINE)
    d.rounded_rectangle([x, H - 22, x + bar_w, H - 16], 3, fill=ACCENT)
    return img


def draw_poster(n):
    """Listing poster: product + honest claim only, no personal info."""
    w, h = 1600, 1000
    img = background(w, h)
    d = ImageDraw.Draw(img)
    x = 84
    d.text((x, 72), "AGENT TRIAGE SKILL + REFERENCE IMPLEMENTATION",
           font=font(BOLD, 22), fill=ACCENT)
    d.text((x, 116), "ResolveAI Triage", font=font(BOLD, 84), fill=INK)
    lines = wrap(d, "Paste a vague, messy internal request. Your agent "
                    "owns it end-to-end — asks only what's missing, "
                    "classifies with an explanation, investigates with "
                    "evidence, and follows up to validated closure.",
                 font(FONT, 33), 830)
    y = 232
    for line in lines:
        d.text((x, y), line, font=font(FONT, 33), fill=MUTED)
        y += 47
    chips = ["Bug", "Feature", "Enhancement", "Config", "Duplicate"]
    cx, cy = x, y + 26
    for chip in chips:
        tw = d.textlength(chip, font=font(MEDIUM, 24))
        d.rounded_rectangle([cx, cy, cx + tw + 36, cy + 48], 24,
                            fill=CARD, outline=CARD_LINE, width=2)
        d.text((cx + 18, cy + 10), chip, font=font(MEDIUM, 24), fill=INK)
        cx += tw + 52
    bullets = [
        "Evidence-first bug investigation — no fix without proof",
        "Refuses to \"fix\" intentional compliance rules",
        "Versioned PRDs; stakeholder conflicts block approval",
        "Human approval, RBAC and a hash-chained audit trail",
        "Bounded feedback learning — corrections can't poison triage",
        "Python standard library only · zero API keys",
    ]
    y = cy + 82
    for bullet in bullets:
        d.ellipse([x + 2, y + 11, x + 18, y + 27], fill=ACCENT)
        d.text((x + 38, y), bullet, font=font(FONT, 26), fill=INK)
        y += 42
    # Right-hand mock triage card (illustrative phrasing, labelled).
    card = [1000, 116, 1516, 700]
    d.rounded_rectangle(card, 22, fill=CARD, outline=CARD_LINE, width=2)
    d.text((1040, 148), "MESSY REQUEST IN", font=font(BOLD, 19),
           fill=FAINT)
    sample = ("\"sir, kal se invoice total me GST do baar jud raha "
              "hai, customer ko zyada dikh raha hai, pls check\"")
    ty = 186
    for line in wrap(d, sample, font(FONT, 27), 436):
        d.text((1040, ty), line, font=font(FONT, 27), fill=INK)
        ty += 38
    ty += 18
    d.line([(1040, ty), (1476, ty)], fill=CARD_LINE, width=2)
    ty += 26
    rows = [("Classified", "bug — explained, not guessed"),
            ("Next step", "ask only what's missing"),
            ("Then", "investigate with evidence"),
            ("Closure", "requester validates it")]
    for label, value in rows:
        d.text((1040, ty), label.upper(), font=font(BOLD, 18), fill=ACCENT)
        ty += 28
        for line in wrap(d, value, font(FONT, 26), 436):
            d.text((1040, ty), line, font=font(FONT, 26), fill=MUTED)
            ty += 36
        ty += 14
    # Honest-numbers strip across the bottom.
    strip = [x, 792, w - x, 932]
    d.rounded_rectangle(strip, 20, fill=(13, 26, 46),
                        outline=ACCENT, width=2)
    d.text((x + 36, 820), "MEASURED, NOT MARKETED",
           font=font(BOLD, 20), fill=WARN)
    headline = ("Hardest untouched messy set: {correct}/{total} = "
                "{accuracy:.1f}%  ·  {total_cases:,} synthetic tickets "
                "/ {n_sets} sets  ·  duplicate precision "
                "{duplicate_precision:.2f}".format(**n))
    size = 31
    while size > 20 and d.textlength(
            headline, font=font(BOLD, size)) > w - 2 * x - 72:
        size -= 1
    d.text((x + 36, 852), headline, font=font(BOLD, size), fill=INK)
    caveat = ("Weakest: {weakest} recall {weakest_recall:.2f} · all "
              "{misses} misses listed · authored/synthetic tickets, "
              "not real customer data".format(**n))
    d.text((x + 36, 894), caveat, font=font(FONT, 24), fill=MUTED)
    return img


def narration_text(n=None):
    n = n or eval_numbers()
    return (
        "Internal requests don't arrive as clean tickets. They arrive "
        "messy: Hinglish and English mixed, half the context missing. "
        "A duplicate follow-up reads like a fresh bug; a config "
        "change reads like a defect; a compliance rule gets fixed. "
        "ResolveAI owns the request end to end: it asks only the "
        "missing questions, classifies bug, feature, enhancement, "
        "config or duplicate with a visible explanation, and "
        "investigates with evidence before assigning anyone. When "
        "evidence shows an intentional compliance rule, no fix is "
        "attempted. It learns from human corrections with bounded, "
        "explained influence, so one correction cannot poison future "
        "triage. Weak signals report low confidence, never "
        "near-certain. Features get versioned PRDs, and conflicts block "
        "approval until resolved. Measured, not marketed: "
        "{total_cases:,} synthetic tickets across {n_sets} sets. "
        "Hardest untouched messy set, run once: {correct} out of "
        "{total}, {accuracy:.1f} percent. Duplicate precision "
        "{duplicate_precision:.2f}; weakest, {weakest} recall "
        "{weakest_recall:.2f}; all {misses} misses listed. Authored, "
        "synthetic tickets, not real customer data. ResolveAI "
        "Triage: a skill plus runnable reference implementation, "
        "Python standard library only, zero API keys."
        .format(**n))


def main():
    slides = capture()
    n = eval_numbers()
    narration = narration_text(n)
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
    frame_no = 0
    total_steps = sum(len(b) + 1 for _, _, _, b in slides)
    frames_per_step = FPS
    if audio_secs:
        frames_per_step = max(FPS, int(audio_secs * FPS / total_steps))
    for index, (title, kicker, body, bullets) in enumerate(slides):
        for step in range(len(bullets) + 1):
            img = draw_slide(title, kicker, body, bullets, step,
                             index, len(slides))
            for _ in range(frames_per_step):
                img.save(os.path.join(frames_dir, "f%04d.png" % frame_no))
                frame_no += 1
    poster_path = os.path.join(HERE, "poster.png")
    draw_poster(n).save(poster_path)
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
    for path in (mp4, gif, poster_path, audio,
                 os.path.join(HERE, "narration.txt")):
        if os.path.exists(path):
            print(path, os.path.getsize(path), "bytes")
    print("headline: {correct}/{total} = {accuracy:.1f}% on "
          "{total_cases} synthetic tickets / {n_sets} sets; weakest "
          "{weakest} recall {weakest_recall:.2f}; duplicate precision "
          "{duplicate_precision:.2f}; {misses} misses listed"
          .format(**n))
    if audio_secs:
        print("narration duration: %.1fs" % audio_secs)


if __name__ == "__main__":
    main()
