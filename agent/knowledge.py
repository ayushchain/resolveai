"""Knowledge base: past issues, product docs, business-rules registry, and
TF-IDF duplicate detection (pure stdlib).

The business-rules registry is consulted during classification and
investigation — it is what lets the agent recognise the 7 PM calling block
as an intentional compliance restriction rather than a bug.
"""
import math
import re
from collections import Counter

BUSINESS_RULES = [
    {"id": "BR-1", "name": "Calling window compliance",
     "rule": "Outbound collection calls are permitted only 09:00-19:00 IST. "
             "Blocks outside this window are intentional compliance behaviour, "
             "not defects. Changing the window requires compliance-team approval "
             "outside this platform.",
     "keywords": ["call", "calling", "dialer", "7 pm", "19:00", "after 7"]},
    {"id": "BR-2", "name": "Business timezone",
     "rule": "All business reporting (dashboard, collections totals) uses the "
             "Asia/Kolkata (IST, UTC+5:30) calendar day.",
     "keywords": ["dashboard", "collections", "numbers", "total", "timezone"]},
    {"id": "BR-3", "name": "WhatsApp template approval",
     "rule": "WhatsApp reminders may only use Meta-approved templates. Sends "
             "with an unapproved template fail until approval lands; the "
             "approved fallback template is payment_reminder_v2.",
     "keywords": ["whatsapp", "message", "template", "reminder"]},
    {"id": "BR-4", "name": "Report data handling",
     "rule": "Customer-level collection reports contain PII; any download "
             "feature needs role-restricted access and an audit trail.",
     "keywords": ["report", "download", "export", "csv", "excel", "pdf"]},
]

PAST_ISSUES = [
    {"id": "ISS-101", "title": "WhatsApp reminders not reaching customers",
     "text": "Customers are not receiving WhatsApp payment reminder messages since morning",
     "resolution": "Template payment_reminder_v3 was pending Meta approval; "
                   "switched config back to approved payment_reminder_v2.",
     "class": "config_operational"},
    {"id": "ISS-102", "title": "Dialer slow to connect calls",
     "text": "The dialer is very slow, agents wait long before calls connect",
     "resolution": "Carrier route congestion; failover route enabled, connect "
                   "time back under 4s.",
     "class": "bug"},
    {"id": "ISS-103", "title": "Dashboard totals mismatch with bank statement",
     "text": "Collection dashboard numbers do not match the bank statement totals",
     "resolution": "Bank statement cuts off at 18:00 IST; dashboard is "
                   "real-time. Explained to ops, no code change.",
     "class": "config_operational"},
    {"id": "ISS-104", "title": "Export daily collections for finance tally",
     "text": "Finance team wants daily collections exported for tally reconciliation in their accounting tool",
     "resolution": "Deferred to Q3 roadmap; dashboard screenshot workaround shared.",
     "class": "feature"},
]

PRODUCT_DOCS = [
    {"title": "Collections dashboard",
     "text": "Dashboard shows today's collections, agent-wise breakup and "
             "promise-to-pay tracking. Data is dashboard-only; there is no "
             "report download or export today."},
    {"title": "Agent productivity tooling",
     "text": "Agents manually write call dispositions and summaries after every "
             "call (avg 90 seconds). No AI assistance exists today."},
    {"title": "Dialer",
     "text": "Outbound dialer enforces the 09:00-19:00 IST compliance calling "
             "window and logs blocked attempts."},
]

STOPWORDS = set(
    "the a an is are was were to of in on for and or not we i it "
    "this that with after before since from at by be been has have "
    # Filler / reporting verbs: who said it and how often carry no
    # duplicate signal (recurrence is read from the raw text instead).
    "very simply just again still once more same last time today "
    "morning them they their our your his her its these those versus vs "
    "saying say says said complaining reported reporting chasing asking "
    # Hinglish function words.
    "phir fir se hai hain rahe raha rahi bol bolte nahi nahin ko ka ki "
    "ke me mein par bhi dobara wapas bahut bohot liye wala wali".split())


def _stem(word):
    """Light stemming so paraphrases (reminders/reminder, reaching/reach)
    still match in duplicate detection."""
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    for suffix in ("ing", "ed", "es", "s"):
        if len(word) > 4 and word.endswith(suffix):
            return word[:-len(suffix)]
    return word


SYNONYMS = {
    # Delivery paraphrases all mean the message did/didn't reach people
    # (English + Hinglish: mila/aaya/gaya = received/came/went).
    "landing": "reach", "land": "reach", "landed": "reach",
    "arrived": "reach", "arrive": "reach", "arrives": "reach",
    "arriving": "reach", "delivered": "reach", "delivering": "reach",
    "delivery": "reach", "deliver": "reach", "receiving": "reach",
    "received": "reach", "receive": "reach", "reaching": "reach",
    "reached": "reach", "came": "reach", "come": "reach",
    "comes": "reach", "mila": "reach", "mili": "reach",
    "mile": "reach", "aaya": "reach", "aayi": "reach",
    "aya": "reach", "gaya": "reach", "gayi": "reach",
    # Who is affected: borrowers/clients are the customers here.
    "borrower": "customer", "borrowers": "customer",
    "client": "customer", "clients": "customer",
    # Slowness paraphrases (English + Hinglish der/lagti).
    "der": "slow", "late": "slow", "delay": "slow", "delayed": "slow",
    "slowly": "slow", "wait": "slow", "waiting": "slow",
    "waits": "slow", "ages": "slow", "forever": "slow",
    "idle": "slow", "lagti": "slow", "lagta": "slow",
    "slowness": "slow", "slowdown": "slow", "lagging": "slow",
    "lag": "slow", "lags": "slow",
    "hone": "connect", "connecting": "connect", "connected": "connect",
    "connects": "connect", "connection": "connect",
    # Message / export / reconciliation paraphrases.
    "msg": "message", "sms": "message",
    "exported": "export", "exporting": "export",
    "accounting": "tally", "reconciliation": "tally",
    "reconcile": "tally", "tallying": "tally",
    "mismatch": "match", "mismatched": "match", "antar": "match",
    "failure": "fail", "failing": "fail", "failed": "fail",
    "fails": "fail",
}


def tokens(text):
    # Synonym lookup BEFORE stemming too: "arrived" stems to "arriv",
    # which would never match the "arrived" synonym key.
    out = []
    for t in re.findall(r"[a-z0-9]+", text.lower()):
        if t in STOPWORDS or len(t) <= 2:
            continue
        out.append(SYNONYMS.get(t, SYNONYMS.get(_stem(t), _stem(t))))
    return out


def _tfidf_vectors(docs):
    tokenized = [tokens(d) for d in docs]
    df = Counter()
    for toks in tokenized:
        df.update(set(toks))
    n = len(docs)
    vectors = []
    for toks in tokenized:
        tf = Counter(toks)
        vec = {}
        for term, count in tf.items():
            idf = math.log((1 + n) / (1 + df[term])) + 1.0
            vec[term] = (count / max(len(toks), 1)) * idf
        vectors.append(vec)
    return vectors


def cosine(a, b):
    if not a or not b:
        return 0.0
    dot = sum(a[t] * b.get(t, 0.0) for t in a)
    norm_a = math.sqrt(sum(v * v for v in a.values()))
    norm_b = math.sqrt(sum(v * v for v in b.values()))
    return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0


def find_duplicates(text, extra_docs=None, threshold=0.45):
    """Return past/current issues similar to `text`, best first."""
    corpus = [{"id": p["id"], "title": p["title"], "text": p["text"],
               "resolution": p["resolution"], "class": p["class"]}
              for p in PAST_ISSUES]
    if extra_docs:
        corpus.extend(extra_docs)
    vectors = _tfidf_vectors([text] + [c["text"] for c in corpus])
    query_terms = set(tokens(text))
    scored = []
    for doc, vec in zip(corpus, vectors[1:]):
        cos = cosine(vectors[0], vec)
        doc_terms = set(tokens(doc["text"]))
        overlap = len(query_terms & doc_terms)
        # Containment: what fraction of the shorter report's content
        # terms appear in the other. TF-IDF cosine alone dilutes short
        # paraphrases ("WhatsApp reminder nahi mila") with unique words;
        # containment keeps them recognisable as the same issue.
        containment = (overlap / min(len(query_terms), len(doc_terms))
                       if query_terms and doc_terms else 0.0)
        score = max(cos, containment)
        if score >= threshold:
            scored.append(dict(doc, similarity=round(score, 3),
                               overlap=overlap))
    return sorted(scored, key=lambda d: -d["similarity"])


def relevant_rules(text):
    low = text.lower()
    return [r for r in BUSINESS_RULES
            if any(k in low for k in r["keywords"])]


def relevant_docs(text):
    low = text.lower()
    return [d for d in PRODUCT_DOCS
            if any(w in low for w in tokens(d["title"]))]
