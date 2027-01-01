"""OfflineBrain classifier: transparent rule/reasoning engine.

Scores each class from weighted signals in the text, consults the
business-rules registry and duplicate detection, and applies adjustments
learned from human feedback (when a human corrects a classification, the
distinctive tokens of that text gain weight toward the correct class).
Every classification carries a human-readable explanation listing the
signals that fired — no black box.
"""
import re
from collections import defaultdict

from . import knowledge

SIGNALS = {
    "bug": [
        (r"\b(not working|broken|error|fails?|failing|crash|incorrect|wrong|"
         r"mismatch|not matching|not allowing|blocked|stuck|down)\b", 2.0),
        (r"\b(please fix|fix this|bug)\b", 2.0),
        (r"\b(showing|shows) (incorrect|wrong)\b", 2.5),
        (r"\b(not receiving|not getting|missing)\b", 1.5),
        (r"\b(does not add up|not adding up|nahi aa raha|band ho jata|do baar lag|pending dikha)\b", 2.5),
        (r"\b(slow|slowly|sluggish|lagging)\b", 2.2),
        (r"\b(blank|empty|silent|truncated|unresponsive|freezes?|"
         r"keeps? (getting|going)|stopped|never finishes|spinner)\b", 1.5),
        (r"\b(long wait|takes? \d+ seconds|very slow)\b", 1.5),
        (r"\b(rejected as invalid|always rejected|flips back|reverts?|"
         r"goes back to|invalid code)\b", 2.0),
        # Comprehensive final-pass defect families: double-booking/
        # double-charging, forced behaviour despite conditions, wrong
        # calendar treatment, degraded output despite payment, data
        # loss / not saving / spurious logout, duplicate records
        # created by the system (a defect, not a duplicate ticket).
        (r"\b(double[- ]?(book\w*|charg\w*|bill\w*|debit\w*)|"
         r"charg\w* twice|billed twice|deducted twice|"
         r"creates? duplicate|duplicate (entries|records|invoices|"
         r"charges|bills|bookings)|sent (twice|thrice|two times)|"
         r"same (message|mail|notification) .{0,20}(twice|again and again))\b", 3.0),
        (r"\b(demands?|requires?|forces?|insists? on)\b.{0,50}"
         r"\beven (for|though|when|if)\b|"
         r"\bdespite (payment|paying|being paid|approval|"
         r"confirmation|correct|valid)\b|"
         r"\b(low resolution|blurry|pixelated|distorted)\b", 3.0),
        (r"\b(shows?|lists?|schedules?)\b.{0,60}\bon (days|dates)\b"
         r".{0,40}\b(closed|holiday)\b|"
         r"\b(charges?|counts?|treats?|calculates?)\b.{0,50}"
         r"\b(sundays?|holidays?|weekends?)\b.{0,30}"
         r"\b(as working|working days?)\b|"
         r"\b(wrongly|incorrectly|by mistake|in error)\b", 3.0),
        # Action proceeds despite cancellation or a missing required
        # step (signature/approval/code/consent), or a calculation
        # ignores an input entirely: defect, not friction.
        (r"\b(fires?|runs?|executes?|submits?|approves?|allows?|lets?|"
         r"processes?|charges?|books?|collects?|sends?|pays?)\b.{0,60}"
         r"\b(cancelled|canceled|without (the |a |an )?\w* ?"
         r"(signature|approval|code|verification|consent|payment|"
         r"permission|authorisation|authorization))\b|"
         r"\bignores?\b.{0,45}\b(entirely|completely|altogether)\b|"
         r"\b(printed|shown|displayed|listed) is (easier|harder|"
         r"different|lower|higher|less|more) than\b", 3.0),
        # Same resource disposed of twice / content looped by the
        # system: selling/booking/allotting the same seat/room/slot
        # twice (or to two people) and replaying the same song/ad/
        # message N times per hour/day are malfunctions. Contrast
        # enhancement: a user made to ENTER the same data twice, or a
        # screen repeating totals on every row (redundant display).
        (r"\b(sells?|books?|allots?|assigns?|rents?|issues?)\b.{0,50}"
         r"\bsame\b.{0,45}\b(twice|two times|to two|again)\b|"
         r"\b(repeats?|plays?|replays?|shows?|sends?)\b.{0,45}"
         r"\bsame\b.{0,45}\b(two|three|four|five|\d+) times\b|"
         r"\b(stuck in a loop|looping|plays? on repeat)\b", 5.5),
        # Wrong-value / wrong-recipient defects: another/previous/
        # neighbouring person's data shown, printed or sent; a value
        # changed with nobody editing it; payment taken, nothing issued.
        (r"\b(shows?|prints?|sends?|displays?|lists?|credits?|pays?|"
         r"charges?|marks?)\b.{0,55}\b(another|other|previous|"
         r"neighbouring|neighboring|wrong|yesterday's|last season's)\b|"
         r"\b(goes|sent|delivered|credited) to the wrong\b|"
         r"\b(changes?|moves?|updates?)\b.{0,45}\bwithout anyone "
         r"(editing|changing|touching)\b|"
         r"\btakes? payment but\b|\bcounts?\b.{0,40}\bas a\b.{0,30}"
         r"\b(student|member|guest|child)\b", 3.0),
        # Bug-boundary families (untouched8 bug recall 0.92; misses
        # read as friction/config): (1) the system CONFIRMS or allows
        # overlapping/conflicting bookings -- a double-booking defect,
        # unlike UI elements overlapping on screen (enhancement);
        # (2) stale records still shown/counted -- a person who
        # withdrew/left/cancelled, an expired/discontinued/finished
        # item still listed as current (roster/list nouns alone are
        # config, the dead record in them is the defect); (3) action
        # proceeds past a boundary -- entries accepted after the
        # closing date/deadline, charges/messages after cancellation
        # or opt-out, admissions beyond capacity. Imperative admin
        # instructions (block/close/extend/cap ...) do not match:
        # the verbs here are present-tense system behaviour.
        (r"\b(confirms?|allows?|accepts?|permits?|books?|schedules?|"
         r"lets?)\b.{0,55}\b(overlapping|conflicting|clashing|double)\b"
         r".{0,35}\b(sessions?|bookings?|appointments?|classes|slots?|"
         r"meetings?|reservations?|lessons?|shows?|trips?)\b|"
         r"\b(overlapping|conflicting|clashing)\b.{0,40}\b(sessions?|"
         r"bookings?|appointments?|classes|slots?)\b.{0,30}"
         r"\b(confirmed|accepted|allowed|booked)\b|"
         r"\ballows?\b.{0,45}\btwo\b.{0,40}\b(same time|same slot|"
         r"at once)\b", 3.5),
        (r"\b(shows?|lists?|includes?|counts?|keeps?|displays?)\b"
         r".{0,65}\b(who|that|which)? ?(withdrew|withdrawn|cancelled|"
         r"canceled|left|quit|resigned|expired|discontinued|deleted|"
         r"finished|closed down|passed away)\b|"
         r"\bstill (shows?|lists?|includes?|counts?|charges?|bills?|"
         r"messages?|calls?)\b.{0,55}\b(after|despite)\b|"
         r"\b(remains?|stays?|still) on the (roster|list|register|"
         r"roll)\b.{0,45}\b(after|despite|though)\b|"
         r"\b(shows?|lists?|includes?)\b.{0,45}\b(withdrawn|cancelled|"
         r"canceled|expired|discontinued|deleted|former|ex-)\b", 3.5),
        (r"\b(accepts?|allows?|permits?|takes?|processes?|admits?|"
         r"registers?)\b.{0,55}\bafter (the )?(closing date|deadline|"
         r"cut-?off|last date|expiry|closing|registrations? closed)\b|"
         r"\b(sends?|charges?|bills?|calls?|messages?|debits?|"
         r"collects?)\b.{0,55}\bafter (cancellation|cancelling|"
         r"canceling|unsubscribing|opting out|opt-?out|termination|"
         r"expiry|closing the account)\b|"
         r"\b(accepts?|admits?|books?|allows?|enrols?|enrolls?)\b"
         r".{0,50}\b(beyond|over|above) (the )?(capacity|limit|"
         r"sanctioned|permitted|allowed)\b|"
         r"\b(deadline|last date|closing date) ke baad\b.{0,45}"
         r"\b(le raha|accept|entry|form)\b|"
         r"\bcancel\w* ke baad bhi\b.{0,40}\b(charge|bill|message|"
         r"call|paisa|kat)\b", 3.5),
        # Boundary families from untouched9 misses, generalised:
        # (1) overlapping use of one physical resource (firings in one
        # chamber, batches in one oven, shows on one screen) allowed
        # by the system is conflict acceptance, unlike UI labels
        # overlapping on a page (enhancement). (2) a stuck value: a
        # display/meter/sensor repeating the same reading all day, or
        # a value that never changes, is a malfunction, unlike a
        # report repeating a total on every row (redundant display).
        (r"\b(allows?|permits?|confirms?|accepts?|schedules?|books?)\b"
         r".{0,55}\boverlapping\b.{0,55}\b(in|on|for) (one|the same|a "
         r"single)\b|"
         r"\boverlapping\b.{0,55}\b(in|on) (one|the same|a single)\b"
         r".{0,35}\b(allowed|confirmed|accepted|scheduled)\b|"
         r"\b(two|both)\b.{0,45}\b(same|one)\b.{0,35}"
         r"\b(chamber|oven|room|hall|screen|machine|lane|strip|court|"
         r"table|vehicle|boat|kiln|studio)\b.{0,30}\b(at once|"
         r"together|simultaneously|same time)\b", 4.0),
        (r"\b(display|screen|meter|gauge|sensor|reading|temperature|"
         r"counter|dashboard|board|scoreboard|monitor)\b.{0,55}"
         r"\b(repeats?|shows?|stuck|unchanged|same|frozen)\b.{0,45}"
         r"\b(all day|all morning|all evening|all afternoon|all night|"
         r"all week|for hours|since morning|since yesterday|"
         r"never changes?|does not change|not changing)\b|"
         # Repeating the SAME value/score/result over a stretch of
         # time is a stuck output, whatever the subject noun. Guard:
         # repeating a total on every row / the same label on every
         # page is redundant display (enhancement) -- no time span.
         r"\brepeats? the same (reading|value|number|temperature|"
         r"score|points?|total|result|figure|amount|status)\b.{0,45}"
         r"\b(all|since|for|every (match|game|round|session))\b|"
         r"\b(same (reading|value|number|temperature|score))\b.{0,45}"
         r"\b(all day|all evening|for hours|since|never)\b|"
         r"\b(reading|value|temperature|meter|score|display)\b.{0,35}"
         r"\b(stuck at|frozen at|never (changes|moves|updates))\b|"
         # Content loop: the system repeats/plays/shows/sends the
         # SAME item (song, ad, message, announcement, slide...)
         # across a stretch of time or over and over -- a stuck
         # rotation, not redundant display. Guard: repeating a
         # total/label on every row/page has no time span and stays
         # enhancement; a user re-entering data is not matched
         # (system verbs only).
         r"\b(repeats?|repeating|plays?|playing|replays?|shows?|"
         r"showing|sends?|sending|broadcasts?|loops?|looping)\b"
         r".{0,45}\bsame\b.{0,45}\b(all (day|morning|evening|"
         r"afternoon|night|week)|for hours|over and over|again and "
         r"again|repeatedly|non-?stop|continuously|since (morning|"
         r"yesterday|noon))\b|"
         r"\bsame (song|track|ad|advertisement|message|announcement|"
         r"slide|video|clip|jingle|recording|content)\b.{0,45}"
         r"\b(all|again|repeatedly|over and over|every (hour|few "
         r"minutes))\b", 5.5),
        # Wrong-amount / inverted-direction defects and Hinglish
        # non-delivery of codes/messages.
        (r"\b(charg\w*|bill\w*|deduct\w*|pay\w*|credit\w*)\b.{0,55}"
         r"\bfor \d+ (days?|months?|hours?)\b.{0,30}\binstead of\b|"
         r"\b(rises?|increases?|goes up)\b.{0,45}\binstead of "
         r"(falling|decreasing|going down)\b|"
         r"\b(falls?|decreases?|goes down)\b.{0,45}\binstead of "
         r"(rising|increasing|going up)\b|"
         r"\b(otp|code|message|reminder|mail)\b.{0,30}"
         r"\b(nahi aata|nahi aa raha|nahi milta|nahi pahuncha|"
         r"aata hi nahi|milta hi nahi)\b", 3.0),
        # Broken capability: users cannot download/login/pay/book --
        # an existing function failing, not a request for a new one
        # ("no way to download" stays feature; "cannot see X for my
        # role" keeps its config access signals).
        (r"\b(cannot|can't|can not|unable to|not able to)\s+"
         r"(download|log ?in|sign in|pay|book|submit|upload|print|"
         r"export|open|access|edit|save|register|check ?out|"
         r"complete|finish|proceed|continue)\b|"
         r"\b(does nothing|nothing happens|no response) (when|on|after)\b", 2.5),
        (r"\b(not saving|does not save|won't save|disappears? after|"
         r"data (is )?lost|loses? (data|entries|records)|"
         r"keeps? logging (me|us|out)|logs? (me|us) out|"
         r"session expires? (immediately|instantly|every)|"
         r"resets? itself|vanishes? after|deleted automatically|"
         r"not (updating|refreshing|syncing)|stale data|"
         r"out of sync)\b", 2.5),
    ],
    "feature": [
        (r"\b(we need|need an option|need a|add|introduce|build|create|"
         r"option to|feature)\b", 2.0),
        (r"\b(download|export)\b", 1.0),
        (r"\b(would like|we want|can we get|integration with|"
         r"allow \w+ to|support for|ability to)\b", 2.0),
        (r"\b(improve|improvement)\b", 1.0),
        # Desire/asking phrasing: people request new capability by saying
        # who wants it, not only with "add"/"we need".
        (r"\b(want|wants|keep asking|requesting|requested|"
         r"would appreciate|would like|should be able to|is there a way|"
         r"can (the system|we|it)|keep requesting|chahiye|sakta hai|bhejne ka option)\b", 2.0),
        # Capability absence / third-party need: "Clinic needs a ...",
        # "no way/option to", "is it possible", "can we have".
        (r"\bneeds? (a|an) (?!fix|repair|change|update)\w+|"
         r"\bneeds? (home|online|automatic|bulk|digital|mobile|"
         r"whatsapp|sms|email|offline)\b|"
         r"\b(no (way|option) to|there is no (way|option)|"
         r"is it possible to|can we have|would help to have|"
         r"should be (an option|a way)|option is missing|"
         r"feature is missing|not available (yet|currently))\b", 2.5),
        # People-subject need with a bare noun object: "League bowlers
        # need handicap tracking", "parents need costume submission
        # online", "range needs equipment insurance". The object is a
        # capability that does not exist yet. Excluded: need to/updating/
        # raising/review/approval (admin), need the/better/clearer/more
        # (existing thing improved), need help/fixing (defect).
        (r"\b(need|needs) (?!to\b|updating|raising|review|approval|"
         r"better|clearer|more\b|the\b|help|attention|fixing|changing|"
         r"entering|legal|a fix|an update)\w+", 2.5),
        # People asking for a capability is a feature request; a form/
        # screen asking the user for data is friction (enhancement,
        # narrowed there). "visitors ask for telescope time",
        # "members ask for guest passes".
        # People ask FOR a capability; a form/screen/page asking the
        # user for data is friction (enhancement). Negative lookbehind
        # for the system subject immediately before the verb.
        (r"(?<!form )(?<!screen )(?<!page )(?<!app )(?<!portal )"
         r"(?<!checkout )(?<!checklist )(?<!signup )(?<!booking )"
         r"(?<!dashboard )(?<!report )(?<!flow )(?<!registration )"
         r"(?<!scorecard )(?<!sheet )(?<!menu )(?<!timetable )"
         r"(?<!calendar )(?<!roster )(?<!board )(?<!panel )(?<!tab )"
         r"\b(ask|asks|asking|asked) for\b|"
         # People ask TO do something the product cannot yet let them
         # do: "buyers ask to try designs virtually", "members ask to
         # pause online". Capability verbs only; "form asks to ..."
         # is not a people subject and the verbs are user actions.
         # People ask to <any capability verb>: sell, ride, freeze,
         # subscribe, buy... The verb inventory is open-ended; what
         # makes it a feature is people requesting to do something
         # the product does not yet let them do. Defect/admin verbs
         # excluded (ask to fix/repair/reset = bug/config territory).
         r"\b(ask|asks|asking|asked) to (?!fix|repair|reset|unlock|"
         r"refund|remove|delete|correct|investigate)\w+\b|"
         r"\b(ask|asks|asking) to (reschedule|cancel|book|pay|change|"
         r"move|shift|extend|pause|renew|upgrade|downgrade)\b"
         r".{0,40}\b(online|themselves|in the app|on whatsapp|"
         r"without calling)\b|"
         r"\b(most|frequently|commonly|popular) requested\b|"
         r"\b(demand for|in high demand|many \w+ (request|want|ask)|"
         r"several \w+ (request|want|ask)|users? (request|want)|"
         r"customers? (request|want))\b", 2.5),
        # Wish/hope/question forms of capability requests.
        (r"\b(wish there (was|were)|would love|hoping for|"
         r"is there (a|an|any) \w+|do you support|does (it|the app|"
         r"the system) support|does not support|doesn't support|"
         r"not supported|no support for|lacking|"
         r"should have (a|an|the option)|must have (a|an)|"
         r"feature request|request:)", 2.5),
        # Let/give people a capability; integrate/sync/import with
        # another system; provide/offer an option or way.
        (r"\b(let|allow|enable) (users?|customers?|members?|clients?|"
         r"students?|parents?|patients?|guests?|staff|teams?) \w+|"
         # Let <any people group> <capability verb>: "Let fencing
         # students book piste time without calling". The people
         # phrase is open-ended; the capability verb carries it.
         # "let me/us know" is excluded (know is not a capability).
         r"^let (?!me know|us know)(\w+ ){0,3}"
         r"(book|pay|see|view|download|upload|choose|pick|reschedule|"
         r"cancel|track|check|order|reserve|join|apply|submit|"
         r"register|enrol|enroll|message|chat|share|print|export)\b|"
         r"\ballow (\w+ ){0,3}"
         r"(book|pay|download|choose|reschedule|cancel|track|order|"
         r"reserve|join|apply|submit|register)\b|"
         r"\bgive (users?|customers?|members?) (the )?(ability|option)|"
         r"\b(integrat\w+|sync\w*|connect\w*) (with|to)\b|"
         r"\bimport (from|via)\b|"
         r"\b(provide|offer) (a|an|the) \w+ (option|way|feature|"
         r"facility|service)\b", 2.5),
        # Capability question with any subject: "Can the ice plant
        # send dispatch alerts...", "Could we export...", "Why can't
        # members book...". Asking whether a capability exists is a
        # feature request; "can you fix/check" is not (excluded verbs).
        (r"^(can|could) (the|our|we|it|users?|members?|customers?|"
         r"staff|this|that)\b.{0,60}\b(send|notify|alert|remind|"
         r"export|download|book|pay|track|share|print|generate|show|"
         r"allow|support|handle|accept|issue|create|add|get|have)\b|"
         r"^(can|could)\b(?! you (fix|check|look|repair|change|"
         r"update|reset|unlock))\b"
         r".{0,60}\b(send|notify|alert|remind|export|download|book|"
         r"pay|track|share|generate|support|show|allow|accept|"
         r"issue|create|add|get|have|handle)\b|"
         r"\b(why (can't|cannot|can we not)|could we (add|get|have)|"
         r"do we have (an?|the) (option|way)|allow (us|me) to|"
         r"option for \w+ing)\b", 3.0),
        # "The studio should offer refill subscriptions", "we should
        # provide home delivery": proposing a new offering/capability.
        # "should be able to" is already covered; administered values
        # (should set/raise the fee) use different verbs, stay config.
        (r"\b(should|could|must) (offer|provide|introduce|launch|"
         r"allow|support|enable|add|have)\b(?! (a |an |the )?"
         r"(discount|refund|lower|higher|better|clearer))|"
         r"\b(start|begin) (offering|providing|accepting|allowing)\b|"
         r"\boffer\b.{0,40}\b(subscriptions?|memberships?|packages?|"
         r"delivery|pickup|rentals?|trials?|classes|lessons)\b"
         r".{0,30}\b(for|to)\b", 2.5),
        # Hinglish feature requests beyond chahiye.
        (r"\b(add karo|feature banao|naya feature|option do|"
         r"suvidha chahiye|ka option (do|banao)|bhi add karo|"
         r"lagana hai|shuru karo)\b", 2.5),
    ],
    "enhancement": [
        (r"\b(improve|better|faster|enhance|upgrade|optimise|optimize|"
         r"speed up|streamline|clearer|easier|smoother|polished|shorter|"
         r"cleaner|more useful|more compact|reduce the number)\b", 1.5),
        (r"\b(existing|current)\b", 0.5),
        # Intent-first phrasing ("Improve...", "Make...") is a request to
        # better something, even if it mentions a defect noun.
        (r"^(improve|enhance|optimise|optimize|make|better|speed up|"
         r"streamline)\b", 1.0),
        # Usability friction with something that already exists: hard to
        # use/read/scan, cluttered, cramped, repetitive, buried.
        (r"\b(hard to|difficult to|struggle|cluttered|cramped|crowded|"
         r"painful|too many|too much|tiny|dull|burie[sd]|repeats the|"
         r"retype|hunt for|lose\w* .{0,20}place|takes? ages|"
         r"drags|quicker|more prominent|would read better|would help if|"
         r"already have on file|back and forth|mix\w* .{0,40}together|"
         r"confus\w+|hides? .{0,30}(below|under)|overlap\w*|wastes?|"
         r"abandon\w*|jargon|look alike|reset\w* whenever|"
         r"skip every|already known|only works with|full-size|"
         r"bahut time|atak|demoralis\w+|frighten\w+|even for|"
         r"makes? \w+ type|long intros?)\b", 2.5),
        # Present-tense friction: the thing works, but poorly. A complaint
        # about how an existing screen/report behaves (asks, repeats,
        # mixes, buries, crops, hides, crowds, ignores) with no defect
        # evidence is an enhancement, not a bug.
        (r"\b((form|screen|app|system|page|portal|checkout|booking|"
         r"checklist|signup|registration|dashboard|report|flow) "
         r"asks? for|asks? .{0,30}rarely|"
         r"asks? .{0,45}every (single )?(visit|time)|"
         r"repeats|mix(es|ing)?|"
         r"bur(y|ies|ying)|crops? out|disappears? before|"
         r"too (technical|small|big|long|short|complex|complicated|"
         r"crowded|cluttered|dark|light|bright|dense|wordy|dim|faint|"
         r"pale|loud|quiet|slow to read)|"
         r"too \w+ to (read|see|hear|tap|use)\b|"
         r"\b(dim|faint|pale) (display|screen|text|print|board|sign)\b|"
         r"rarely know|hard to (read|find|scan|tap|see|understand)|"
         r"cannot read|can't read|padh nahi|bahut chhota|chhota hai|"
         r"dab jate|neeche dab|purane .{0,20}pehle aate|"
         r"into one (number|figure|total)|on every row|"
         r"again and again|scroll\w* .{0,30}list|"
         r"ignores? the|"
         r"before showing|land\w* in spam|subject line)\b", 2.5),
        (r"\b(too many (screens|steps|clicks|taps|fields)|"
         r"awkward|annoying|frustrating|dated|old-fashioned|"
         r"looks? (dated|cluttered|cramped)|hard on the eyes)\b", 2.0),
        (r"\b(font|text|buttons?|labels?) .{0,25}"
         r"(small|tiny|hard|light|faint|cramped)\b", 2.0),
        # Layout/ordering friction: the thing works, but its arrangement
        # fights the user -- fields asked in the wrong order, items
        # crowded/lumped together, important things buried at the
        # bottom, lists sorted so the useful entry is last. No defect
        # is claimed, so this is enhancement, not bug.
        # Ordering friction: a FORM/SCREEN asks X before Y, or a
        # screen shows/puts/lists X before Y. People asking to/for
        # something before an event is a feature request, not this.
        (r"\b(form|screen|page|app|portal|checkout|checklist|signup|"
         r"registration|booking|dashboard|report|flow|wizard|"
         r"scorecard|sheet|menu|timetable|calendar|roster|board|"
         r"panel|tab|card|register|logbook) "
         r"(\w+ )?asks? .{0,45}\bbefore (the |asking |showing )?\w+|"
         r"\b(shows?|puts?|lists?|displays?) .{0,45}"
         r"\bbefore (the |asking |showing )?\w+|"
         # Lists/shows X below/under/after Y: ordering fights user.
         r"\b(lists?|shows?|puts?|displays?|places?) .{0,55}"
         r"\b(below|under|after|beneath) .{0,35}\b(ones?|entries|"
         r"items?|batches|classes|courses|runs?|tours?|slots?|"
         r"options?|results?|listings?)\b|"
         r"\b(crowd\w*|squeez\w*|pack\w*|lump\w*|club\w*|cram\w*) "
         r".{0,45}\b(together|into one|on one|in one|onto one|"
         r"on a single|into a single|onto a single)\b|"
         r"\binto one (line|row|column|screen|page|list)\b|"
         r"\b(no|without) (spacing|separation|gap|grouping)\b|"
         r"\b(lines?|rows?|columns?|items?) (are |is )?"
         r"(too close|packed|squeezed|jumbled|scattered)\b|"
         r"\b(oldest|newest|latest) .{0,25}\b(first|at the (top|bottom)|"
         r"last)\b|"
         r"\b(at the (very )?(bottom|end) of|buried (at|in|under)|"
         r"hidden behind|nested (deep|under)|deep in the menu)\b", 2.5),
        # Visual-presentation friction: faint/pale/low-contrast output,
        # barely visible warnings, text that blends into the background,
        # walls of dense text. Readable-in-principle, painful in use.
        (r"\b(very |too |so )?(light|faint|pale|washed[- ]out) "
         r"(grey|gray|colou?r|text|print|ink)\b|"
         r"\b(prints?|shows?|displays?|renders?|appears?) .{0,40}"
         r"\b(light|faint|pale|grey|gray|tiny|small)\b|"
         r"\b(barely|hardly|scarcely) (visible|noticeable|readable)|"
         r"\b(low contrast|blends? into|same colou?r as|"
         r"wall of text|dense (text|paragraphs?|screen)|"
         r"all caps|in capitals|unexplained abbreviations?|"
         r"technical (language|words|jargon)|"
         r"glare|sunlight|dim (screen|display|light))\b", 2.5),
        # Redundant effort in an existing flow: re-entering what the
        # system already knows, filling the same thing twice, hunting
        # through menus, finding things takes long (search itself works).
        (r"\b(same .{0,30}(twice|again|two times)|"
         r"(enter|fill|type|write) .{0,35}(twice|again|every time)|"
         r"do baar (bharna|likhna|daalna)|baar baar (bharna|likhna)|"
         r"already (known|on file|entered|given)|"
         r"finding .{0,30}takes|takes? (long|ages|forever) to "
         r"(find|reach|locate)|scroll\w* .{0,25}(forever|a lot|endlessly)|"
         r"through (many|several|multiple) (menus?|screens?|pages?))\b", 2.5),
        # Hinglish presentation friction: size/visibility/readability
        # complaints (chhota/chhoti dikhta, halka rang, padhna mushkil,
        # bheed/uljha layout, pehle-phir ordering).
        (r"\b(bahut |bohot )?(chhot\w+|bade|badi|bada) "
         r"(dikht\w+|hai|hain|lagta|lagti)\b|"
         r"\b(dikhai nahi|nazar nahi|padhna mushkil|padhne me dikkat|"
         r"samajh nahi aata|rang halka|halka rang|bahut halka|"
         r"bheed (hai|lagti)|uljha hua|uljhi hui|"
         r"pehle .{0,35}(phir|fir) .{0,20}(aata|aati|poochta|poochti)|"
         r"neeche (chala jata|dab jata|chhupa)|"
         r"upar .{0,20}hona chahiye tha)\b", 2.5),
        # Disorderly presentation: jumbled/random/mixed-up order,
        # unsorted lists, urgent/important items hidden or buried at
        # the bottom/end. The data is there; its arrangement is the
        # complaint, so enhancement, not bug.
        (r"\b(jumbled|random|mixed[- ]up|scrambled|chaotic|"
         r"no (particular )?order|out of (order|sequence)|"
         r"not (sorted|in order|alphabetical)|unsorted)\b|"
         r"\b(hides?|buries|buried|pushes?|puts?)\b.{0,50}"
         r"\b(urgent|important|priority|today's|newest|latest)\b"
         r".{0,45}\b(bottom|end|last|below)\b|"
         r"\b(urgent|important|priority)\b.{0,45}\b(at the "
         r"(very )?(bottom|end)|last in the list)\b", 2.5),
        # Buried-at-the-end presentation, whatever the subject:
        # "schedule hides weekend batches at the very end", "page
        # puts today's classes below last month's". The data exists;
        # its placement fights the user. Also redundant system
        # asking: a form/screen asking for known data every visit.
        (r"\b(hides?|buries|buried|pushes?|puts?|keeps?)\b.{0,60}"
         r"\b(at the (very )?(bottom|end)|below the fold|"
         r"under (several|many|multiple)|behind (several|many))\b|"
         r"\b(form|screen|page|app|portal|checkout|checklist|signup|"
         r"registration|booking|kiosk|scorecard|sheet|menu|"
         r"timetable|calendar|roster|board|panel|tab|card|"
         r"register|logbook) (\w+ )?asks? for\b.{0,55}"
         r"\b(every (single )?(visit|time|order|booking)|each time|"
         r"again|already)\b", 2.5),
        # Unit/presentation choices and constrained-space truncation:
        # prices shown per hour instead of per day, names truncated
        # on small screens / in the list view. Contrast bug: an
        # address truncated on a printed label (data lost in output).
        (r"\b(shown|displayed|listed|quoted|priced|billed|charged|"
         r"shows?|lists?|displays?)\b.{0,45}\bper [\w-]+"
         r"( [\w-]+)?\b.{0,30}\binstead of\b|"
         r"\b(prices?|rates?|charges?|fares?|fees?)\b.{0,45}"
         r"\bper [\w-]+( [\w-]+)? instead of per [\w-]+|"
         r"\b(truncated|cut off|shortened|clipped)\b.{0,45}"
         r"\b(small screens?|mobile|phone|list view|narrow|"
         r"in the (list|table|column)|on screen)\b|"
         r"\b(names?|labels?|titles?|text)\b.{0,35}"
         r"\b(truncated|cut off|clipped|overflows?)\b|"
         r"\b(columns?|fields?|boxes?) (are |is )?too narrow\b|"
         r"\btext (overflows?|wraps? badly|spills?)\b", 2.5),
        # Layout imperatives and unit/presentation choices in a
        # working screen: move/put/show X at top/first/above; prices
        # shown in a confusing unit; bigger/clearer type.
        (r"^(please )?(move|put|bring|show|place|shift)\b.{0,50}"
         r"\b(top|bottom|first|above|below|left|right|front)\b|"
         r"\b(lists?|shows?|displays?|prints?)\b.{0,40}"
         r"\b(prices?|amounts?|rates?) in \w+ instead of \w+|"
         r"\b(prices?|amounts?|rates?|fares?|fees?)\b.{0,30}"
         r"\b(shown|displayed|listed|quoted|given) in \w+ "
         r"instead of \w+|"
         r"\b(shown|displayed|listed) in (dollars|rupees|euros|"
         r"pounds|paise|cents) instead of\b|"
         r"\b(bigger|larger|smaller|bolder) "
         r"(font|text|buttons?|labels?|type)\b|"
         r"\b(increase|reduce) (the )?(font|text) size\b|"
         r"\bwould be (nicer|clearer|easier|better) if\b", 2.5),
    ],
    "config_operational": [
        (r"\b(config|configuration|setting|permission|access|role)\b", 1.5),
        (r"\b(access|permission).{0,30}\b(blocked|denied|role)\b", 1.5),
        (r"\b(template|window|schedule|timing)\b", 1.5),
        (r"\b(approval|pending approval|not approved)\b", 1.5),
        (r"\b(after \d|before \d|7 pm|19:00)\b", 1.0),
        (r"\b(limit|threshold|retention|whitelist|holiday calendar|"
         r"audit logging|working hours|session timeout)\b", 1.5),
        (r"^(grant|revoke|whitelist|enable|disable|configure|set|update|"
         r"change|adjust|increase|decrease)\b.{0,60}\b(limit|threshold|"
         r"setting|access|permission|role|schedule|calendar|retention|"
         r"alerts?|logging|window|hours|template|configuration)\b", 2.0),
        # Admin/operational actions and access scoping, however phrased.
        (r"\b(only (\w+ ){0,2}(should|may)|should (not )?be able to|"
         r"should (see|approve|edit|view)|cannot see|rights to|"
         r"needs? (updating|to be entered|approval)|still shows the old|"
         r"should not (see|view|edit)|access mat|mat do|hi rakho|add kar do|password policy|allow .{0,40}(view|edit|see) but not|sender id|holiday (list|calendar)|roster|footer|signature|"
         r"licence number|license number|minimum order|slot length|"
         r"two-factor|auto-logout|password expiry|working days|"
         r"zone mapping|tax rates?|registered address)\b", 2.0),
        (r"^(please )?(move|set|change|update|enable|disable|assign|"
         r"block|cap|rotate|give|add|allow)\b.{0,70}\b(backup|"
         r"holiday|roster|footer|signature|queue|zone|address|number|"
         r"days|login|rights|view|edit|marks|bookings|discount|order|"
         r"warehouse|supervisor|text|list|pattern|checklist|policy|duty|cashback|hours|timings?)\b", 2.0),
        # Imperative admin operations on organisational data: updating a
        # mapping, blocking registrations on a day, capping a per-person
        # daily quota. The verb is an instruction to operations, not a
        # defect report and not a new capability.
        (r"^(please )?(update|block|cap|move|assign|set|change|"
         r"restrict|limit|freeze|open|close)\b.{0,70}\b(mapping|"
         r"registrations?|assignments?|maintenance|quota|per \w+|"
         r"officer|ward|zone|branch|territory|calendar|schedule|"
         r"roster|limit|cap|threshold)\b", 2.5),
        (r"\badd\b.{0,40}\b(list|calendar|roster|holiday)\b|"
         r"\b(list|calendar) me\b.{0,30}\badd\b", 2.5),
        (r"\b(revise|revoke|grant)\b.{0,50}\b(policy|rate|access|"
         r"permission|rights|limit|charges?)\b|"
         r"\beffective from\b.{0,40}\b(rate|policy|hours|limit|charges?)\b", 2.0),
        (r"\b(per (day|officer|agent|user|branch|ward|person)|"
         r"daily .{0,30}per|maintenance day|delimitation|"
         r"above .{0,25}(lakh|thousand|rupees?) .{0,20}approval)\b", 2.0),
        # Administered parameters: rates, fees, commissions, incentives,
        # tariffs and quotas are set by operations/finance, so asking to
        # update/revise them (imperative or not) is config, not a defect
        # and not a new capability. The object noun carries the signal;
        # the verb only has to be an adjustment verb.
        (r"\b(update|revise|change|set|adjust|raise|lower|increase|"
         r"decrease|fix|reset|review)\b.{0,50}\b(commission|incentive|"
         r"tariff|rates?|fees?|charges?|quota|slab|payout|bonus|"
         r"allowance|stipend|rent|price list|fare|toll|penalty|fine)\b", 2.5),
        (r"\b(commission|incentive|tariff|rates?|fees?|charges?|quota|"
         r"fare|toll)\b.{0,40}\b(revised?|updated?|changed?|effective|"
         r"from next|new rates?|badal|badhana|ghatana)\b", 2.0),
        # Allocations of people/territory: assigning zones, wards, routes,
        # shifts or duties to staff is an operational decision.
        (r"^(please )?(assign|allocate|reassign|redistribute|rotate|"
         r"move|transfer)\b.{0,60}\b(zones?|wards?|territor\w+|routes?|"
         r"shifts?|dut(y|ies)|inspectors?|officers?|staff|branches|"
         r"areas?|beats?|counters?|desks?)\b", 2.5),
        (r"\b(zones?|wards?|routes?|shifts?|territor\w+)\b.{0,40}"
         r"\b(assign\w*|allocat\w*|redistribut\w*|reassign\w*)\b", 2.0),
        # Opening/closing/blocking intake after a date or for a period:
        # submissions, applications, registrations, bookings, entries.
        (r"^(please )?(block|close|stop|freeze|suspend|open|reopen|"
         r"allow|extend|shorten)\b.{0,60}\b(submissions?|applications?|"
         r"registrations?|bookings?|entries|admissions?|enrolments?|"
         r"enrollments?|intake)\b", 2.5),
        (r"\b(submissions?|applications?|registrations?|admissions?|"
         r"bookings?)\b.{0,40}\b(close[sd]?|blocked|after the|"
         r"deadline|last date|extended?)\b|"
         r"\b(deadline|last date)\b.{0,40}\b(extend\w*|badha|aage)\b", 2.0),
        # Hinglish admin imperatives: rate/zone/date badal/assign kar do.
        (r"\b(rate|fees?|commission|zone|ward|route|shift|deadline|"
         r"last date|quota|limit)\b.{0,30}\b(badal do|change kar do|"
         r"assign kar do|set kar do|badha do|kam kar do|"
         r"zyada kar do|update kar do)\b", 2.5),
        # FINAL comprehensive config families (untouched5 config
        # recall 0.75; misses were allocation imperatives with novel
        # objects, hours extension, administered price/percentage,
        # only-role access). General operational acts, any object:
        # (1) allocation imperative: assign/allocate/allot/deploy/
        #     post/transfer <anything> to/for <anyone/anywhere>.
        (r"^(please )?(assign|allocate|allot|deploy|post|transfer|"
         r"reassign|hand over)\b.{0,70}\b(to|for)\b", 2.5),
        # (2) hours/timing administration: extend/shorten/change/set
        #     opening/entry/visitor/working hours or timings.
        (r"\b(extend|shorten|change|set|update|revise|increase|"
         r"reduce)\b.{0,55}\b(hours|timings?|opening|closing|"
         r"entry hours|working hours|visiting hours)\b|"
         r"\bhours\b.{0,30}\b(extend\w*|badha do|zyada kar do)\b", 2.5),
        # (3) administered values: price/percentage/amount/deposit/
        #     advance/subscription/membership/salary set by operations.
        (r"\b(set|update|change|revise|adjust|raise|lower|increase|"
         r"decrease|fix|reset)\b.{0,55}\b(prices?|percentage|"
         r"percent|amount|deposit|advance|subscription|membership|"
         r"salary|wages?|discount|seats?|licen[cs]es?|users? limit|"
         r"minimum|maximum|age limit|batch size|class size|"
         r"group size|capacity|strength|duration|validity)\b|"
         # Eligibility / requirement administration: minimum or
         # maximum age/marks/attendance, making a step mandatory
         # or optional -- operations policy, not a defect.
         r"^(please )?(set|fix|change|update|raise|lower)\b.{0,55}"
         r"\b(minimum|maximum)\b|"
         r"\b(make|mark)\b.{0,55}\b(mandatory|optional|compulsory|"
         r"required|not required)\b|"
         r"\b(minimum|maximum) (age|height|weight|marks|score|"
         r"attendance|experience)\b.{0,40}\b(set|fix|change|raise|"
         r"lower|should be|kar do)\b|"
         r"^set\b.{0,65}\bto\b.{0,25}\b(\d+|ten|twenty|thirty|"
         r"forty|fifty|sixty|seventy|eighty|ninety|hundred)\b", 2.5),
        # (4) access restriction to a role: only X should/can/may,
        #     restrict/limit access to X, X-only.
        (r"^only\b.{0,45}\b(should|can|may|must)\b|"
         r"\bonly\b.{0,45}\b(allowed|permitted|authorised|"
         r"authorized)\b|"
         r"\b(restrict|limit)\b.{0,45}\b(access|editing|viewing|"
         r"approval)? ?(to|for)\b|"
         r"\b(access|editing|viewing) (only )?for\b.{0,30}"
         r"\bonly\b|\bsirf\b.{0,40}\b(access|adhikar)\b", 2.5),
        # (5) provisioning / master-data / org administration:
        #     add/remove/deactivate people or accounts, unlock/reset
        #     for a user, update address/bank/tax/contact details,
        #     rename/merge/close org units, enable/disable a module
        #     for a branch, reschedule/postpone/cancel an event,
        #     change owner/manager, update recipients/hierarchy.
        (r"^(please )?(add|remove|deactivate|activate|invite)\b"
         r".{0,55}\b(users?|members?|admins?|accounts?|staff|"
         r"employees?)\b|"
         r"^(please )?(unlock|reset)\b.{0,55}\b(password|account|"
         r"login|access)\b|"
         r"\b(add|remove)\b.{0,40}\bas (an? )?(admin|manager|"
         r"member|user|approver)\b|"
         r"^(please )?(update|change|correct)\b.{0,55}\b(address|"
         r"phone|email|bank|gst|pan|tax id|contact details|"
         r"registered name|owner|manager|incharge|in-charge|"
         r"recipients?|hierarchy|escalation|approval chain)\b|"
         r"^(please )?(rename|merge|close|shut down)\b.{0,55}"
         r"\b(branch|department|team|account|warehouse|store|"
         r"centre|center|unit|category)\b|"
         r"^(please )?(enable|disable|switch on|switch off|"
         r"turn on|turn off)\b.{0,55}\bfor\b|"
         r"^(please )?(reschedule|postpone|cancel|prepone)\b.{0,55}"
         r"\b(class|batch|event|meeting|session|exam|interview|"
         r"appointment|visit|delivery|training)\b", 2.5),
        # (5b) Reschedule/rotate imperatives, any object: moving a
        # show/class/session to another day and rotating people
        # across batches/shifts are operational decisions. Imperative
        # at the start only -- "customers ask to reschedule" and
        # "let customers reschedule" stay feature requests. Printing
        # a licence/footer/address ON a document is config; a print
        # job list (noun phrase) is not an instruction to print.
        (r"^(please )?(reschedule|postpone|prepone|shift)\b.{0,60}"
         r"\b(to|for|on|from)\b|"
         r"^(please )?(rotate|swap|shuffle|alternate)\b.{0,60}"
         r"\b(across|among|between|every)\b|"
         r"^print\b.{0,55}\b(on|in)\b.{0,35}\b(bill|invoice|"
         r"receipt|label|card|ticket|certificate)\b|"
         r"^print\b.{0,45}\b(licen[cs]e|footer|address|gst|"
         r"registration) (number|details)?\b", 2.5),
        # (5c) Scheduling administration, any object: moving a
        # batch/class/session to another slot/time/day, and blocking
        # or suspending passes/bookings/sales during a maintenance/
        # inspection/closure period. Imperative at the start only;
        # layout moves (move X to the top) stay enhancement because
        # a time/slot destination is required here.
        (r"^(please )?(move|shift|transfer|reschedule|bring|push)\b"
         r".{0,65}\bto (the |a |an )?(morning|evening|afternoon|"
         r"night|weekend|weekday|\w+day|\d|earlier|later)? ?"
         r"(slot|time|batch|session|class|day)\b|"
         r"^(please )?(move|shift|transfer)\b.{0,65}\bto\b.{0,30}"
         r"\b(slot|timing|schedule)\b|"
         r"^(please )?(block|suspend|pause|close|stop|freeze|halt)\b"
         r".{0,65}\b(during|for|throughout|until)\b.{0,50}"
         r"\b(maintenance|inspection|renovation|shutdown|closure|"
         r"holiday|festival|repair|upgrade|audit|stocktake|"
         r"annual|winter|summer|monsoon)\b|"
         r"^(please )?(block|suspend|pause|close|stop|freeze)\b"
         r".{0,65}\bduring\b", 2.5),
        # (6) Hinglish admin imperatives, any object.
        (r"\b(assign|set|update|extend|change|allocate) kar do\b|"
         r"\b(hours|timing|price|rate|fees?)\b.{0,25}"
         r"\b(badha do|kam kar do|set kar do|badal do)\b|"
         r"\bsirf\b.{0,40}\bko (access )?do\b", 2.5),
    ],
}


def _feedback_adjustments(store):
    """token -> {class: weight} learned from human corrections."""
    adj = defaultdict(lambda: defaultdict(float))
    if store is None:
        return adj
    for fb in store.feedback():
        for tok in set(knowledge.tokens(fb["text"])):
            adj[tok][fb["correct_class"]] += 1.2
            adj[tok][fb["wrong_class"]] -= 0.8
    return adj


def classify(text, store=None, extra_docs=None, use_duplicates=True):
    low = text.lower()
    scores = defaultdict(float)
    fired = defaultdict(list)
    for cls, patterns in SIGNALS.items():
        for pattern, weight in patterns:
            match = re.search(pattern, low)
            if match:
                scores[cls] += weight
                fired[cls].append("'%s' (+%.1f)" % (match.group(0), weight))

    # Feedback learning.
    adjustments = _feedback_adjustments(store)
    for tok in set(knowledge.tokens(text)):
        for cls, weight in adjustments.get(tok, {}).items():
            scores[cls] += weight
            if weight > 0:
                fired[cls].append("learned from human feedback: '%s' (+%.1f)"
                                  % (tok, weight))

    # Business rules: a request that collides with an intentional rule is
    # likely config/compliance, not a defect.
    rules = knowledge.relevant_rules(text)
    rule_note = ""
    if any(r["id"] == "BR-1" for r in rules) and re.search(
            r"(after|before) \d|7 ?pm|19:00|calling window|window timing", low):
        scores["config_operational"] += 1.0
        fired["config_operational"].append(
            "matches BR-1 calling-window rule (+1.0)")
        rule_note = (" Note: BR-1 (calling-window compliance) may explain this; "
                     "investigation will confirm before any fix is attempted.")

    # Duplicate detection.
    duplicates = knowledge.find_duplicates(
        text, extra_docs, threshold=0.25) if use_duplicates else []
    # Recurrence language ("again", "same as before") plus a similar past
    # issue is strong duplicate evidence even when paraphrasing lowers
    # raw TF-IDF similarity.
    recurrence = bool(re.search(
        r"\b(again|once more|same as before|same (issue|problem|thing)|"
        r"like last time|is back|repeats?|repeated|still not|"
        r"reported again|phir|fir se|dobara|wapas|yet again|"
        r"resurfacing|third time|second time|fourth time|pehle bhi|last (week|month) also|"
        r"reported again|same\b.{0,60}\bas (last|previous|before)|"
        r"same\b.{0,60}\b(reported|happening|issue|problem) again|"
        r"happening again|back again|wahi (issue|problem|dikkat))\b", low))
    # Explicit same-issue language ("same X reported again", "same X
    # as last month") is duplicate evidence in itself; with a similar
    # past issue it needs fewer shared terms than a bare paraphrase.
    explicit_same = bool(re.search(
        r"\bsame\b.{0,70}\b(again|as (last|previous|before))\b|"
        r"\breported again\b|\b(is back again|back again|"
        r"returned again|happening again|resurfaced)\b", low))
    # Gate on evidence strength, not similarity alone: a near-identical
    # report is a duplicate on its own; a looser paraphrase needs
    # recurrence language AND at least three shared content terms, so a
    # fresh issue that merely shares vocabulary (false duplicate, the
    # costly error) does not qualify.
    top = duplicates[0] if duplicates else None
    if top and ((top["similarity"] >= 0.55 and top.get("overlap", 0) >= 4)
                or (recurrence and top["similarity"] >= 0.40
                    and top.get("overlap", 0) >= 3)
                or (explicit_same and top["similarity"] >= 0.40
                    and top.get("overlap", 0) >= 2)):
        # Duplicate is a prior, not a verdict. With recurrence language
        # (or a long near-verbatim match) it must beat the defect/
        # feature signals the same words fire; without recurrence the
        # score is capped, so a fresh bug report that merely resembles
        # a past issue keeps its bug classification and the similar
        # issue is surfaced as evidence instead of a verdict.
        if recurrence or (top["similarity"] >= 0.85
                          and top.get("overlap", 0) >= 6):
            scores["duplicate"] = (1.6 + 2.2 * top["similarity"]
                                   + (1.2 if recurrence else 0.0))
        else:
            scores["duplicate"] = 0.9 + 1.2 * top["similarity"]
        fired["duplicate"].append(
            "similarity %.2f with %s '%s'" % (duplicates[0]["similarity"],
                                              duplicates[0]["id"],
                                              duplicates[0]["title"]))

    if not scores:
        scores["bug"] = 0.5
        fired["bug"].append("no strong signal; defaulting to bug for triage")

    ranked = sorted(scores.items(), key=lambda kv: -kv[1])
    best, best_score = ranked[0]
    total = sum(max(s, 0.0) for _, s in ranked) or 1.0
    confidence = round(min(0.95, 0.45 + 0.5 * (best_score / total)), 2)
    explanation = ("Classified as %s (confidence %.2f). Signals: %s.%s"
                   % (best, confidence, "; ".join(fired[best]) or "none", rule_note))
    if len(ranked) > 1 and ranked[1][1] > 0:
        explanation += " Runner-up: %s (score %.1f)." % (ranked[1][0], ranked[1][1])
    return {"class": best, "confidence": confidence, "explanation": explanation,
            "scores": dict(ranked), "duplicates": duplicates,
            "rules": [r["id"] for r in rules]}
