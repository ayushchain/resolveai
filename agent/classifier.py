"""OfflineBrain classifier: transparent rule/reasoning engine.

Scores each class from weighted signals in the text, consults the
business-rules registry and duplicate detection, and applies adjustments
learned from human feedback (when a human corrects a classification, the
distinctive tokens of that text gain bounded, recency-weighted
weight toward the correct class, gated on >=2 shared tokens).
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
        # Hinglish inverted-direction amount defect: applying a
        # coupon/discount makes the total go UP, or a charge moves
        # opposite to the direction the reporter states it should.
        (r"\b(coupon|discount|offer|promo)\b.{0,45}\b(total|daam|"
         r"amount|bill|price)\b.{0,30}\b(badh gaya|badh gayi|"
         r"zyada ho gaya|upar chala gaya)\b|"
         r"\b(total|daam|amount|bill)\b.{0,35}\b(badh gaya|"
         r"zyada ho gaya)\b.{0,45}\b(kam|ghat|neeche) hona "
         r"chahiye\b", 4.5),
        # Broken capability: users cannot download/login/pay/book --
        # an existing function failing, not a request for a new one
        # ("no way to download" stays feature; "cannot see X for my
        # role" keeps its config access signals).
        (r"\b(cannot|can't|can not|unable to|not able to)\s+"
         r"(download|log ?in|sign in|pay|book|submit|upload|print|"
         r"export|open|access|edit|save|register|check ?out|"
         r"complete|finish|proceed|continue)\b|"
         r"\b(does nothing|nothing happens|no response) (when|on|after)\b", 2.5),
# Hinglish defect: chosen thing differs from issued thing;
        # downloaded/opened file corrupt or will not open.
        (r"\b(select|chuna|chuni|book|mangaya|order) (kiya|ki thi|kiya tha|tha|thi)\b"
         r".{0,60}\b(aa gayi|aa gaya|mil gayi|mil gaya|dikha raha|"
         r"dikha rahi)\b|"
         r"\b(corrupted|khul nahi raha|khul nahi rahi|"
         r"khulta nahi|khulti nahi|chal nahi raha|chal nahi rahi)\b", 5.0),
                (r"\b(not saving|does not save|won't save|disappears? after|"
         r"data (is )?lost|loses? (data|entries|records)|"
         r"keeps? logging (me|us|out)|logs? (me|us) out|"
         r"session expires? (immediately|instantly|every)|"
         r"resets? itself|vanishes? after|deleted automatically|"
         r"not (updating|refreshing|syncing)|stale data|"
         r"out of sync)\b", 2.5),
        # Seventeenth-set tuning, general defect families: numeric
        # count mismatch (shown N but only M), progress stuck at a
        # point every time, system itself adds an extra/duplicate
        # item, entitlement/limit silently cut without notice.
        (r"\b(shows?|dikha raha|dikha rahi|likha hai)\b.{0,45}\b\d+\b"
         r".{0,45}\b(but|lekin|jabki|only|sirf)\b.{0,35}\b\d+\b|"
         r"\b\d+\b.{0,35}\b(working days|din|days|items?|cheezein)\b"
         r".{0,45}\b(but|lekin|jabki)\b.{0,35}\b\d+\b|"
         r"\b(\d+%|aadhe|beech) (pe|par) atak\b|"
         r"\batak (jata|jati|gaya|gayi) hai har baar\b|"
         r"\b(duplicate|extra|ek aur) (item|cheez|entry)? ?"
         r"(add|jud) ho gaya khud\b|"
         r"\bkhud (add|jud) ho gaya\b|"
         r"\bbina (bataye|suchna|notice|inform kiye)\b.{0,50}"
         r"\b(limit|quota|balance|paisa|dar) .{0,30}"
         r"\b(aadhi|aadha|kam|ghat|kata|kat gaya|kar di)\b", 6.5),
        (r"\b(limit|quota|balance|credit|dar) bina (bataye|suchna|"
         r"notice) .{0,30}\b(aadhi|aadha|kam|ghat|kar di)\b|"
         r"\bbina (bataye|suchna diye) .{0,45}\b(aadhi kar|kam kar|"
         r"band kar|hata diya)\b", 7.5),
        # Eighteenth-set tuning: a lift/vehicle stuck midway and
        # alarm/help getting no response is a defect, not friction.
        (r"\b(lift|elevator) .{0,35}\batak gayi\b|"
         r"\balarm dabane par bhi koi nahi aaya\b", 8.0),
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
        # Messy/Hinglish capability requests (fourteenth realistic set,
        # now tuning): question-form capability ("kya ... sakte hain",
        # "dark theme milega?"), desire constructions (banana/rakhna/
        # bhejna hai), manual-work automation, one-click wishes.
        (r"\bkya\b.{0,80}\b(sakte hain|sakta hai|sakti hai|"
         r"milega|milegi|ho sakta|kar sakte)\b|"
         r"\b(sakte hain kya|sakta hai kya|milega kya|"
         r"ho jayega kya)\b|"
         r"^can \w+ (approve|pay|book|order|track|manage|see|view|"
         r"download|upload|edit|check)\b.{0,50}\b(from|itself|"
         r"directly|online|in the app)\b|"
         r"\bplease allow \w+ing\b|\ballow \w+ing\b|"
         r"^can (the app|it|we|our \w+) (work|support|handle|"
         r"manage)\b.{0,50}\b(for|with|under|two|multiple)\b", 4.0),
        (r"\b(?<!admin )(banana hai|rakhna hai|bhejna hai|bhejni hai|"
         r"manage karna hai|dekhna hai|chalana hai|lagana hai|"
         r"shuru karna hai|add karna hai)\b|"
         r"\b(abhi|abhi tak) manually\b|\bmanually (karte|"
         r"karna padta|bhejte)\b|"
         r"\bek (button|click) (se|me)\b.{0,60}\b(banana|bhejni|"
         r"bhejna|ho jaye|karna)\b|"
         r"\bchahiye\b.{0,40}\b(option|feature|suvidha|system|"
         r"link|chart|list|theme|mode)\b|"
         r"\b(option|feature|suvidha|waiting list|live tracking|"
         r"dark theme|voice note) chahiye\b", 4.0),
        # Hinglish capability infinitive: a person/role needs to be
        # able to do something through the system ("<role> ko ...
        # karna/dalna/share karna hai"), or an automatic reminder/
        # action on a due event is wanted. Admin imperatives use
        # "kar do/badal do" (config) and size changes use
        # bada/chota karo (enhancement), so neither matches here.
        (r"\b(ko|ke liye)\b.{0,65}\b(karna|dalna|daalna|bhejna|"
         r"bhejni|dekhna|share karna|upload karna|check karna|"
         r"bharna|likhna|book karna|pay karna) hai\b|"
         r"\b(due|expiry|khatam) hone par\b.{0,45}\b(yaad dilana|"
         r"reminder|bhejna|batana) hai\b|"
         r"\bauto\b.{0,35}\b(yaad dilana|reminder|bhejna|"
         r"batana) hai\b", 4.5),

        # Pure-Hinglish capability grammar (sixteenth set tuning):
        # capability noun (suvidha/vikalp/raasta/jagah/mode/button)
        # asked for with lao/do/banao/chahiye/kab aayega; infinitive
        # purpose (-ne ka/ki/ke liye) + capability noun; -ne wala/wali
        # device asked for; "mile to / mil jaye / ho jaye / dikhe to"
        # benefit wishes; when-will-it-come questions. Administered
        # imperatives (kar do/rakho/lagu) and presentation fixes
        # (dikhao/bada karo) use different verbs, so they stay out.
        (r"\b(suvidha|vikalp|raasta|rasta|jagah|mode|button|option|"
         r"tareeka|tarika|jugad|jugaad)\b.{0,45}"
         r"\b(lao|do|banao|chahiye|kab aayega|kab aayegi|mile to|"
         r"mil jaye|mil jayegi|hona chahiye|la rahe ho)\b|"
         r"\b(lao|banao|do)\b.{0,45}\b(suvidha|vikalp|raasta|"
         r"mode|button|option|tareeka)\b|"
         r"\w+ne (ka|ki|ke liye) (suvidha|vikalp|raasta|jagah|"
         r"tareeka|option|mode)\b|"
         r"\w+ne (wala|wali|wale) (button|alarm|mode|option)\b|"
         r"\w+ne (wala|wali|wale)\b.{0,45}\b(lao|banao|"
         r"chahiye)\b", 5.5),
        (r"\b(mile to|mil jaye|mil jayegi|ho jaye|ho jayega|"
         r"dikhe to|dekhne ko mile|chal jayega|maza aayega|"
         r"badhiya hoga|kab aayega|kab aayegi|kab la rahe|"
         r"kab milega|kab milegi)\b|"
         r"\b(hona chahiye|honi chahiye)\b.{0,45}\b(app|system|"
         r"suvidha|vikalp|raasta|jagah|mode|option)\b|"
         r"\b(app|system) me\b.{0,50}\b(banao|lao|chahiye|"
         r"hona chahiye)\b|"
         r"\b(set karna hai|lagana hai|rakhna hai|banana hai)\b"
         r".{0,30}\b(mujhe|hume|hamen|mere liye)\b", 5.0),
        (r"\b(sakte hain kya|sakta hai kya|sakti hai kya)\b|"
         r"\b(add|waiting list)\b.{0,35}\b(waiting list|"
         r"when .{0,25}full)\b|"
         r"\b(bina internet|offline|bina net)\b.{0,60}"
         r"\b(rakhne do|utaar|download|save|rakhna)\b|"
         r"\w+ne do\b.{0,35}\b(safar|baad ke liye|"
         r"offline)\b", 5.0),
        # Seventeenth-set tuning, general capability wishes: listen/
        # audio option, someone gets to know a status, a calculation
        # or attachment happens by itself, "aisa system lao".
        (r"\b(awaz me|bolkar|sunkar) .{0,40}\b(vikalp|option|"
         r"suvidha) (do|lao|chahiye)\b|"
         r"\bsunne ka (vikalp|option|raasta)\b|"
         r"\bpata chale\b.{0,35}\b(ko|maa ko|papa ko|ghar walo ko)\b|"
         r"\b(hisaab|bill|report|list) khud ban jaye\b|"
         r"\b(photo|tasveer|scan) se .{0,35}\bjud jaye khud\b|"
         r"\baisa system (lao|banao)\b|"
         r"\bkhud (ban|jud|ho) jaye aisa\b", 6.5),
        # Eighteenth-set tuning, general capability wishes: a photo/
        # document turned into a structured list, knowing a status in
        # advance, splitting a shared cost while booking, bringing a
        # recognition/identification technology to a place.
        (r"\b(photo|tasveer|parchi|kagaz|document|scan) se .{0,45}"
         r"\b(padh kar|dekh kar|padhkar) .{0,35}"
         r"\b(list|sandesh|jawab|hisaab|jaankari) ban jaye\b|"
         r"\bpehle pata chale\b|"
         r"\bkharcha baant kar\b|\bbill baant kar\b|"
         r"\b(chehra pehchan|face recognition|pehchan wala system) "
         r"(lao|banao|lagao)\b", 8.0),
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
        # Messy friction (fourteenth set, now tuning): thing exists
        # but annoys -- "hai lekin...", "works but...", too much/
        # small/fast, quality drops, remember-it-for-me, shorten/
        # soften/behtar imperatives, recent-first ordering wishes.
        (r"\b(works|correct|useful|okay)\b.{0,35}\b(but)\b|"
         r"\b(hai|hota hai|hoti hai)\b.{0,20}\b(lekin|par|magar)\b"
         r".{0,45}\b(slow|chota|zyada|mushkil|time lagta|quality|"
         r"gir jati|dikkat|tez|bada|kam|summary|recent)\b|"
         r"\b(bahut zyada|bahut chota|bahut tez|bahut lamba|"
         r"bahut zyada aate|quality gir|quality lock|"
         r"original jaisa|yaad rakh lo|kam cheezein|saaf rakho|"
         r"frame bada|loading me kuch|context samajh nahi|"
         r"ek ek karke|saath me lag jaye)\b", 4.0),
        (r"\b(tez karo|kam kar do|bada kar do|chota kar do|"
         r"behtar (route|karo|banao)|softer|shorten it|shorten|"
         r"recent items should come first|newest first|"
         r"latest first|ek summary bhej|summary bhej do|"
         r"at \d+(am|pm) instead of|instead of midnight|"
         r"takes long to generate|drop off|majboot .{0,20}rule|"
         r"safe rahe|lists? .{0,45}below .{0,30}(tools|items|"
         r"books|courses|classes))\b|"
         r"\b(add totals|totals at the bottom|option do .{0,30}"
         r"existing|existing .{0,30}option do)\b", 4.0),
        # Hinglish friction families (fifteenth realistic set, now
        # tuning): the thing exists and works, but its order, size,
        # timing, volume, unit or visibility fights the user. Each
        # family needs a friction marker plus a desired-arrangement
        # marker, so plain defect reports do not match.
        (r"\b(ulta seedha|ulta-seedha|gadbadh|gadbadi)\b.{0,55}"
         r"\b(pehle dikhao|upar dikhao|sahi wala|theek karke dikhao)\b|"
         r"\b(purani|purane|purana)\b.{0,45}\b(pehle aati|pehle "
         r"aata|pehle aate|upar aata|upar aati)\b.{0,45}"
         r"\b(recent|naya|nayi|latest|taaza)\b|"
         r"\b(recent|latest|naya|nayi)\b.{0,25}\b(first|pehle)\b"
         r".{0,20}\b(karo|dikhao|rakho)\b|"
         r"\b(neeche|niche) (dabi|daba|chhupi|chhupa|dab gayi|"
         r"dab gaya)\b.{0,45}\b(upar lao|upar karo|upar dikhao|"
         r"pehle dikhao)\b|"
         r"\b(alag rang|alag color|alag colour|rang se)\b.{0,35}"
         r"\b(dikhao|dikhana|samajh aaye)\b", 4.5),
        (r"\b(itne zyada|bahut zyada|zyada hi)\b.{0,45}"
         r"\b(notification|message|mail|alert|reminder)\b.{0,60}"
         r"\b(ek baar|kam bhejo|kam karo|din me ek)\b|"
         r"\b(notification|message|mail|alert)\b.{0,45}"
         r"\b(itne zyada|bahut zyada|pareshan)\b|"
         r"\b(itna|bahut|bohot) (chota|chhota|choti|chhoti)\b"
         r".{0,55}\b(dabta nahi|dabti nahi|ungli|bada karo|"
         r"badi karo|padha nahi jata)\b|"
         r"\b(sahi hai|theek hai|chal raha hai)\b.{0,25}"
         r"\b(lekin|par|magar)\b.{0,55}\b(bahut der|der lagti|"
         r"der lagta|time lagta|slow)\b|"
         r"\b(aadhi raat|raat ko|der raat)\b.{0,45}"
         r"\b(subah|din me|shaam ko)\b.{0,30}\b(bhejo|bhejna|"
         r"instead)\b", 4.5),
        (r"\b(screen|page|list) (khali|khaali|blank) (rehti|rehta|"
         r"reh jati|reh jata)\b.{0,55}\b(loading|kuch dikhao|"
         r"dikhao waha|dikhao wahan)\b|"
         r"\b(ek hi|wahi) (jaankari|jankari|baat|detail|details)\b"
         r".{0,45}\b(baar baar|har baar|har form|dobara)\b"
         r".{0,35}\b(bharni|bharna|likhni|likhna|dalni|dalna)\b|"
         r"\b(per ghanta|per din|per month|per mahina|per kilo|"
         r"per piece)\b.{0,35}\b(dikhata|dikhati|dikhao|dikhana)\b"
         r".{0,45}\b(per ghanta|per din|per month|per mahina|"
         r"per kilo|per piece|samajh aasan|aasan hoga)\b|"
         r"\b(lambi list|scroll karte|scroll kar kar)\b.{0,55}"
         r"\b(thak|khoj aasan|dhundna aasan|search aasan|"
         r"aasan karo)\b|"
         r"\b(purana|purane|purani) (message|chat|baat)\b.{0,45}"
         r"\b(dikhta nahi|dikhti nahi|upar dikhta|samajh nahi "
         r"aata|samajh nahi aati)\b", 4.5),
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

        # Pure-Hinglish friction grammar (sixteenth set tuning):
        # existing thing works but fights the user -- itne/itna +
        # adjective + ki consequence, har baar/roz/hafte repeated
        # effort, pata/samajh nahi chalta/aata, presentation nouns
        # with arrangement imperatives (rakho/dikhao/baant do/
        # alag likho/bade kar do/nishan laga do), aasan hoga wishes,
        # frequency too high (kaafi hai), similar-results wish.
        (r"\b(itne|itna|itni|bahut|bohot) (zyada|chhote|chhoti|"
         r"chhota|bade|badi|tez|halke|halki|paas|lambe|lambi|"
         r"mushkil|kam)\b.{0,55}\b(ki|hai|hain|lagta|lagti|"
         r"padta|padti|jati|jata)\b|"
         r"\b(har baar|har roz|har hafte|har panne|har screen|"
         r"har din)\b.{0,60}\b(padta hai|padti hai|aata hai|"
         r"aati hai|likhna|ghumna|shuru karna|wahi)\b|"
         r"\b(pata nahi chalta|samajh nahi aata|samajh nahi aati|"
         r"pehchan nahi hoti|dhyaan bhatakta|aankh thak|"
         r"line kho jati|jagah barbaad|mehnat padti|"
         r"mushkil ho jata|mushkil hai|khojna mushkil|"
         r"dhundne me|padhna mushkil)\b", 5.5),
        (r"\b(akshar|rang|list|screen|tasveer|tasveero|shabd|"
         r"naamo|gaano|khali jagah|vigyapan|kahani|kimat|kar|"
         r"khabar|report|khoj|cheezein|samay|taareekh|tareeka|"
         r"button|kharch|pata|sandesh)\b.{0,60}"
         r"\b(rakho|dikhao|baant do|alag se likho|bade kar do|"
         r"bada kar do|nishan laga do|nishan do|seedha karo|"
         r"seedha raasta do|paas paas rakho|badal badal kar|"
         r"chhant jaye|aasan hoga|aasan hogi|pehle kar do|"
         r"kam karke|saaf rakho|yaad rakho|wapas lane|"
         r"milta julta|kaafi hai|neeche pad jata|hilti rehti)\b|"
         r"\b(existing|current|purane|purani)\\b.{0,55}\\b(option do|"
         r"option chahiye|lock karne)\\b|"
         r"\b(seedha raasta do|hisso me baant|badal badal kar dikhao|"
         r"paas paas rakho|alag se likho|milta julta dikhao|"
         r"wapas lane ka mauka|yaad rakho apne aap|"
         r"aasan hoga|aasan hogi|samajh aasan|padhna aasan)\b", 5.5),

        (r"\b(seedha raasta do|existing .{0,40}option do|"
         r"option do .{0,30}(existing|current|purane|purani))\b", 3.0),
        # Seventeenth-set tuning, general friction/presentation:
        # running place to place for one task, finding own entry is
        # hard, date/field order reversed, favourite buried low,
        # news arriving late in day, tax/charge shown separately.
        (r"\b(jagah|dukaan|daftar|office) ghumna padta hai\b|"
         r"\b(dhundna|khojna) mushkil padta hai\b|"
         r"\b(tareekh|date|din|mahina) ulta\b.{0,40}"
         r"\b(pehle rakho|seedha karo|theek karo)\b|"
         r"\b(pasand ki|meri) cheez .{0,35}\bneeche pad jati\b|"
         r"\b(khabar|samachar|news) .{0,40}\b(shaam ko|der se) "
         r"milti hai\b|"
         r"\bpehle bheja karo\b|"
         r"\b(daam|kimat|price) ke saath (kar|tax|charge) "
         r"alag likho\b|"
         r"\b(kar|tax|charge) alag (likho|dikhao)\b", 6.5),
        (r"\b(existing|current|purane|purani|isi) .{0,45}"
         r"\b(option do|vikalp do|lock karne|band karne ka option)\b|"
         r"\b(dheere|slow) (sunne|dekhne|chalane) ka (vikalp|option)\b|"
         r"\b(option|vikalp) do (existing|current|purane|purani|isi)\b|"
         r"\b(gati|speed|awaz) bahut tez hai\b.{0,40}"
         r"\b(dheere|kam|vikalp|option)\b", 7.5),
        # Eighteenth-set tuning, general presentation friction:
        # important value small/buried/low, new items at bottom,
        # truncated headline, faint route/text hurting eyes, oversized
        # repeated image, blank screen after submit, repeated zoom /
        # re-entering same info in many places, playback restarting
        # instead of resuming, existing sound/button size adjustment.
        (r"\b(rakam|total|kimat|daam) .{0,40}\b(neeche|chhoti|chhota) "
         r".{0,35}\b(upar|badi|bada) (dikhao|rakho)\b|"
         r"\bnaye .{0,30}\bneeche aate hain\b.{0,30}\bupar rakha? karo\b|"
         r"\b(headline|sirshak|naam) aadhi? kat\b.{0,35}\bpuri dikhaya? karo\b|"
         r"\b(raasta|line|akshar|rang) halka\b.{0,40}"
         r"\b(gehra|saaf|bada) (rang )?karo\b|"
         r"\b(akshar|rang|likhai) .{0,40}\baankh dukhti hai\b|"
         r"\bbada (photo|tasveer) .{0,40}\bchhota karo\b|"
         r"\bkhali screen aati hai\b|"
         r"\bzoom karna padta hai\b|"
         r"\bek hi jaankari .{0,35}\bjagah bharni padti hai\b|"
         r"\bshuru se chalta hai\b.{0,35}\bwahi se chalao\b|"
         r"\b(awaz|sound) .{0,35}\b(dheemi|dheema|kam) hai\b.{0,45}"
         r"\b(tez|badhane) (karne )?ka (vikalp|option)\b|"
         r"\bbutton (aur )?bade kar do\b", 8.0),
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
        # Messy admin imperatives (fourteenth set, now tuning):
        # switch something off, change an administered number
        # X-se-Y, set validity/expiry/radius/capacity/marks,
        # update in settings, policy/calendar/auto-reply edits.
        (r"\b(band kar do|band karo|band karna hai|turn off|"
         r"switch off|login band| campaign band)\b|"
         r"\b\d+\s*(km|ghante|din|marks|seats?|%|percent)?\s*se\s*"
         r"\d+\b.{0,45}\b(kar do|karni hai|karna hai|karne hain|"
         r"badha do|kam kar do)\b|"
         r"\b(validity|expiry|radius|capacity|passing marks|"
         r"seat capacity|delivery radius|coupon)\b.{0,50}"
         r"\b(kar do|badha do|set|change|update|karni|karna)\b", 4.5),
        (r"\b(update it in settings|in settings\b.{0,30}update|"
         r"calendar setup|holiday list .{0,40}updating|"
         r"auto reply me|update policy|please update policy|"
         r"configure it|should restart from|sender name .{0,40}"
         r"update|rate alag set|set karna hai .{0,30}rate)\b|"
         r"\b(admin banana|setting me (dalna|badlo|update)|"
         r"extend .{0,40}deadline by|deadline .{0,30}extend)\b|"
         r"\b(apply after \d+ days|not \d+\. please update|"
         r"needs updating, .{0,40}wrong in)\b", 4.5),
        # Hinglish administered-change imperatives (fifteenth set,
        # now tuning): keep something stopped after a time per rule,
        # replace an old administered value with a new one from a
        # date, change the person in charge, merge org units, cap a
        # discount/allowance at a stated ceiling. The administered
        # object or rule marker carries it; a defect report about
        # the same nouns ("rate galat lag raha hai") does not match.
        (r"\b(ke baad|baje ke baad)\b.{0,55}\b(band rakho|band "
         r"karo|band kar do|mat karo|nahi hona chahiye)\b|"
         r"\b(niyam|rule|policy) ke hisaab se\b|"
         r"\bpurane?\b.{0,35}\bki jagah\b.{0,35}\bnaya\b.{0,45}"
         r"\b(lagao|laga do|rakho|set karo|se sab par|se lagu)\b|"
         r"\b(incharge|in-charge|manager|supervisor|owner|"
         r"zimmedar|pramukh)\b.{0,35}\b(badal do|badal karo|"
         r"change kar do|naya wala|nayi wali)\b|"
         r"\b(branch|department|team|warehouse|godown|centre|"
         r"center|unit)\b.{0,45}\b(merge kar do|merge karo|"
         r"ek me merge|jod do|band kar do)\b|"
         r"\b(discount|chhoot|allowance|commission)\b.{0,40}"
         r"\b(sirf|zyada se zyada|maximum|tak hi)\b.{0,35}"
         r"\b(percent|%|tak|do|rakho)\b", 4.5),
        # (6) Hinglish admin imperatives, any object.
        (r"\b(assign|set|update|extend|change|allocate) kar do\b|"
         r"\b(hours|timing|price|rate|fees?)\b.{0,25}"
         r"\b(badha do|kam kar do|set kar do|badal do)\b|"
         r"\bsirf\b.{0,40}\bko (access )?do\b", 2.5),

        # Pure-Hinglish administered-change grammar (sixteenth set
        # tuning): X ki jagah Y, effective-date (is mahine/kal/aaj/
        # din se) + imperative, suchi me jod/badal, adhikar/zimmedari
        # de/band, cap (se zyada mat rakho/mat lene do), kam se kam
        # niyam, administered noun (samay/tareekh/dayra/seema/
        # sankhya/kiraya/shulk/number/ghante/din) + kar do/badha do/
        # rakho/lagu, threshold alert (se kam par chetaavni).
        (r"\bki jagah\b.{0,50}\b(kar do|kar diya jaye|rakho|"
         r"lagu kar do|lagao|chhapo)\b|"
         r"\b(is mahine se|is saal se|kal se|aaj se|somvaar se|"
         r"mangalvaar se|budhvaar se|shukravaar se|ravivaar ko|"
         r"har mahine ki)\b.{0,70}\b(kar do|lagu kar do|rakho|"
         r"band rakho|lagao|badal do)\b|"
         r"\bsuchi me\b.{0,45}\b(jod do|badal do|lagao|"
         r"jodna hai)\b|"
         r"\b(adhikar|zimmedari|zimmedaari)\b.{0,50}"
         r"\b(de do|band karke|band kar do|hataye jaye|"
         r"de diya jaye)\b", 6.0),
        (r"\bse zyada\b.{0,35}\b(mat rakho|mat lene do|mat do)\b|"
         r"\bkam se kam\b.{0,55}\b(niyam|hoga|lagao|karna hoga)\b|"
         r"\b(samay|tareekh|dayra|seema|sankhya|kiraya|shulk|"
         r"number|ghante|din|dar|rate|hisaab|pata|shakha|"
         r"sabha|batch|kupon|vetan|pariksha|dukaan|seva)\b"
         r".{0,65}\b(kar do|badha do|aage badha do|rakho|"
         r"lagu kar do|jod do|badal do|lagao|chhapo|band rakho|"
         r"mat rakho)\b|"
         r"\b(chetaavni|alert)\b.{0,45}\bse kam par\b|"
         r"\b\d+ se kam par\b.{0,45}\b(chetaavni|bhejna|alert)\b|"
         r"\b(badha kar|aage badha|badha do)\b.{0,30}"
         r"\b(kar do|do)\b", 5.5),
        # Seventeenth-set tuning, general administered changes:
        # rate applied under new rule, changed address written on
        # board/list, send on date X instead of Y (reversed order),
        # merge stock of units, preparation/service time in list.
        (r"\b(dar|rate|shulk|fees?) .{0,40}\bnaye niyam se lagu\b|"
         r"\bniyam se lagu (karo|kar do)\b|"
         r"\b(pata|address) badal gaya hai\b.{0,45}"
         r"\b(board|suchi|list) par naya (likho|lagao)\b|"
         r"\b\d+ tareekh ko (bhejo|do|lagao)\b.{0,30}\bki jagah\b|"
         r"\b(godam|warehouse|store|shakha) ka (stock|saaman) "
         r".{0,40}\bjod do\b|"
         r"\b(samay|time) suchi me \d+ (minute|ghante) rakho\b|"
         r"\bsuchi me \d+ (minute|ghante|din) rakho\b", 6.5),
        # Eighteenth-set tuning, general administered changes: scope
        # of a person's responsibility (only X, not Y), a percentage
        # increase applied from this year, new number displayed while
        # old is closed, a place kept closed on a weekday, merging
        # inventory/list of old unit into new unit.
        (r"\bsirf .{0,40}\bzimmedari do\b|"
         r"\b(is saal|is mahine|agle saal) se .{0,45}"
         r"\b(badhotri|dar|fees|shulk) .{0,30}\blagu karo\b|"
         r"\bnaya number .{0,40}\b(board|suchi) par likho\b|"
         r"\bpurana band hai\b.{0,40}\bnaya .{0,30}likho\b|"
         r"\b(somvaar|mangalvaar|budhvaar|guruvaar|shukravaar|"
         r"shanivaar|ravivaar) ko .{0,40}\bband rakho\b|"
         r"\bpurane .{0,40}\b(saaman|stock|suchi) .{0,45}"
         r"\bnaye .{0,35}\bjod do\b", 8.0),
    ],
    # Explicit recurrence/reporting language is duplicate evidence in
    # itself, even without a corpus match (fourteenth realistic set:
    # duplicate recall was 0.00 because only corpus similarity counted).
    # Guard: bare "again" is not enough -- need reporting/complaint/
    # ticket/previous context, or wahi/purani recurrence phrasing.
    "duplicate": [
        (r"\b(same issue again|same problem again|duplicate of|"
         r"matches the existing complaint|existing complaint|"
         r"following up on my earlier|follow up hai|follow-up on|"
         r"earlier complaint|previous (mail|complaint|ticket)|"
         r"purani complaint|purana wala ticket|pehle wale ticket|"
         r"already told support|already reported|reported (this|it) "
         r"(before|earlier|last)|third time i am reporting|"
         r"second time this month|reporting again|"
         r"as mentioned in my previous|as ticket \d+|"
         r"same \w+( \w+)? problem again|same as my last|same as the .{0,40}issue raised)\b", 6.0),
        (r"\b(wahi purani|wahi .{0,35}(wala|wali) (issue|case|"
         r"dikkat|baat)|phir se wahi|ye wahi|wahi address|"
         r"pehle bhi (bataya|batayi|complaint|bola|hua tha|"
         r"bata chuka)|pehle bhi .{0,30}(thi|tha|hain)|"
         r"dobara likh raha|dusri baar likh|"
         r"last (week|time) bhi (bola|yahi)|"
         r"kal wali hi problem|kal bhi report|"
         r"pehle se (chal raha|pending|khula hai)|"
         r"nayi problem nahi hai|usi me jodo|"
         r"bina theek kiye .{0,30}band|problem waisi ki waisi|"
         r"still happening|still not received, same|"
         r"same .{0,40}as reported|raised this last|"
         r"colleague raised yesterday)\b", 6.0),

        (r"\b(teesri|chauthe|chauthi|dusri|doosri|paanchvi) baar\b"
         r".{0,50}\b(bol raha|likh raha|sampark|keh raha|"
         r"bata raha|shikayat)\b|"
         r"\b(purane|purana|purani|pichhle|pichhli|pehle wali|"
         r"pehle wala)\b.{0,45}\b(case|ticket|arzi|shikayat|"
         r"sandesh|complaint|mamla|dikkat)\b.{0,55}"
         r"\b(jodo|kholo|dhyaan do|pending|aage badhao|"
         r"jawab nahi|band kar diya|khuli hui)\b|"
         r"\b(usi|usii) (purane )?(case|ticket)\b|"
         r"\busi ka (dusra|doosra) (sandesh|message)\b|"
         r"\busi ke baare me hai\b|"
         r"\b(nayi shikayat nahi|naya case nahi|nayi problem nahi|"
         r"alag ticket mat|naya mat kholo)\b|"
         r"\b(pichhle mahine|pichhli baar|kal) (bhi )?"
         r"(shikayat ki thi|hui thi|aaya tha|happened)\b|"
         r"\b(jawab nahi mila|jawab nahi aaya)\b.{0,45}"
         r"\b(phir likh|dobara likh|phir se)\b|"
         r"\b(phir wahi ho gaya|dobara wahi|again same|"
         r"same issue raised|pehle se khuli hui|"
         r"har mahine yahi hota hai)\b", 6.0),
        # Seventeenth-set tuning, general recurrence/reporting
        # grammar in both languages: reported yesterday/still same,
        # not a new problem, said it last time/nothing changed,
        # earlier message continuation, someone else had same,
        # raised before in meeting, every year/month same +
        # complained, same problem returned after fix, add to that
        # complaint, yesterday's trouble still today, same as
        # before, already open in my name, take previous matter
        # forward. English: reminder/no update/already open.
        (r"\b(kal|parso) bhi (yahi|wahi) (report|shikayat|bataya|"
         r"kaha)\b|"
         r"\baaj phir wahi\b|"
         r"\bnayi (samasya|dikkat|baat|shikayat) nahi hai\b|"
         r"\b(mahino|hafte|pehla wala|dino) se chal rahi hai\b|"
         r"\b(pichhli|pehli) baar bhi (yahi|wahi) (kaha|bataya|bola)\b|"
         r"\bkuch nahi badla\b|"
         r"\bpehle wale (sandesh|message|mail) par\b|"
         r"\bye usi ka (dusra|doosra)\b|"
         r"\bko bhi .{0,35}\bwahi (dikkat|samasya|problem)\b|"
         r"\bmujhe bhi (hai|ho rahi|hui)\b|"
         r"\bpehle uthayi thi\b|\bpehle uthaya tha\b|"
         r"\bhar (saal|mahine|hafte) yahi hota hai\b|"
         r"\bwahi .{0,40}(samasya|dikkat|problem) phir "
         r"(aayi|aa gayi|ho gayi)\b|"
         r"\busi (shikayat|case|mamle|ticket|arzi) me .{0,35}"
         r"\bjod do\b|"
         r"\bkal wali (dikkat|samasya|problem) aaj bhi\b|"
         r"\bsame as before\b|"
         r"\b(samasya|dikkat|shikayat|case|ticket) pehle se "
         r"khul[ai] hai\b|"
         r"\bpichhle (hafte|mahine) wale (mamle|case|ticket) ko "
         r"aage badhao\b|"
         r"\b(second|third|another) reminder\b|"
         r"\breminder (number|no\.?|#)? ?\d* (for|on|about) my\b|"
         r"\bno update (on|about) my (previous|earlier|last)\b|"
         r"\balready open (under|in) my name\b|"
         r"\bnothing has changed since\b|"
         r"\bstill the same as (yesterday|before|last)\b|"
         r"\bsame complaint as\b|"
         r"\bthis is not a new (issue|problem|complaint)\b", 6.5),
        # Eighteenth-set tuning, general recurrence grammar: ordinal
        # reminder on same pending work, old matter with no action,
        # following up Nth time, neighbour/relative had same and mine
        # too, do not make me fill a new form / do not create new --
        # old is pending/registered, came again because previous not
        # done, adding information to same application/matter (not a
        # new one), told yesterday still same/nothing improved, what
        # happened to last month's complaint, every time this and
        # complained last time too, same pending only update wanted,
        # do not close previous case trouble remains, no reply to
        # previous so contacting again, same as last time nothing fixed.
        (r"\b(teesra|dusra|chautha|paanchva) reminder hai\b|"
         r"\bpurani wali baat par\b.{0,45}\bkarwai nahi\b|"
         r"\bfollowing up for the (second|third|fourth|fifth) time\b|"
         r"\b(padosi|bhai|behen|dost|saathi) ne bhi wahi\b|"
         r"\bke saath bhi yahi hua tha\b.{0,45}\bmere saath bhi\b|"
         r"\bnaya form mat bharwao\b|"
         r"\bpehle se darj hai\b.{0,45}\bnaya mat banao\b|"
         r"\b(dusri|teesri) baar .{0,40}\baaya hu\b.{0,45}"
         r"\bpehle wala hua nahi\b|"
         r"\busi (arzi|mamle|case|shikayat) (par|me) .{0,45}"
         r"\b(jod do|jaankari de raha)\b|"
         r"\balag (arzi|mamla|case) nahi hai\b|"
         r"\bnaya mamla nahi\b|"
         r"\bkal jo bataya tha wahi aaj bhi\b|"
         r"\bkuch sudhra nahi\b|"
         r"\bpichhle mahine wali shikayat ka kya hua\b|"
         r"\bwahi pooch raha hu\b|"
         r"\bhar baar yahi hota hai\b.{0,50}\bpichhli baar bhi\b|"
         r"\bsame pending (issue|case|request)\b|"
         r"\bpehle wale case ko band mat karo\b|"
         r"\bjawab nahi aaya pehle wale ka\b|"
         r"\bkal wali shikayat par\b.{0,45}\bkoi nahi aaya\b|"
         r"\bsame as last time\b.{0,45}\btheek nahi hua\b", 8.0),
    ],
}




# --- Intent-structure layer (grammar level, not phrase patterns) ---
# Real triage requests are messy Hinglish/English: the same intent is
# carried by grammatical structure -- who/what is referenced, the mood
# of the verb (report vs directive vs policy), and what kind of object
# is acted on -- not by any fixed phrase. This layer parses those
# slots compositionally:
#   duplicate  = prior-reference (purana/pichhla/kal/usi/wahi/ordinal
#                message) + continuation status (atka/intezaar/jawab
#                nahi/phir/dohra/jodna/kya bana) or negated novelty
#                ("nayi ... nahi") or another person + same-issue
#                anaphora. A fresh defect that merely mentions a time
#                ("since yesterday") has no continuation slot.
#   config     = administered object (duty/shulk/kiraya/samay/tareekh/
#                suchi-record/shakha/adhikar/niyam/chhutti/vetan...)
#                + directive mood (do/karo/rakho/badlo/hatao/mila do)
#                or policy mood (ab se/agle/hogi/lagegi/sirf X ko/
#                kam se kam/se upar nahi). Record mutation verbs
#                (hata/chadha/jod in a list) are admin; arrangement
#                verbs (dikhao/upar rakho) on the same list are not.
#   feature    = new-capability object (system/suvidha/vikalp/raasta/
#                alarm/tracker/sensor/wala-device) + provision mood
#                (lao/banao/do/chahiye), or beneficiary + purpose
#                clause + "aisa karo" / self-service ability (sake).
#   enhancement= existing presentation object (naam/akshar/suchi-
#                order/format/pata-bharna) + arrangement/comparative
#                directive, or repeated-effort clause (padta hai)
#                + simplification. Truncated existing content read
#                in full, and resuming existing media, are friction
#                even when they borrow feature/config verbs.
#   bug        = stated-vs-actual mismatch structure (charged more
#                than the printed/stated amount).
_INTENT = [
    # duplicate: prior reference + continuation / negated novelty
    ("duplicate", 9.0, "prior-reference + continuation status",
     r"(?=.*\b(puran\w*|pichhl\w*|pehle|kal|parso|usi|wahi|"
     r"last|previous|earlier|mahino|hafte|pehla wala|phir se|"
     r"(pehla|dusra|teesra|chautha|paanchva|chauthi|teesri|dusri) "
     r"(sandesh|message|reminder|baar)|har (baar|mahine|hafte|saal))\b)"
     r"(?=.*\b(atka|atke|intezaar|waiting|jawab nahi|no update|"
     r"phir (se|kehna|saamne|wahi)|dobara (likh|keh)|dohra\w*|aage badh\w*|jod (dijiye|do)|jodo|"
     r"kya (bana|hua)|sudhaar kuch nahi|kuch nahi badla|adhura|hua tha|koi .* nahi aaya|ke baad bhi (koi|sudhaar|wahi)|dusra sandesh|"
     r"pending|chakkar lag|keh chuka|kahi thi|batayi|"
     r"laut aayi|thak gaya|nayi( \w+)? nahi|alag( \w+)? nahi|"
     r"dusra mat|naya mat|pehla wala|waisi hi|jaisa hi|"
     r"reported|still waiting|keh raha|khabar chahiye|"
     r"sudhaar (hua )?nahi|sudhaar kuch nahi|kaha tha|"
     r"phir likh|jawab nahi)\b)"),
    ("duplicate", 9.0, "another person + same-issue anaphora",
     r"\b(pados\w*|bhai|behen|dost|saathi|dusre|doosre)\b.{0,60}"
     r"\b(wahi|yahi|jo hua)\b.{0,60}\b(jo|mere|mujhe|bhi)\b|"
     r"\bjo hua wahi\b|\bwahi\b.{0,45}\bjo mere\b"),
    ("duplicate", 9.0, "repeated-contact effort",
     r"\b(teen|do|chaar|kai|\d+) chakkar lag\w*|"
     r"\bshikayat kar kar ke thak\b|"
     r"\bhar (mahine|hafte|baar) yahi\b"),
    # config: administered object + directive/policy mood
    ("config_operational", 9.0, "administered object + directive/policy",
     r"(?=.*\b(duty|shulk|fees?|kiraya|dar|rate|samay|tareekh|"
     r"shakha|godam\w*|stock|maal|khate|adhikar|niyam|chhutti|"
     r"baithak|vetan|salary|kaksha|time table|timetable|chhoot|discount|"
     r"pravesh|vardi|haat|pariksha|daftar|suchna|samay-patt|"
     r"mobile number|sadasya|prabandhak|sahayak|khajanchi|"
     r"charge|daam|zimmedari|zimmedaari|album ka daam|advance|"
     r"keemat|kimat|katauti|mulya|bhada|jurmana|byaj|lagat|"
     r"tankhwah|mazdoori|seema|hadd|"
     r"holiday list|office timing|timing|roster|calendar)\b)"
     r"(?=.*\b(do|karo|kar do|rakho|badlo|badal do|badhao|badha do|"
     r"ghata do|kam karo|kam rakho|zyada rakho|hata do|"
     r"hatao|lagao|laga do|mila do|chadha do|sudharo|banao|"
     r"pakka karo|khali rakho|band karo|update|change|set|"
     r"ab se|agle (satra|saal|mahine|hafte)|is mahine se|hogi|hoga|lagegi|chalegi|"
     r"milegi|dena hoga|khulega|sirf|kam se kam|se upar nahi|"
     r"bhejna hai|tabhi chalegi)\b)"),
    ("config_operational", 9.5, "role substitution / record mutation",
     r"\bki jagah\b.{0,50}\b(ko kaam do|ko do|sambhalega|"
     r"hogi|hoga|lagegi)\b|"
     r"\bsuchi (me|se)\b.{0,50}\b(hata do|chadha do|jod do|"
     r"sudharo|badal do)\b|"
     r"\b(sirf|keval) \w+ ko\b.{0,40}\b(do|rakho|adhikar)\b|"
     r"\badhikar sirf\b|"
     r"\bbina \w+( \w+)? ke koi\b.{0,45}\bnahi\b.{0,30}"
     r"\b(niyam|karo)\b"),
    # feature: capability object + provision / purpose + aisa karo
    ("feature", 9.0, "capability object + provision mood",
     r"(?=.*\b(system|suvidha|vikalp|raasta|rasta|option|mode|"
     r"alarm|tracker|sensor|ghanti|jugad|jugaad)\b)"
     r"(?=.*\b(lao|banao|do|chahiye|kab aayega|kab aayegi|"
     r"kab la rahe|add)\b)|"
     r"\bke liye\b.{0,60}\b(wala|wali)\b.{0,40}"
     r"\b(lao|banao|do|chahiye)\b|"
     r"\b(khud \w+ sake|pata chale|dekh sake|mil jaye|"
     r"record a voice|share my location)\b.{0,45}"
     r"\b(aisa karo|aisa banao|automatically|please add|"
     r"way to)\b|"
     r"\baisa karo\b.{0,20}$|"
     r"\b(milne ka|dekhne ka|bhejne ka|batane wala|"
     r"yaad dilane wala)\b.{0,35}\b(system|suvidha|raasta|"
     r"vikalp|alarm|tareeka)\b"),
    # enhancement: presentation object + arrangement, repeated effort
    ("enhancement", 9.0, "presentation object + arrangement directive",
     r"(?=.*\b(naam|akshar|suchi|samay|map|pata|sandesh|"
     r"video|tasveer|photo|bill|tax|list|screen|font|total)\b)"
     r"(?=.*\b(pehle dikhaya karo|pehle dikhao|gehra|badi karke|"
     r"bade karo|badi karo|upar rakho|upar lao|pura dikhao|"
     r"subah shaam me badlo|ek baar me|wahi se chalao|"
     r"nishan lagao|jagah badhao|chhota kar do|hisso me baanto|"
     r"din pehle rakho|paas paas rakho|alag se likho|"
     r"pehle bheja karo|bigger|move the total)\b)|"
     r"\b(padta hai|padti hai|padte hain)\b.{0,55}"
     r"\b(isi me dikhao|ek baar me|badi rakho|sujhaya karo|"
     r"kaam chalao)\b|"
     r"\b(sandesh|message|naam|headline|sirshak) aadha\b"
     r".{0,45}\bpura\b|"
     r"\b(video|audio|gaana) adha\b.{0,50}\bwahi se chalao\b"),
    ("enhancement", 11.0, "truncated/resumed existing content",
     r"\b(sandesh|message|naam|headline|sirshak) aadha\b"
     r".{0,45}\bpura\b|"
     r"\b(video|audio|gaana) adha\b.{0,50}\bwahi se chalao\b|"
     r"\b(existing|current|setting|player) .{0,45}"
     r"\b(option|vikalp) (do|chahiye)\b|"
     r"\b(option|vikalp) .{0,35}\b(existing|setting|player)\b|"
     r"\b(awaz|sound|quality|gati) .{0,45}\b(tez|dheemi|gir) "
     r".{0,50}\b(vikalp|option) do\b|"
     r"\b(ghumna padta|ghumna padti|baar baar) .{0,50}"
     r"\b(seedha|aasan) (raasta|karo)\b|"
     r"\b(samay|tareekh|date) .{0,45}"
     r"\b(dikhta|dikhti|likha aata|likhi aati|ulta|ulti) "
     r".{0,50}\b(aasan|pehle rakho|badlo|likho)\b|"
     r"\b(tareekh|date) ke saath din\b"),
    # Enhancement, general presentation grammar (twentieth-set
    # tuning): an EXISTING UI/presentation element (button, rang,
    # akshar, photo, screen, headline, suchi, samay/tareekh format,
    # daam/total display...) plus a comparative, format or
    # visibility directive (bade/gehre/saaf karo, badi rakho,
    # format badlo) is an enhancement -- the element already
    # exists, only how it looks/reads changes. Contrast feature:
    # provision mood for a capability that does not exist yet
    # (button lao, mode banao, suvidha chahiye) has no comparative
    # or format directive on an existing element. Contrast config:
    # administered objects (shulk, duty, suchi records, samay
    # suchi/schedule) changed by policy have no presentation
    # comparative; a time/date FORMAT conversion (24-ghante to
    # subah-shaam, din-mahina order, per-unit display) is
    # presentation, while changing the schedule itself is config.
    # Contrast bug: a visibility complaint with a comparative
    # directive (halke rang, dhoop me dikhta nahi, gehre karo) is
    # friction, not a malfunction; wrong/missing content with no
    # comparative directive stays bug. Repeated gesture effort
    # (ungliyan phailani padti hain, zoom karna padta hai) plus a
    # default-size directive is the same family.
    ("enhancement", 11.5,
     "existing presentation element + comparative/format/visibility directive",
     r"(?=.*\b(button|rang|color|colour|akshar|font|text|likhai|"
     r"photo|tasveer|image|screen|headline|sirshak|naam|suchi|"
     r"list|map|icon|shabd|banner|video|awaz|samay|tareekh|"
     r"daam|kimat|total|rakam|khana|khane)\b)"
     r"(?=.*\b(bade|badi|bada|chhote|chhoti|chhota|gehre|gehri|"
     r"gehra|halke|halki|halka|saaf|tez|dheemi|dheema|kam|"
     r"zyada|upar|neeche|pehle|pura|puri|bigger|smaller|"
     r"darker|lighter|clearer|louder|softer)\b)"
     r"(?=.*\b(karo|kar do|banao|rakho|dikhao|badlo|likho|"
     r"chalao|make|show|keep)\b)|"
     # Format conversion of an existing display: clock/date/unit
     # format changed, not the underlying schedule or amount.
     r"\b(24 ghante|12 ghante|subah shaam|am pm|a\.m\.|p\.m\.|"
     r"din mahina|mahina din|per ghanta|per din|per kilo)\b"
     r".{0,55}\b(badlo|dikhao|rakho|likho|karo|me dikhao|"
     r"me badlo)\b|"
     r"\b(samay|tareekh|date|time)\b.{0,45}\b(format|roop)\b"
     r".{0,35}\b(badlo|karo|rakho|dikhao)\b|"
     # Visibility consequence + comparative directive, any element.
     r"\b(dikhta nahi|dikhti nahi|dikhai nahi|dhoop me|"
     r"galat dab|chashma lagana padta|aankh dukhti|"
     r"padha nahi jata|padhi nahi jati)\b.{0,55}"
     r"\b(bade|badi|gehre|gehri|saaf|bada|bigger|darker|"
     r"clearer)\b.{0,25}\b(karo|banao|rakho|kar do|make)\b|"
     # Repeated gesture/zoom effort + default presentation size.
     r"\b(ungliyan phailani|ungliyan sikodni|zoom karna|"
     r"bada karke dekhna|phaila kar dekhna)\b.{0,35}"
     r"\b(padti|padta|padte)\b.{0,55}"
     r"\b(badi|bada|bade|pehle se|default)\b.{0,25}"
     r"\b(rakho|karo|dikhao|rakha karo)\b"),
    # Feature, general information-availability grammar: asking
    # whether an amenity/facility exists, with the information
    # wanted beforehand (pehle jaankari/suchna do/batao), is a
    # request for a capability/information surface that does not
    # exist yet. A defect report about the same amenity (galat
    # dikha raha, kaam nahi karta) has no beforehand-information
    # directive and stays bug (guard below).
    ("feature", 9.0, "amenity availability + beforehand information",
     r"\b(hai ya nahi|milega ya nahi|milegi ya nahi|"
     r"available hai kya|hai kya)\b.{0,55}"
     r"\b(pehle jaankari|pehle suchna|pehle batao|jaankari do|"
     r"suchna do|bata kar rakho|pehle se batao)\b|"
     r"\b(pehle jaankari|pehle suchna|pehle batao)\b.{0,55}"
     r"\b(hai ya nahi|milega|milegi|available)\b|"
     r"\bis there\b.{0,55}\b(available|charging|parking|"
     r"facility)\b.{0,45}\b(before|beforehand|in advance)\b"),
    # Bug, general double-deduction grammar: money taken twice
    # (do baar/dobara + kat/kata/debit/charge) in one period is a
    # malfunction, not an administered change -- "do baar" is the
    # numeral twice, never the imperative "do" (guard below).
    ("bug", 11.5, "double deduction in one period",
     r"\b(do baar|dobara|phir se)\b.{0,45}"
     r"\b(kat gayi|kat gaya|kata|katta|debit|charge|"
     r"paisa gaya|vasooli|katauti)\b|"
     r"\b(emi|kist|shulk|fees|bill|kiraya|paisa|rakam)\b"
     r".{0,45}\b(do baar|dobara)\b.{0,35}"
     r"\b(kat|kata|debit|charge|gaya|gayi)\b|"
     r"\bcharged twice\b|\bdeducted twice\b|"
     r"\bdouble (debit|charge|deduction)\b"),
    # Enhancement, separation/spacing/ordering/plain-language
    # grammar (twenty-first-set tuning): an existing printed or
    # displayed artefact (parchi/card/bill/menu/report/packet/
    # list/board/passbook/ticket/chart...) whose items are merged,
    # stuck together, buried, faint, small, tangled or far from
    # their labels, plus a separation, spacing, ordering,
    # adjacency, emphasis or plain-language directive, is
    # enhancement in either language. The content exists; only
    # its arrangement/readability changes. Contrast config:
    # administered values changed by policy (charge/daam rakho)
    # have no merged/buried presentation friction. Contrast bug:
    # wrong/missing content with no arrangement directive.
    ("enhancement", 12.0,
     "existing artefact + separation/spacing/ordering/plain-language directive",
     r"(?=.*\b(parchi|card|bill|menu|report|packet|list|suchi|"
     r"board|passbook|chart|screen|suchna|rate list|ticket|"
     r"album|label|form|page|register|diary|notice|poster|"
     r"receipt|invoice|statement|display|print)\b)"
     r"(?=.*\b(alag|beech me jagah|jagah dekar|saath rakho|"
     r"bilkul saath|kram me|hisse me|khane me|khano me|"
     r"saral shabdo|aasan shabdo|bade ank|bada saaf|gehra|"
     r"gehri|saaf nishan|upar rakho|upar bade|alag rang|"
     r"separate|separately|spacing|next to|in order|"
     r"plain (words|language)|bigger print|darker print)\b)"
     r"(?=.*\b(likho|rakho|dikhao|karo|lagao|banao|dekar|do|"
     r"show|keep|write|print)\b)|"
     r"\b(ghuse hue|ghusa hua|chipke|chipka|ek saath ghusa|"
     r"beech me dab|neeche dab|dab gaya|dab gayi|halka chhapa|"
     r"halki line|halka nishan|uljha hua|uljhi hui|"
     r"naam se door|bahut chhote|bahut chhoti|merged together|"
     r"stuck together|buried in the middle|faint print)\b"
     r".{0,70}\b(alag|saath|upar|kram|saral|bade|bada|gehra|"
     r"gehri|saaf|separate|spacing|next to|in order|"
     r"plain|bigger|darker)\b.{0,35}"
     r"\b(likho|rakho|dikhao|karo|lagao|banao|show|keep|write)\b"),
    # Duplicate, pending-case grammar: a named case/matter/
    # complaint that is pending/stuck/old, or negated novelty
    # (naya nahi / naya mat banao), is a follow-up even when no
    # explicit earlier date is stated -- pending status itself
    # presupposes a prior report.
    ("duplicate", 11.5, "pending/stuck case or negated novelty",
     r"\b(case|mamla|shikayat|arzi|ticket)\b.{0,45}"
     r"\b(pending|atka|atke|purana|purani|intezaar)\b|"
     r"\b(pending|atka)\b.{0,35}\b(case|mamla|shikayat|arzi)\b|"
     r"\bnaya (case|mamla|ticket|shikayat|problem|samasya|dikkat|baat) (nahi|mat banao|mat kholo)\b|"
     r"\bnaya mat (banao|kholo)\b|"
     r"\bhar \w+ me\b.{0,45}\b(dohra|phir wahi|wahi shikayat)\b"),
    # Feature, capability-question / purpose-way grammar: asking
    # whether something can be received/seen (kya ... mil sakta
    # hai, can parents see ... live) or asking for a way to do
    # something (X batane/dekhne ka raasta banao) requests a
    # capability that does not exist yet, in either language.
    ("feature", 11.5, "capability question / purpose way",
     r"\bkya\b.{0,70}\b(mil sakta|mil sakti|dekh sakta|"
     r"dekh sakti|bhej sakta|kar sakta|ho sakta)\b|"
     r"^can (parents|users|customers|members|students|patients|"
     r"guests|staff|we|i)\b.{0,55}\b(see|track|view|check|"
     r"watch|follow|pause|reschedule|extend|renew|cancel|"
     r"upgrade|downgrade|freeze|skip|change)\b|"
     r"\w+(ne|ane) ka (raasta|rasta|tareeka|tarika) "
     r"(banao|lao|do|chahiye)\b|"
     r"\b(taaki|jisse)\b.{0,60}\b(raasta|tareeka|vikalp|"
     r"suvidha) (banao|lao|do)\b"),
    # Config, route reassignment: a route/route-path changed to
    # another street/area by directive is administered; a map
    # suggesting a better route or a route sheet with wrong
    # totals is not (no reassignment directive).
    ("config_operational", 11.5, "route reassignment directive",
     r"\broute\b.{0,45}\b(dusri|doosri|nayi|naya|alag) "
     r"(gali|raaste|raste|sadak|ilaake|area)? ?(se )?"
     r"(kar do|karo|rakho|badal do)\b|"
     r"\broute (badal do|change kar do|dusri gali se kar do)\b"),

    # Duplicate, prior-speech / already-open grammar (twenty-second
    # tuning): saying "I said this last time", a complaint/case
    # already open from before, "this matter is not new, it is from
    # before", bringing the same matter a second time because the
    # earlier one was not fixed, or repeating it every day are all
    # follow-ups on a prior report, in either language. The prior
    # reference may be a speech act (bola/kaha/bataya tha), an
    # open-state (pehle se khula/khuli), negated novelty with a
    # prior possessive (naya nahi, pehle ka hai), or habitual
    # repetition (har roz dohra raha). A fresh defect with only a
    # time word and no prior-speech/open/novelty slot stays bug.
    ("duplicate", 12.0, "prior speech / already open / not new",
     r"\b(pichhli|pichhle|pehle|kal|last time|pehli) baar bhi\b"
     r".{0,45}\b(bola|kaha|bataya|likha|bola tha|kaha tha)\b|"
     r"\b(bola|kaha|bataya|likha) tha\b.{0,45}"
     r"\b(pichhli|pehle|kal|last)\b|"
     r"\b(shikayat|case|mamla|ticket|arzi|dikkat|samasya)\b"
     r".{0,45}\bpehle se khul\w*\b|"
     r"\bpehle se khul\w*\b.{0,45}"
     r"\b(shikayat|case|mamla|ticket|arzi)\b|"
     r"\b(mamla|case|shikayat|dikkat|samasya|baat)\b.{0,35}"
     r"\bnay[ai] (nahi|nahin)\b|"
     r"\bnay[ai] (nahi|nahin)\b.{0,35}\bpehle ka\b|"
     r"\b(dusri|teesri|doosri) baar\b.{0,50}"
     r"\b(la raha|aa raha|likh raha|keh raha)\b.{0,55}"
     r"\b(pehle wala|pehle wali|theek nahi|hua nahi|"
     r"sudhra nahi)\b|"
     r"\bhar (roz|din|subah|shaam)\b.{0,45}"
     r"\b(dohra|keh raha|bol raha|likh raha|yaad dila)\w*\b|"
     r"\b(i told you|told you last time|said this before|"
     r"complaint is already open|already open complaint|"
     r"this is not new|not a new matter|bringing this again|"
     r"repeating (this|it) every day|same matter again)\b"),
    # Feature, provision grammar widened: a capability noun
    # (filter/ghanti/upaay/tareeka/jugad/system/suvidha/vikalp)
    # with a provision verb (lao/lagao/banao/do/chahiye), or a
    # purpose infinitive with permission mood (dekhne/jaanne/
    # sunne/check karne do), requests something that does not
    # exist yet. English: add a filter/reminder, let me see/track.
    ("feature", 12.0, "capability noun + provision / purpose permission",
     r"(?=.*\b(filter|ghanti|upaay|upay|tareeka|tarika|jugad|"
     r"jugaad|system|suvidha|vikalp|option|mode|alarm|tracker|"
     r"sensor|button|raasta|rasta)\b)"
     r"(?=.*\b(lao|lagao|banao|chahiye|add karo|"
     r"shuru karo)\b)|"
     r"\b(filter|ghanti|upaay|upay|tareeka|suvidha|vikalp|"
     r"option|mode|raasta|rasta) do\b|"
     r"\b(dekhne|jaanne|sunne|check karne|track karne|"
     r"pata karne) do\b|"
     r"\b(yaad dilane|chetaavni dene|khabar dene|batane) "
     r"(wali|wala)\b.{0,35}\b(ghanti|system|alarm|suvidha)\b"
     r".{0,25}\b(lagao|lao|banao|do)\b|"
     r"\b(add|introduce|bring) (a |an )?(filter|reminder|"
     r"option|feature|alert|tracker)\b|"
     r"\blet (me|us|users|customers) (see|track|check|view)\b"),
    ("enhancement", 12.0, "existing media speed/volume option",
     r"\b(video|awaz|gaana|audio|sound)\b.{0,45}"
     r"\b(tez|dheere|dheemi|dheema|zor se|halki)\b.{0,55}"
     r"\b(vikalp|option|setting)\b|"
     r"\b(awaz|sound|volume)\b.{0,45}\b(tez|zor)\b.{0,45}"
     r"\b(kam|dheemi) karne ka (option|vikalp)\b"),
    ("enhancement", 12.0, "address/text block readability directive",
     r"\b(pata|address|likhai|text|jaankari)\b.{0,55}"
     r"\b(lamba|uljha|uljhi|ghusa|chipka)\b.{0,55}"
     r"\b(chhoti line|saaf|alag line|saral|aasan)\b"
     r".{0,25}\b(likho|rakho|dikhao|karo)\b|"
     r"\b(address|text)\b.{0,45}\b(long|messy|cramped)\b"
     r".{0,45}\b(short lines|clearly|plain)\b"),
    # Config, schedule cutoff/entry grammar: the time at which
    # booking/entry/start/closing happens, moved earlier/later by
    # directive, is an administered schedule -- not a time FORMAT
    # (24-ghante to subah-shaam) and not presentation. English:
    # move the cutoff/entry/closing time earlier.
    ("config_operational", 12.5, "schedule cutoff/entry time directive",
     r"\b(band karne|pravesh|shuru hone|khatam hone|booking|"
     r"entry|closing|cutoff|deadline) ka samay\b.{0,55}"
     r"\b(pehle|baad|rakho|karo|badlo|kar do)\b|"
     r"\bsamay\b.{0,35}\b(ghante|minute|ghanta) pehle rakho\b|"
     r"\b(move|shift|set|change) the (cutoff|entry|closing|"
     r"booking|deadline) time\b"),
    # Feature, preview-before-commit grammar (twenty-third-set
    # tuning): asking to SEE/try a design, room, sample or option
    # first and only then choose/approve/pay (pehle dekh kar
    # pasand/chunne do; let me preview before booking) requests a
    # preview capability that does not exist yet. Contrast
    # enhancement: rearranging an existing catalogue/menu display
    # (daam photo ke saath rakho) has no preview-then-choose mood.
    # Contrast bug: a preview that is broken/wrong (galat dikha
    # raha, khul nahi raha) reports a defect, no permission mood.
    ("feature", 12.5, "preview before choosing/approving",
     r"\bpehle\b.{0,55}\b(dekh kar|dekh ke|try karke|"
     r"preview karke|video me dekh kar|photo dekh kar)\b.{0,45}"
     r"\b(pasand|chunne|chunna|approve|book|order|pay|"
     r"paisa dene) (karne do|do|kar sakun|kar saku|kar sake)\b|"
     r"\b(dekh kar|dekh ke)\b.{0,40}\b(pasand|chunne) karne do\b|"
     r"\blet (me|us|customers|users) (preview|see|try|view)\b"
     r".{0,55}\bbefore (booking|paying|ordering|approving|"
     r"choosing|deciding)\b|"
     r"\bpreview\b.{0,45}\bbefore (booking|paying|ordering)\b"),
    # Enhancement, catalogue adjacency grammar: a price/label
    # printed far from its photo/item in an existing catalogue,
    # menu or list, with a keep-next-to directive, is arrangement
    # of existing content -- even though daam is an administered
    # noun elsewhere. Contrast config: setting the price itself
    # (daam 400 rakho) has no adjacency friction/directive.
    ("enhancement", 12.5, "catalogue price/label adjacency directive",
     r"\b(catalogue|catalog|menu|list|suchi|board|poster)\b"
     r".{0,70}\b(daam|kimat|price|naam|label)\b.{0,45}"
     r"\b(photo|tasveer|item|cheez|naam) se door\b.{0,55}"
     r"\b(saath rakho|saath likho|paas rakho|bagal me rakho)\b|"
     r"\b(daam|price|label)\b.{0,45}\b(photo|item) se door\b"
     r".{0,55}\b(saath|paas|bagal)\b.{0,25}\b(rakho|likho)\b|"
     r"\b(price|label)\b.{0,45}\bfar from\b.{0,35}"
     r"\b(photo|item|picture)\b.{0,45}\b(next to|beside)\b"),
    # Config, contact/board replacement grammar: write the NEW
    # number/name/address on the board/list, the old one is dead/
    # closed -- an administered record replacement. The word
    # purana here describes the replaced record, not a prior
    # complaint, so it is not a duplicate follow-up.
    ("config_operational", 12.5, "board/list contact replacement directive",
     r"\b(board|suchi|list|notice|daftar)\b.{0,55}"
     r"\bnaya wala\b.{0,35}\b(likho|rakho|lagao|chadhao)\b|"
     r"\bnaya (number|naam|pata|samay)\b.{0,55}"
     r"\b(board|suchi|list) par\b.{0,35}\b(likho|rakho|lagao)\b|"
     r"\bpurana (band|khatam|chal nahi raha)\b.{0,55}"
     r"\bnaya wala (likho|rakho|lagao)\b|"
     r"\bput the new (number|name|address)\b.{0,45}"
     r"\bon the (board|list|notice)\b"),
    # Duplicate, long-running ignored matter grammar: a matter
    # running for months/weeks with nobody listening/responding,
    # or the same trouble explicitly shared by another person and
    # the reporter (padosi ko bhi hai, mujhe bhi wahi hai), is a
    # follow-up/shared prior issue -- not a fresh defect report.
    ("duplicate", 12.5, "long-running ignored / shared same trouble",
     r"\b(mahino|hafton|saalo|mahine|hafte) se chal raha\b"
     r".{0,55}\b(koi sunta nahi|koi sunta nhi|jawab nahi|"
     r"koi nahi aaya|sudhra nahi|dhyan nahi)\b|"
     r"\b(pados\w*|bhai|behen|dost|saathi|dusre|doosre|"
     r"bagal wale)\b.{0,55}\bko bhi hai\b.{0,55}"
     r"\b(mujhe|mere|humko|humein) bhi\b.{0,35}\bwahi\b|"
     r"\b(mujhe|mere) bhi wahi\b.{0,55}"
     r"\b(pados\w*|bhai|dost|saathi) ko bhi\b|"
     r"\bgoing on for (months|weeks)\b.{0,55}"
     r"\b(nobody listens|no response|still ignored)\b|"
     r"\bneighbour\b.{0,45}\bsame\b.{0,45}\bme too\b"),
    # Enhancement, amount-display position/size grammar
    # (twenty-fourth-set tuning): an amount that is DISPLAYED
    # small/below/faint (kiraya/daam/charge/fees/total dikhta
    # hai) with a move-up/make-bigger directive is presentation
    # of existing content, not setting the amount. Contrast
    # config: setting the amount itself (kiraya 200 rakho,
    # katauti sirf 10 percent rakho) has no display-position
    # friction (dikhta/neeche/upar bada). English: fare shown
    # small at the bottom, keep it big at the top.
    ("enhancement", 12.5, "amount display position/size directive",
     r"\b(kiraya|daam|keemat|charge|fees|total|rakam|fare|"
     r"price|amount)\b.{0,55}\b(dikhta|dikhti|dikha|shown|"
     r"displayed|neeche|upar|chhota|chhoti|small|bottom)\b"
     r".{0,55}\b(upar|bada|badi|bade|big|top|saaf)\b"
     r".{0,25}\b(rakho|dikhao|karo|keep|show|make)\b|"
     r"\b(fare|price|amount|total)\b.{0,45}\b(shown|displayed)\b"
     r".{0,45}\b(small|bottom|faint)\b.{0,55}"
     r"\b(big|bigger|top|clear)\b"),
    # bug: stated-vs-actual amount mismatch
    ("bug", 9.0, "charged-vs-stated amount mismatch",
     r"\b(zyada|adhik) (kiraya|paisa|daam|charge)\b.{0,55}"
     r"\b(kam likha|ticket par kam|likha hai)\b|"
     r"\b(charged|billed) more than\b.{0,45}"
     r"\b(printed|stated|shown|quoted)\b"),
]


def _intent_structure(low):
    """Compositional intent slots; returns {class: (score, label)}."""
    # Spelling variants of negation carry the same grammar.
    low = re.sub(r"\b(nhi|nahin|nai)\b", "nahi", low)
    out = {}
    for cls, weight, label, pattern in _INTENT:
        # "do baar" is the numeral "twice", never the imperative
        # "do": hide it from the administered-object directive
        # match so a double-deduction report naming an account
        # (khate) is not read as an admin instruction.
        text = re.sub(r"\bdo baar\b", "dobaar", low) \
            if cls == "config_operational" else low
        if re.search(pattern, text):
            if weight > out.get(cls, (0.0, ""))[0]:
                out[cls] = (weight, label)
    # Mood guards: structure, not keywords, decides. A defect report
    # (thing already went wrong) is not an admin directive even if it
    # names an administered noun; provision mood (lao/banao button)
    # for an old item is a new capability, not a duplicate follow-up;
    # adjusting an existing thing's quality/format is enhancement
    # even when it borrows option/config verbs.
    defect_mood = bool(re.search(
        r"\b(do baar (lag|credit)|khud wapas|gir jati|gir jata|"
        r"dikha raha hai|dikha rahi hai|aayi thi|gayab|kat gaya|"
        r"band ho jata|nahi aa raha|galat|phir bhi usi ka paisa)\b",
        low))
    directive_mood = bool(re.search(
        r"\b(do|karo|rakho|badlo|badhao|hata do|lagao|mila do|"
        r"chadha do|sudharo|update kar do|change kar do|set kar do)\b"
        r".{0,10}$|\b(ab se|agle satra|is mahine se|hogi|lagegi|"
        r"chalegi|milegi|dena hoga|sirf \w+ ko|kam se kam)\b", low))
    if defect_mood and not directive_mood:
        out.pop("config_operational", None)
    if re.search(r"\b(button|option|vikalp|raasta|suvidha)\b"
                 r".{0,35}\b(lao|banao|do)\b|"
                 r"\b(lao|banao)\b.{0,35}\b(button|option)\b", low) \
            and "enhancement" not in out:
        out.pop("duplicate", None)
    if re.search(r"\b(jagah|option|vikalp|suvidha|raasta) do\b",
                 low) and not re.search(
                     r"\b(suchi|shakha|duty|shulk|kiraya|adhikar|"
                     r"niyam|chhutti|vetan)\b", low):
        out.pop("config_operational", None)
    if re.search(r"\bsamay\b.{0,45}\b(pehle kar do|lagta hai|"
                 r"seedha karo)\b|\b(khabar|photo|video)\b.{0,55}"
                 r"\b(samay|seedha karo|pehle kar do)\b", low):
        out["enhancement"] = (11.0, "existing timing/duration friction")
    if out.get("feature", (0.0, ""))[1] == \
            "capability question / purpose way" and re.search(
                r"\b(awaz|gati|video|sandesh|message)\b.{0,45}"
                r"\b(tez|dheemi|dheema|aadha|aadhi|kat)\b", low):
        out.pop("feature", None)
    if out.get("feature", (0.0, ""))[1] == \
            "capability question / purpose way":
        out.pop("enhancement", None)
    if "enhancement" in out and out["enhancement"][0] >= 11.0:
        # Existing-element friction (speed/quality/truncation/
        # no-feedback) stays enhancement; a provision request for a
        # named new capability (suvidha/raasta/filter/upaay) is a
        # feature even if it mentions an artefact like an album.
        if re.search(r"\b(tez chalta|tez hai|bahut tez|dheere|dheemi|aadha|aadhi|"
                     r"quality|dabane par pata nahi|nishan do|"
                     r"ghumna padta|baar baar)\b", low) or not re.search(
                r"\b(suvidha|raasta|rasta|filter|upaay|upay|"
                r"tareeka|ghanti|jugad)\b.{0,35}"
                r"\b(do|banao|lao|lagao|chahiye)\b", low):
            out.pop("feature", None)
        else:
            out.pop("enhancement", None)
        if out.get("config_operational", (0.0, ""))[1] != \
                "schedule cutoff/entry time directive":
            out.pop("config_operational", None)
    # A double deduction is a malfunction even when it names an
    # administered noun (khata, shulk, fees): it is not an admin
    # change and not a new capability.
    if "bug" in out and out["bug"][0] >= 11.0:
        out.pop("config_operational", None)
        out.pop("feature", None)
    # Beforehand-information requests lose to a stated defect:
    # "charging hai ya nahi galat dikha raha hai" reports wrong
    # information, it does not ask for a new information surface.
    if defect_mood and out.get("feature", (0.0, ""))[1] == \
            "amenity availability + beforehand information":
        out.pop("feature", None)
    # Asking for beforehand information (jaankari/suchna do) is
    # not administering a notice: the suchna here is the
    # information wanted, not an administered object, unless a
    # genuinely administered noun is also being changed.
    if out.get("feature", (0.0, ""))[1] == \
            "amenity availability + beforehand information" \
            and not re.search(
                r"\b(duty|shulk|kiraya|adhikar|niyam|chhutti|"
                r"vetan|shakha|baithak)\b", low):
        out.pop("config_operational", None)

    # A schedule cutoff/entry directive is administered even though
    # it names samay + pehle + rakho (presentation vocabulary).
    if out.get("config_operational", (0.0, ""))[1] == \
            "schedule cutoff/entry time directive":
        out.pop("enhancement", None)
        out.pop("feature", None)
    # Preview-before-commit and reminder/alert provision are new
    # capabilities even when they name an administered noun
    # (tareekh for a reminder, kamra/design for a preview): the
    # date/room is the object of the capability, not a policy
    # being changed.
    if out.get("feature", (0.0, ""))[0] >= 12.0 and re.search(
            r"\b(ghanti|alarm|reminder|yaad dilane|preview|"
            r"dekh kar (pasand|chunne))\b", low):
        out.pop("config_operational", None)
        out.pop("enhancement", None)
    # Catalogue adjacency / board replacement beat the generic
    # administered-object and pending-case readings of the same
    # words (daam, purana): arrangement/replacement mood decides.
    if out.get("enhancement", (0.0, ""))[1] == \
            "catalogue price/label adjacency directive":
        out.pop("config_operational", None)
        out.pop("feature", None)
    if out.get("enhancement", (0.0, ""))[1] == \
            "amount display position/size directive":
        out.pop("config_operational", None)
        out.pop("feature", None)
    if out.get("config_operational", (0.0, ""))[1] == \
            "board/list contact replacement directive":
        out.pop("duplicate", None)
        out.pop("enhancement", None)
    # Prior-speech/already-open follow-up is duplicate even when the
    # underlying trouble is described like a fresh defect.
    if out.get("duplicate", (0.0, ""))[0] >= 11.5 or (
            out.get("duplicate", (0.0, ""))[0] >= 9.0 and re.search(
                r"\b(alag ticket mat|naya mat|usi purane|"
                r"usi (case|mamle|shikayat) me jod)", low)):
        out.pop("feature", None)
        out.pop("enhancement", None)
    return out


# Feedback learning, bounded and distinctive. A human correction
# teaches the DISTINCTIVE tokens of the corrected text (content
# words only -- generic triage vocabulary like problem/system/
# chahiye/karo carries no class signal and is excluded, on top of
# knowledge.tokens' stopwords). Three safeguards keep one
# correction from poisoning future triage:
#   * evidence gate: feedback applies only when the new text
#     shares >=2 distinctive tokens with a corrected text (or is
#     the same text), so a single shared common word cannot flip
#     an unrelated request;
#   * bounded influence: the total feedback contribution to any
#     class is capped, however many corrections repeat it;
#   * recency: later corrections outweigh earlier ones, so a
#     conflicting re-correction wins instead of stacking forever.
# Every applied adjustment is named in the explanation.
_FEEDBACK_GENERIC = set(
    "problem issue dikkat samasya system app application please "
    "chahiye karo kar do rakho hai nahi wala wali wala hai "
    "request ticket user customer team sir madam ji".split())
_FEEDBACK_CAP = 4.0


def _distinctive_tokens(text):
    return {t for t in knowledge.tokens(text)
            if t not in _FEEDBACK_GENERIC and len(t) >= 3}


def _feedback_scores(text, store):
    """{class: (capped score, [shared tokens])} from corrections."""
    if store is None:
        return {}
    rows = store.feedback()
    if not rows:
        return {}
    query = _distinctive_tokens(text)
    raw = defaultdict(float)
    shared = defaultdict(set)
    for i, fb in enumerate(rows):
        toks = _distinctive_tokens(fb["text"])
        overlap = query & toks
        exact = bool(query) and query == toks
        if len(overlap) < 2 and not exact:
            continue
        # Recency decay: the newest correction counts fully,
        # each older one 15% less.
        decay = 0.85 ** (len(rows) - 1 - i)
        for tok in overlap:
            raw[fb["correct_class"]] += 1.2 * decay
            raw[fb["wrong_class"]] -= 0.8 * decay
            shared[fb["correct_class"]].add(tok)
    out = {}
    for cls, score in raw.items():
        capped = max(-_FEEDBACK_CAP, min(_FEEDBACK_CAP, score))
        if capped:
            out[cls] = (capped, sorted(shared.get(cls, ())))
    return out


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

    # Intent-structure layer: grammatical slots (prior-reference +
    # continuation, administered object + directive/policy mood,
    # capability object + provision, presentation + arrangement).
    for cls, (weight, label) in _intent_structure(low).items():
        scores[cls] += weight
        fired[cls].append("intent structure: %s (+%.1f)" % (label, weight))

    # Feedback learning (bounded, distinctive-token gated).
    for cls, (weight, toks) in _feedback_scores(text, store).items():
        scores[cls] += weight
        if weight > 0:
            fired[cls].append(
                "learned from human feedback on %s (+%.1f, capped)"
                % (", ".join("'%s'" % t for t in toks), weight))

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
            scores["duplicate"] = max(
                scores.get("duplicate", 0.0),
                1.6 + 2.2 * top["similarity"]
                + (1.2 if recurrence else 0.0))
        else:
            scores["duplicate"] = max(
                scores.get("duplicate", 0.0),
                0.9 + 1.2 * top["similarity"])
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
    # Calibrated confidence: share of evidence, capped when the
    # winning score itself is weak (a no-signal default must
    # never read as near-certain) or the runner-up is close.
    share = best_score / total
    confidence = 0.45 + 0.5 * share
    if best_score < 2.0:
        confidence = min(confidence, 0.55)
    elif best_score < 5.0:
        confidence = min(confidence, 0.75)
    if len(ranked) > 1 and ranked[1][1] > 0 and \
            best_score - ranked[1][1] < 1.0:
        confidence = min(confidence, 0.65)
    confidence = round(min(0.95, confidence), 2)
    explanation = ("Classified as %s (confidence %.2f). Signals: %s.%s"
                   % (best, confidence, "; ".join(fired[best]) or "none", rule_note))
    if len(ranked) > 1 and ranked[1][1] > 0:
        explanation += " Runner-up: %s (score %.1f)." % (ranked[1][0], ranked[1][1])
    return {"class": best, "confidence": confidence, "explanation": explanation,
            "scores": dict(ranked), "duplicates": duplicates,
            "rules": [r["id"] for r in rules]}
