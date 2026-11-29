"""Every setting and word list the pipeline uses. Change things here, not in the code."""
from __future__ import annotations

from pathlib import Path

HERE = Path(__file__).parent
DATA_DIR = HERE / "data"                    # put the zip here (newest .zip is used unless --zip is given)
OUT_DIR = HERE / "output"                   # rewritten on every run
CACHE_DIR = HERE / ".cache"                 # Ollama / punctuation-model answers, kept between runs
OVERRIDES_CSV = HERE / "manifest_overrides.csv"

SRT_PATTERN = r"_optimized(\(\d+\))?\.srt$"  # which files inside the zip are transcripts

# ------------------------------------------------------------------ what to keep
EXCLUDE_CONTENT_TYPES = {"music"}           # documents of these types are not chunked (--keep-music overrides)
DUPLICATE_CONTAINMENT = 0.80                # drop a file if >= this share of its 6-word phrases are in a bigger file
DUPLICATE_SAME_LENGTH_OVERLAP = 0.30        # ...or if it shares >= this AND has the same duration (+-2%)
# Path pieces that mark a worse copy when two files are duplicates (kept copy = fewest of these)
COPY_MARKERS = [r"(^|/)temp\b", r" \d+(/|$)", r"\(\d+\)", r"copy"]

# ------------------------------------------------------------------ timing
MIN_CUE_S = 0.5                             # zero-length cues get this length

# ------------------------------------------------------------------ text cleaning
REMOVE_DISFLUENCIES = True                  # drop "uh", "um", "hmm", "erm"
DISFLUENCIES = {"uh", "um", "hmm", "erm", "uhm", "mm", "mhm", "ah"}
REPEAT_WORD_MIN = 3                         # "no no no" (>=3 same word) -> "no"; "very very" is kept
LOOP_LOOKBACK = 3                           # a cue equal to one of the last N kept cues...
LOOP_WINDOW_S = 30.0                        # ...within this many seconds is a hallucination loop -> dropped
LOOP_VIDEO_MAX = 5                          # a line of >=3 words repeated more than this in one video: keep first only
# Lines Whisper invents on silence / music (whole cue is dropped when it matches)
HALLUCINATION_PATTERNS = [
    r"©", r"\btranscript(ion)? by\b", r"\bsubtitles? by\b", r"\bcaptions? by\b", r"amara\.org",
    r"thanks? (you )?for watching", r"please subscribe", r"\blike and subscribe\b", r"^\W*$",
]
# Recording / camera set-up talk; only removed in the first/last EDGE_S seconds and only in short cues
SETUP_PATTERNS = [
    r"\brecord(ing)?\b", r"\bfilm(ing)?\b", r"\bcamera\b", r"\bmic(rophone)?\b", r"can you hear me",
    r"\bprocessing\b", r"\bare we (ready|good|live)\b", r"\bstop sharing\b", r"\bshare (my|the) screen\b",
    r"\bunmute\b", r"\bmuted\b",
]
SETUP_EDGE_S = 90.0
SETUP_MAX_WORDS = 12
# A sentence made only of these words is "filler": kept in `text`, left out of `embed_text`
FILLER_WORDS = set("""okay ok yes yeah yep yup no nope thank thanks you very much mhm uh um hmm right so alright all
good great wow oh sure fine cool nice bye hi hello well and the of course exactly really true""".split())

# ------------------------------------------------------------------ language
CYRILLIC_RU_SHARE = 0.5                     # share of letters in Cyrillic: > this -> "ru", > 0 -> "mixed"

# ------------------------------------------------------------------ tiny clips (e.g. UkraineVisit_Jan20)
MERGE_MIN_CLIPS = 3                         # a folder with >= this many files...
MERGE_MEDIAN_S = 40.0                       # ...whose median length is below this is merged into one document
CLIP_MIN_WORDS = 10                         # before merging, drop clips with fewer words...
CLIP_MAX_WPM = 300                          # ...or impossible speech rates (broken transcription)
CLIP_GAP_S = 2.0                            # time gap inserted between merged clips

# ------------------------------------------------------------------ punctuation
PUNCT_BACKEND = "rules"                     # rules | ollama | model (deepmultilingualpunctuation, if installed)
OLLAMA_URL = "http://localhost:11434"
OLLAMA_MODEL = "gemma2:2b"                  # a 14b-20b model punctuates much better (e.g. qwen3:14b, gpt-oss:20b)
PUNCT_WINDOW_WORDS = 150                    # words sent per request
# A cue ending in one of these words continues into the next cue (no sentence break)
DANGLING = set("""a an the and but or nor so because cause that which who whom whose to of in on at for from with
by about as into than then if when while where my your his her our their its this these those is are was were be
been am i we you they he she it very more most some any no not just also like um uh""".split())
# A cue starting with one of these words continues the previous cue's sentence
CONTINUATION = set("""that which who whom whose where to of for with from in on at by as than or nor plus
whether while until unless although though including except about into""".split())
JOIN_SHORT_WORDS = 4                        # a sentence of fewer words joins the next cue (unless it is filler)
# Always capitalised (besides places/orgs/speaker names, which are added automatically)
ALWAYS_CAP = set("""ukraine ukrainian ukrainians russian russians romanian romanians moldovan moldovans american
americans english european europeans indian israeli soviet christmas easter god monday tuesday wednesday thursday
friday saturday sunday january february march april june july august september october november december
facebook instagram zoom google youtube telegram viber whatsapp tiktok""".split())
Q_WORDS = {"what", "how", "why", "when", "where", "who", "whom", "which", "whose"}
AUX_WORDS = set("""do does did is are was were can could would will should shall may might have has had am
don't doesn't didn't isn't aren't wasn't weren't can't couldn't won't wouldn't shouldn't haven't hasn't""".split())
SUBJECT_WORDS = set("you we they he she it i there that this your the a an any anyone anybody someone".split())
MAX_SENTENCE_WORDS = 60                     # longer sentences are split before chunking

# ------------------------------------------------------------------ chunking
CHUNK_TARGET_WORDS = 120                    # close a chunk once it reaches this
CHUNK_MAX_WORDS = 180                       # never go over this
CHUNK_MIN_WORDS = 40                        # a shorter tail is merged into the previous chunk
CHUNK_OVERLAP_MAX_WORDS = 40                # repeat the last sentence in the next chunk if it is this short
CHUNK_GAP_BREAK_S = 30.0                    # silence longer than this always starts a new chunk
PREV_QUESTION_WINDOW_S = 180.0              # "prev_question" = last question asked within this many seconds

# ------------------------------------------------------------------ metadata from folder / file names
TYPO_FIXES = {
    "surivor": "survivor", "resliance": "resilience", "ukraniain": "ukrainian", "bohmeian": "bohemian",
    "raphsody": "rhapsody", "refugied": "refugee",
}
# (regex on lower-cased "folder/file", value) - first match wins
CONTENT_TYPE_RULES = [
    (r"jodha_srawan|trolls|letitbe|prelude", "music"),
    (r"ukrainevisit|ukraine_v1", "field_clips"),
    (r"board", "meeting"),
    (r"oleksii", "english_session"),
    (r"heating|appeal", "appeal"),
    (r"update|overview|ponderosa|donation", "partner_update"),
    (r"bus_crash", "news"),
    (r"website|codru", "promo"),
    (r"mom|thriver|surviv|volunteer|interview|safehouse|student", "interview"),
]
ROLE_RULES = [
    (r"\bmom\b|_mom\b|mom_", "Mom"), (r"thriver", "Thriver"), (r"surviv", "Survivor"),
    (r"volunteer", "Volunteer"), (r"student", "Student"), (r"oleksii", "English teacher"),
    (r"board", "Board"), (r"irina", "Partner"), (r"jodha", "Partner"), (r"codru", "Partner"),
]
INTERVIEW_TYPES = {"interview"}
NON_NAME_TOKENS = set("""full usa with view family engineer art therapy swag dj mom thriver survivor volunteer
student update oct nov safehouse realamerican resilience overview ponderosa website""".split())

# ------------------------------------------------------------------ entities (alias -> canonical, case-insensitive)
PLACES = {
    "moldova": "Moldova", "chisinau": "Chisinau", "chișinău": "Chisinau", "kishinev": "Chisinau",
    "kishinyov": "Chisinau", "ukraine": "Ukraine", "kyiv": "Kyiv", "kiev": "Kyiv", "odesa": "Odesa",
    "odessa": "Odesa", "kharkiv": "Kharkiv", "kharkov": "Kharkiv", "mariupol": "Mariupol", "kherson": "Kherson",
    "mykolaiv": "Mykolaiv", "nikolaev": "Mykolaiv", "zaporizhzhia": "Zaporizhzhia", "zaporozhye": "Zaporizhzhia",
    "dnipro": "Dnipro", "lviv": "Lviv", "bucha": "Bucha", "irpin": "Irpin", "donetsk": "Donetsk",
    "luhansk": "Luhansk", "crimea": "Crimea", "transnistria": "Transnistria", "romania": "Romania",
    "bucharest": "Bucharest", "poland": "Poland", "germany": "Germany", "russia": "Russia", "usa": "USA",
    "america": "USA", "united states": "USA", "europe": "Europe", "india": "India", "israel": "Israel",
    "mykolayiv": "Mykolaiv", "china": "China", "africa": "Africa", "turkey": "Turkey", "cameroon": "Cameroon",
    "california": "USA", "canada": "Canada", "france": "France", "italy": "Italy", "spain": "Spain",
    "balti": "Balti", "bălți": "Balti", "palanca": "Palanca", "izmail": "Izmail", "vinnytsia": "Vinnytsia",
}
ORGS = {
    "moldova for peace": "Moldova for Peace", "mfp": "Moldova for Peace", "hfunds": "HFunds",
    "h funds": "HFunds", "humanity funds": "HFunds", "tomorrow is": "Tomorrow Is", "codru": "Codru Farms",
    "curtea": "Codru Farms", "red cross": "Red Cross", "unhcr": "UNHCR", "unicef": "UNICEF",
    "caritas": "Caritas", "world central kitchen": "World Central Kitchen",
}
# Capitalised words that are not people
NOT_PEOPLE = set("""I I'm I'll I've I'd OK Okay God Lord Jesus Christmas Easter English Ukrainian Ukrainians Russian
Russians Romanian Romanians Moldovan Moldovans American Americans European Indian Monday Tuesday Wednesday Thursday
Friday Saturday Sunday January February March April May June July August September October November December
Facebook Instagram Zoom Google YouTube Telegram Viber WhatsApp TikTok Mom Mother Dad Father Mama Papa Mr Mrs Ms
Dr Hi Hello Yes No So And But The Covid Soviet Union Republic Labor Patriotic San Californian Christian
Christians Orthodox Catholic Jewish Muslim Internet""".split())

# ------------------------------------------------------------------ themes (fixed list; regexes on lower-cased text)
THEME_MIN_HITS = 2
THEMES = {
    "war_and_escape": [r"\bwar\b", r"bomb", r"\bshell", r"missile", r"rocket", r"siren", r"\bescap", r"\bfled\b",
                       r"\bflee", r"occupi", r"invasion", r"\battack", r"explosion", r"shelter", r"basement"],
    "refugees_displacement": [r"refugee", r"displac", r"\bborder", r"\bmigrat", r"immigrat", r"evacuat",
                              r"\bcame to moldova", r"left (my|our) home", r"\bcrossed\b"],
    "housing": [r"\bhous", r"apartment", r"\brent\b", r"\bflat\b", r"accommodation", r"\bdorm", r"place to live",
                r"\bhostel"],
    "children_and_school": [r"\bchild", r"\bkids?\b", r"\bschool", r"\bstudent", r"\bteacher", r"kindergarten",
                            r"\bdaughter", r"\bson\b", r"\bbaby", r"\bbabies", r"\bdiaper"],
    "english_and_education": [r"\benglish\b", r"\blesson", r"\bclass(es)?\b", r"\blearn", r"\bstudy",
                              r"\buniversity", r"\bcourse", r"\bvocabulary", r"\bgrammar"],
    "mental_health": [r"psycholog", r"\btrauma", r"\bstress", r"\bdepress", r"\banxi", r"\bfear", r"\bafraid",
                      r"\btherap", r"\bemotion", r"\bpanic", r"\bcry", r"\btears"],
    "volunteering": [r"volunteer", r"\bhelp(ed|ing)? (people|refugees|others)", r"\bcenter\b", r"\bcentre\b",
                     r"\bshift"],
    "donations_and_funding": [r"donat", r"\bfund", r"\bmoney", r"\bdollars?\b", r"\beuros?\b", r"\bgrant",
                              r"\bsponsor", r"\bbudget", r"\bpay(ing|ment)?\b"],
    "humanitarian_aid": [r"\bfood\b", r"\bclothes", r"\bmedicine", r"\bsupplies", r"humanitarian", r"\bpackages?\b",
                         r"\bhygiene", r"\bgenerator", r"\bheating", r"\bblanket"],
    "work_and_jobs": [r"\bjob", r"\bwork(ing|ed)?\b", r"\bsalary", r"\bemploy", r"\bbusiness", r"\bprofession"],
    "health": [r"\bdoctor", r"\bhospital", r"\bsick", r"\bill\b", r"\billness", r"\bsurgery", r"\bdisab",
               r"\bhealth"],
    "family": [r"\bfamily", r"\bhusband", r"\bwife", r"\bmother", r"\bfather", r"\bparents", r"\bgrandm",
               r"\bgrandf", r"\bsister", r"\bbrother"],
    "hope_and_future": [r"\bhope", r"\bfuture", r"\bdream", r"\bplan(s|ning)?\b", r"\bgo back\b", r"\breturn home",
                        r"\bpeace\b", r"\bvictory"],
    "arts_and_community": [r"\bart\b", r"\bpaint", r"\bmusic", r"\bsing", r"\bdance", r"\bconcert", r"\bevent",
                           r"\bcommunity", r"\bfestival", r"\bdj\b"],
}

# ------------------------------------------------------------------ optional LLM enrichment (--llm-enrich)
LLM_ENRICH_MODEL = "gemma2:2b"              # use a stronger model if you have one; output is validated
LLM_HYPOTHETICAL_QUESTIONS = 3
