"""
Shared helpers for the CreativityBench symbolic pipeline: source loading and
de-duplication, grammar post-processing, the coherence guard, the recipient
signature taxonomy from Config.json, synonym-group lookup and build_problem.
"""

import json
import re
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONFIG_PATH = HERE / "Config.json"
DATASET_NAME = "chengq9/CreativityBench"

with open(CONFIG_PATH, encoding="utf-8") as _f:
    _CFG = json.load(_f)

FAMILY_KEYWORDS = _CFG["FAMILY_KEYWORDS"]
SAFE_SIGNATURES = set(_CFG["SAFE_SIGNATURES"])
SYNONYM_SETS = _CFG.get("SYNONYM_SETS", {})


def vocabulary_counts(synonym_sets=None, safe_signatures=None):
    """Return the size of the renaming vocabulary (slots, groups, names, safe signatures)."""
    sets = SYNONYM_SETS if synonym_sets is None else synonym_sets
    safe = SAFE_SIGNATURES if safe_signatures is None else set(safe_signatures)
    return {
        "slots": len(sets),
        "groups": sum(len(groups) for groups in sets.values()),
        "names": sum(len(g) for groups in sets.values() for g in groups),
        "qualifying_signatures": len(safe),
        "qualifying_slots": len(set(sets) & safe),
    }


def print_vocabulary_counts():
    c = vocabulary_counts()
    print(f"Vocabulary (Config.json): {c['slots']} slots, {c['groups']} groups, {c['names']} names; "
          f"{c['qualifying_signatures']} qualifying signatures, {c['qualifying_slots']} qualifying slots")
    return c

# Source de-duplication / id disambiguation

def _content_sig(ex):
    return json.dumps({"task": ex.get("task"), "environment": ex.get("environment"),
                       "items": ex.get("items")}, sort_keys=True, ensure_ascii=False)

def prepare_sources(rows):
    seen, deduped = set(), []
    for ex in rows:
        key = (ex.get("task_id"), _content_sig(ex))
        if key in seen:
            continue
        seen.add(key); deduped.append(ex)
    counts = Counter(ex.get("task_id") for ex in deduped)
    seen_n, out = Counter(), []
    for ex in deduped:
        t = ex.get("task_id")
        if counts[t] > 1:
            seen_n[t] += 1
            ex = {**ex, "task_id": f"{t}_s{seen_n[t]}"}
        out.append(ex)
    return out


# Text normalisation helpers

def normalize_name(name):
    name = str(name).lower()
    name = re.sub(r"\([^)]*\)", "", name)
    name = name.replace("_", " ")
    name = re.sub(r"\s+", " ", name).strip()
    return name


def clean_recipient_name(name):
    return re.sub(r"\s*\(recipient\)\s*", "", str(name)).strip()


# Article helpers  (a / an)

_VOWEL_RE = re.compile(r'^[aeiou]', re.IGNORECASE)

def _correct_article(article: str, following_word: str) -> str:
    want_an = bool(_VOWEL_RE.match(following_word))
    correct = 'an' if want_an else 'a'
    return correct.capitalize() if article[0].isupper() else correct


def fix_articles(text: str) -> str:
    text = re.sub(r'\bthe\s+(a|an)\b', 'the', text, flags=re.IGNORECASE)

    def _fix(m):
        article = m.group(1)
        space   = m.group(2)
        word    = m.group(3)
        return _correct_article(article, word) + space + word

    text = re.sub(r'\b(a|an|A|An)(\s+)([A-Za-z])', _fix, text)
    return text


# Duplicate-word cleaner

def fix_duplicate_words(text: str) -> str:
    KEEP_DUPES = {'very', 'so', 'no', 'not', 'more', 'most', 'too'}

    def _dedup(m):
        w = m.group(1)
        if w.lower() in KEEP_DUPES:
            return m.group(0)
        return w
    text = re.sub(r'\b(\w{2,})\s+\1\b', _dedup, text, flags=re.IGNORECASE)
    text = re.sub(r'\b(a|an|the)\s+\1\b', r'\1', text, flags=re.IGNORECASE)

    def _dedup_plural(m):
        singular = m.group(1)
        plural   = m.group(2)
        if singular.lower() in KEEP_DUPES:
            return m.group(0)
        return plural
    text = re.sub(r'\b(\w{3,})\s+(\1s|(\1)es)\b', _dedup_plural, text, flags=re.IGNORECASE)

    return text


# Prepositional-phrase / context sanity patches

_BAD_DESTINATIONS = [
    r'down\s+(?:the\s+)?(?:leaking\s+)?garden-hose[\w\s-]*fitting',
    r'into\s+(?:the\s+)?leaking[\w\s-]+',
    r'through\s+(?:the\s+)?leaking[\w\s-]+',
]

def _has_bad_destination(text: str) -> bool:
    for pat in _BAD_DESTINATIONS:
        if re.search(pat, text, re.IGNORECASE):
            return True
    return False


# Subject-verb agreement

def fix_subject_verb_agreement(text: str, names=None) -> str:
    """Make a verb agree with a plural subject ("the leaves is" -> "the leaves are").
    With ``names``, only subjects ending in a swapped-in name are changed."""
    heads = {n.lower().split()[-1] for n in (names or []) if n.split()}

    def _agree(m, r):
        head = m.group(1).split()[-1].lower()
        if head.endswith("ss") or head in _SINGULAR_S or head in {"this", "his", "its", "thus", "yes", "plus"}:
            return m.group(0)   # singular nouns such as glass, mattress, dress
        if names is not None and head not in heads:
            return m.group(0)
        return m.group(1) + r
    replacements = [
        (r'\b(\w+(?:\s+\w+)*[^s\s]\w*s)\s+has\b',  ' have'),
        (r'\b(\w+(?:\s+\w+)*[^s\s]\w*s)\s+is\b',   ' are'),
        (r'\b(\w+(?:\s+\w+)*[^s\s]\w*s)\s+was\b',  ' were'),
    ]
    for pattern, replacement in replacements:
        text = re.sub(pattern, lambda m, r=replacement: _agree(m, r), text)

    if names is None:
        text = re.sub(r'\bhave\b((?:\s+\w+){1,6})\s+but\s+is\b',
                      lambda m: 'have' + m.group(1) + ' but are', text)
        text = re.sub(r'\bhave\b((?:\s+\w+){1,6})\s+but\s+was\b',
                      lambda m: 'have' + m.group(1) + ' but were', text)

    return text


# Article / number agreement

_SINGULAR_S = {
    "bus", "gas", "lens", "iris", "virus", "focus", "bonus", "campus", "status",
    "surplus", "stylus", "cactus", "octopus", "atlas", "canvas", "bias", "series",
    "species", "crisis", "axis", "basis", "apparatus", "chassis", "corps", "means",
    "analysis", "thesis", "lens", "compass",
}

_COLLECTIVE_HEADS = {
    "stack", "pile", "set", "pair", "box", "bunch", "bundle", "couple", "series",
    "number", "lot", "group", "handful", "row", "batch", "tray", "sheet", "roll",
    "pack", "packet", "can", "jar", "cup", "bowl", "bag", "piece", "slice", "loaf",
    "bottle", "list", "stick", "block", "lump", "patch", "strip", "ball", "bar",
    "pad", "crate", "carton", "case", "container", "bin", "cluster", "load", "pinch",
    "spoonful", "scoop", "sleeve", "wad", "coil", "length",
}

_NP_BOUNDARY = (
    r"(?=\s+(?:that|which|who|keeps?|keep|stays?|sits?|slides?|rolls?|spills?|"
    r"is|are|was|were|on|in|to|so|and|but|near|toward|towards|over|under|from|"
    r"with|onto|into|across|because|while|when|until|before|after)\b"
    r"|[.,;:!?)]|$)"
)

def _is_plural_noun(word: str) -> bool:
    w = word.lower().strip(".,;:!?)\u2014-")
    if len(w) < 4 or not w.endswith("s") or w.endswith("ss"):
        return False
    return w not in _SINGULAR_S

def fix_article_number_agreement(text: str, names=None) -> str:
    """Drop "a"/"an" before a plural noun phrase ("a dry leaves" -> "dry leaves")."""
    quant_skip = {"few", "dozen", "couple", "handful"}
    heads = {n.lower().split()[-1] for n in (names or []) if n.split()}

    def _fix(m):
        article = m.group(1)
        phrase  = m.group(2)
        words   = phrase.split()
        lowered = [w.lower() for w in words]
        if "of" in lowered or any(w in _COLLECTIVE_HEADS for w in lowered):
            return m.group(0)
        if lowered[0] in quant_skip:
            return m.group(0)
        if not _is_plural_noun(words[-1]):
            return m.group(0)
        if names is not None and lowered[-1] not in heads:
            return m.group(0)
        if article[0].isupper():
            phrase = phrase[0].upper() + phrase[1:]
        return phrase

    text = re.sub(
        r"\b([Aa]n?)\s+([A-Za-z][A-Za-z-]*(?:\s+[A-Za-z][A-Za-z-]*){0,2}?)" + _NP_BOUNDARY,
        _fix, text)
    # a swapped-in plural name directly after an indefinite article, whatever follows it
    for n in names or []:
        if n.split() and _is_plural_noun(n.split()[-1]) and n.split()[0].lower() not in quant_skip:
            text = re.sub(r"\b([Aa])n?\s+(" + re.escape(n) + r")\b",
                          lambda m: (m.group(2)[0].upper() + m.group(2)[1:]) if m.group(1) == "A" else m.group(2),
                          text)
    return text


def post_process_text(text: str, reference: str = None, names=None) -> str:
    """Clean up grammar in rewritten text; with ``reference``, only changed sentences are touched."""
    if not isinstance(text, str):
        return text
    if reference is None or not isinstance(reference, str):
        return _post_process_sentence(text, names)
    parts = re.split(r'((?<=[.!?])\s+)', text)          # sentences and their separators
    ref_sentences = set(re.split(r'(?<=[.!?])\s+', reference))
    out = []
    for i, part in enumerate(parts):
        if i % 2 == 1 or part in ref_sentences:
            out.append(part)
        else:
            out.append(_post_process_sentence(part, names))
    return "".join(out)


def _post_process_sentence(text: str, names=None) -> str:
    text = fix_duplicate_words(text)
    text = fix_articles(text)
    text = fix_article_number_agreement(text, names)
    text = fix_subject_verb_agreement(text, names)
    text = re.sub(r'  +', ' ', text)
    text = re.sub(r'([a-z][.!?])([A-Z])', r'\1 \2', text)
    return text


def post_process_example(ex: dict, reference: dict = None, names=None) -> dict:
    """Apply ``post_process_text`` to the task, environment, problem and item texts of ``ex``."""
    ref = reference or {}
    for key in ('task', 'environment', 'problem'):
        if key in ex:
            ex[key] = post_process_text(ex[key], ref.get(key), names)
    if 'items' in ex:
        ref_items = ref.get('items') or []
        for i, item in enumerate(ex['items']):
            ref_item = ref_items[i] if i < len(ref_items) else {}
            item['name'] = post_process_text(item.get('name', ''), ref_item.get('name'), names)
            item['description'] = post_process_text(item.get('description', ''), ref_item.get('description'), names)
    return ex


# Rule-based coherence guard

def is_coherent_substitution(task_after: str, new_recipient: str, original_task: str = ""):
    if _has_bad_destination(task_after):
        return False, "bad_destination_phrase"

    new_lower = new_recipient.lower()
    task_lower = task_after.lower()

    PLUMBING_SIGS = {'fitting', 'spigot'}
    if any(p in new_lower for p in PLUMBING_SIGS):
        if re.search(r'\b(pour|tip|dump|empty)\b.*\bdown\b', task_lower):
            return False, "plumbing_as_pour_destination"

    HOT_FOOD_WORDS = {'pan', 'tray', 'kettle', 'ramekin', 'baking'}
    if any(w in new_lower for w in HOT_FOOD_WORDS):
        if re.search(r'\b(measure|depth|volume|gauge|cups? of|litr|millilitr|amount of)\b', task_lower):
            return False, "hot_food_in_measurement_context"

    SOUP_WORDS = {'soup', 'broth'}
    orig_lower = original_task.lower()
    if any(w in new_lower for w in SOUP_WORDS):
        if re.search(r'\b(salad|vinaigrette|dressing)\b', orig_lower or task_lower):
            return False, "wrong_food_context"

    COLD_CONDIMENT_WORDS = {'oil-and-vinegar', 'vinegar mixture'}
    HOT_DRINK_MAKING = r'\bmaking\b.{0,40}\b(hot chocolate|cocoa|hot tea|coffee)\b'
    if any(w in new_lower for w in COLD_CONDIMENT_WORDS):
        if re.search(HOT_DRINK_MAKING, orig_lower or task_lower):
            return False, "wrong_food_context"

    return True, ''


# Deduplication

def make_dedup_key(source_task_id, new_recipient):
    return (str(source_task_id), normalize_name(new_recipient))


# Signature / kind logic

def recipient_signature(name):
    n = normalize_name(name)

    # light sources
    if re.search(r"\blamp(?:\s+head)?\s*$", n) and not re.search(
            r"\b(hinge|switch|base|bolt|screw|peg|leaf|tab|cover)\b", n):
        return "light_source"

    # manual freezes
    if re.search(r"\btowel\s+(?:rack|bar|rail|holder|ring)\b", n):
        return "unknown"
    if re.search(r"\b(?:glove|gloves|tissue|tissues|towel|napkin|cloth|rag)\s+(?:box|boxes|dispenser)\b", n):
        return "unknown"
    if re.search(r"\bbench\s+(?:test|power|instrument|vise)\b", n) or "optical bench" in n:
        return "unknown"
    if re.search(r"\bvase\b", n):
        return "unknown"
    if "tile floor with crumbs" in n:
        return "unknown"

    if any(w in n for w in ["sharp-edged sheet-metal hole"]):
        return "unknown"
    if any(w in n for w in ["rolling cart", "utility cart", "supply cart", "book cart", "hand truck", "tool cart"]):
        return "cart_or_wheeled_object"
    if any(w in n for w in ["wet leaves", "grit smear", "slick patch", "smear", "puddle of water", "gunk"]):
        return "wet_debris_smear"
    if any(w in n for w in ["strap", "zip tie", "ribbon", "hair tie", "drawstring"]):
        return "strap_band_tie"
    if any(w in n for w in ["rolled poster", "rolled posters", "printouts", "rolled sleeping bag"]):
        return "rolled_flexible_bundle"
    if any(w in n for w in ["bathroom door", "bedroom door", "front door", "closet door", "interior door"]):
        return "door_large"
    if any(w in n for w in ["sink", "spigot", "hose quick-connect", "garden-hose"]):
        return "sink_or_plumbing_fixture"
    if any(w in n for w in ["drainage hole", "blocked planter", "overflow slot", "drain hole"]):
        return "hole_or_drain_opening"
    if any(w in n for w in ["tomato plant stem", "seedling stem", "stem cutting"]):
        return "plant_stem"

    # tag_label_small: labels and tags only (adhesive bandages have their own signature)
    if any(w in n for w in ["call-number tag", "cardstock tag", "adhesive label", "paper label",
                             "freezer label", "address label", "name badge label", "adhesive dot"]):
        return "tag_label_small"

    # adhesive_bandage: its own signature
    if any(w in n for w in ["adhesive bandage", "bandage strip", "wound closure strip",
                             "fabric bandage", "waterproof bandage"]):
        return "adhesive_bandage"

    if any(w in n for w in ["toolbox", "tool case", "eyeglasses case", "hard drive in a box"]):
        return "toolbox_or_case"

    # printer_device: actual printers only
    if "printer" in n:
        return "printer_device"

    if "timer module" in n:
        return "unknown"
    if any(w in n for w in ["box of books", "box of canned", "top shelf", "homework sheets", "box of"]):
        return "book_or_box_stack"
    if any(w in n for w in ["adult person", "person ", "assistant"]):
        return "human_person"
    if any(w in n for w in ["boxed tea bags", "tea bags", "thick steak"]):
        return "unknown"
    if any(w in n for w in ["buffer solution", "enzyme solution"]):
        return "lab_liquid"

    # food_liquid (hot tea belongs to hot_food_or_drink)
    if any(w in n for w in ["oil-and-vinegar", "vinaigrette", "salad dressing",
                             "thin soup broth", "thin gravy", "diluted fruit juice"]):
        return "food_liquid"

    # hot_food_or_drink (a kettle is a vessel; a hot baking tray is a surface;
    # hot tea is food_liquid)
    if any(w in n for w in ["hot ramekin", "mug of hot chocolate", "hot chocolate",
                             "bowl of hot", "mug of hot soup", "hot cast-iron"]):
        return "hot_food_or_drink"

    if any(w in n for w in ["hinge leaf", "small metal hinge", "plastic hinge leaf"]):
        return "hinge_leaf"
    if any(w in n for w in ["battery cover", "battery compartment cap", "battery compartment"]):
        return "device_cover"
    if any(w in n for w in ["battery clip", "clip lead", "alligator clip"]):
        return "electrical_clip"
    if any(w in n for w in ["battery pack lead", "battery input leads", "low-voltage battery input leads"]):
        return "battery_lead"
    if any(w in n for w in ["spare batteries", "aa batteries", "hearing-aid battery", "battery"]):
        return "battery_cell"
    if any(w in n for w in ["zipper pull loop", "zipper loop"]):
        return "zipper_loop"
    if any(w in n for w in ["paper clip", "paperclip", "binder clip"]):
        return "paper_clip_like"
    if "small metal hook" in n or re.search(r"\bhook\b", n):
        return "hook_like"
    if any(w in n for w in ["planter pot", "ceramic planter", "plastic plant pot", "terracotta herb pot"]):
        return "small_pot_or_planter"
    if any(w in n for w in ["usb adapter", "xlr plug", "connector housing"]):
        return "adapter_connector"
    if any(w in n for w in ["box fan", "tabletop fan", "desk fan", "air vent"]):
        return "fan_or_air_device"
    if "wrench" in n:
        return "wrench_hand_tool"

    # kitchen_utensil: kitchen items only (wrenches, dumbbells, crocks are elsewhere)
    if any(w in n for w in ["ladle", "cutlery", "wooden spoon", "serving spoon",
                             "spatula", "kitchen tongs"]) and not re.search(
            r"\b(crock|caddy|rest|holder|rack|tray|stack)\b", n):
        return "kitchen_utensil"

    if any(w in n for w in ["pillow", "wrist rest", "folded blanket", "hoodies"]):
        return "pillow_or_soft_pad"

    # ruler_straightedge ("spacing marks" is not an object)
    if any(w in n for w in ["row marker", "ruler", "straightedge", "depth gauge"]):
        return "ruler_straightedge"

    if any(w in n for w in ["paver", "stone slab"]):
        return "stone_or_paver"

    # stone_or_paver ("moss on a stone" is organic matter, not stone)
    if any(w in n for w in ["paperweight"]):
        return "stone_or_paver"

    if any(w in n for w in ["grass clippings", "dry leaves", "pine needles", "twigs", "seed pods", "yard debris", "leaf litter"]):
        return "yard_debris"
    if any(w in n for w in ["threaded rod", "machine screw", "bolt", "threaded machine screw"]):
        return "threaded_rod_fastener"
    if any(w in n for w in ["wooden dowel", "smooth wooden dowel", "plastic dowel", "wooden skewer"]):
        return "rod_dowel"
    if any(w in n for w in ["steel rod", "metal rod", "sign rod", "metal shaft", "guide rod", "glass rod"]):
        return "straight_metal_rod"

    # straight_metal_rod ("bare copper wire" is flexible, "metal tweezers" is a two-arm tool)
    if any(w in n for w in ["metal knitting needle", "aluminum rod", "stainless steel pin shaft"]):
        return "straight_metal_rod"

    if any(w in n for w in ["plastic tube", "rain gauge tube", "drain tube", "micro tubing", "straw-sized"]):
        return "plastic_tube"
    if any(w in n for w in ["glass tube", "test tube", "laboratory tube", "capillary tube", "sample tube", "vial"]):
        return "glass_lab_tube"
    if any(w in n for w in ["sewing pin", "metal pin", "jumper pin", "peg/stem", "broken peg"]):
        return "small_pin"
    if any(w in n for w in ["rotary selector shaft", "control spindle", "adjustment spindle", "valve shaft"]):
        return "rotary_shaft_spindle"
    if any(w in n for w in ["flap", "access door", "enclosure door", "hinged panel"]):
        return "small_hinged_flap"
    if any(w in n for w in ["sticker residue", "label sticker residue", "adhesive residue", "shipping-label sticker residue"]):
        return "unknown"
    if any(w in n for w in ["stack", "stacks", "sheets", "documents", "forms", "contracts", "receipts"]):
        return "paper_stack"
    if any(w in n for w in ["small paper note", "sticky note", "handwritten note", "memo slip", "folded paper note"]):
        return "paper_note_label"
    if any(w in n for w in ["sheet of paper", "worksheet", "cardstock sheet", "paper sheet", "parchment paper sheet"]):
        return "single_paper_sheet"

    # cardboard_panel ("cork sheet" is compressible, not rigid cardboard)
    if any(w in n for w in ["cardboard", "poster board", "plywood panel", "flat board", "signboard",
                             "foam-core board", "mat board", "chipboard", "backing board"]):
        return "cardboard_panel"

    if any(w in n for w in ["notebook cover", "cardstock-and-board notebook cover"]):
        return "unknown"
    if re.search(r"\bcaps?\b", n):
        return "small_cap"
    if re.search(r"\blids?\b", n):
        return "container_lid"
    if any(w in n for w in ["jar", "cup", "bowl"]):
        return "small_vessel"
    if any(w in n for w in ["storage bin", "plastic container", "container"]):
        return "storage_container"

    # bottle_container: requires a specific form, not a bare "bottle"
    if re.search(r"\b(water bottle|sports bottle|squeeze bottle|steel bottle|flip-top bottle|"
                 r"wide-mouth bottle|reusable bottle|plastic bottle|glass bottle)\b", n):
        return "bottle_container"
    if any(w in n for w in ["portable water jug", "jerry can", "water jug",
                             "5-gallon plastic bucket", "plastic bucket"]):
        return "bottle_container"

    if any(w in n for w in ["foot", "sole"]):
        return "foot_region"
    if any(w in n for w in ["calf", "knee", "shin"]):
        return "leg_region"
    if "shoulder" in n:
        return "shoulder_region"
    if re.search(r"\bskins?\b", n):
        return "body_skin"
    if any(w in n for w in ["cloth", "towel", "fabric", "shirt", "blanket", "tarp"]) or re.search(r"\b(?:rag|sock)s?\b", n):
        return "fabric_textile"
    if any(w in n for w in ["wireless keyboard", "keyboard"]):
        return "keyboard_device"
    if any(w in n for w in ["pass-through hole", "cable grommet hole", "wall cable pass-through hole"]):
        return "hole_or_drain_opening"
    if any(w in n for w in ["shoelace", "paracord", "lanyard", "rope"]):
        return "non_electrical_cord"

    # thin_wire_cable: "bare copper wire" belongs here, not to straight_metal_rod;
    # "narrow cable tie tail" is a strap_band_tie
    if any(w in n for w in ["hookup wire", "insulated hookup wire", "thin wire", "thin cord",
                             "thin cable", "wired earbud cable", "earbud cable",
                             "thin coaxial cable", "thin speaker wire"]):
        return "thin_wire_cable"

    if any(w in n for w in ["usb cord", "usb charging cable", "charging cable", "power cord",
                             "extension cord", "charger cord", "hdmi cable", "ethernet patch cable",
                             "power supply cord"]):
        return "electrical_cable"

    # granular_material ("marbles" are hard spheres, "apples" are whole fruit)
    if re.search(r"\brice\b", n) or any(w in n for w in ["peppercorn", "crumb", "grain", "beads",
                                                           "screws", "washers", "bolts", "foam beads",
                                                           "lentils", "salt crystals", "chickpeas",
                                                           "gravel pieces"]):
        return "granular_material"

    if any(w in n for w in ["clay", "dough", "putty", "soil clumps", "mashed potatoes",
                             "sugarpaste", "sculpting wax", "plumber's putty"]):
        return "soft_moldable_material"

    # soil is granular, not soft_moldable_material
    if "potting soil" in n or "soil" in n:
        return "granular_material"

    if any(w in n for w in ["phone", "smartphone"]) or re.search(r"\btablet\b", n):
        return "mobile_device"
    if "keyboard" in n:
        return "keyboard_device"
    if "sensor" in n:
        return "sensor_device"
    if any(w in n for w in ["surface", "countertop", "tabletop", "floor", "screen", "bezel", "finish"]):
        return "flat_surface"

    if any(w in n for w in [
        "paperback book", "hardcover book", "thin paperback",
        "notebook", "open notebook", "printed notes",
        "thin wooden panel", "pine board", "folded campus map",
        "one-page contract", "printed contract", "folded map",
    ]):
        return "cardboard_panel"
    if any(w in n for w in [
        "small side table", "coffee table", "side table",
        "shallow tray", "felt-lined catchall tray",
        "tray interior", "workbench", "clean cutting board",
        "conveyor belt", "checkout conveyor",
    ]):
        return "flat_surface"
    if any(w in n for w in ["library room", "campus clinic", "grocery store aisle", "aisle"]):
        return "flat_surface"
    if any(w in n for w in ["adult hand", "forearm"]) or re.search(
            r'\bhand\b(?![\s-]+(?:truck|trowel|soap|tool|tools|fork|scoop|dryer|crank|sanitizer|saw|cart))', n):
        return "shoulder_region"
    if re.search(r"\brings?\b", n) or any(w in n for w in ["key ring", "small key", "keys", "coins",
                                                             "guitar picks", "guitar pick"]):
        return "paper_clip_like"
    if any(w in n for w in ["beaker", "glass beaker", "small glass ornament", "ornament"]):
        return "small_vessel"
    if any(w in n for w in ["earbuds", "earbud", "resistance-band clips"]):
        return "adapter_connector"
    if any(w in n for w in ["portable water jug", "jerry can", "water jug",
                             "5-gallon plastic bucket", "plastic bucket"]):
        return "bottle_container"
    if any(w in n for w in [
        "garlic cloves", "garlic", "chickpeas", "table salt", "salt",
        "fresh raspberries", "raspberries", "pancakes",
        "wrinkled sandwich rolls", "sandwich bread", "soft sandwich",
        "chopped vegetables", "vegetables", "damp potting soil", "potting soil",
    ]):
        return "granular_material"
    if any(w in n for w in ["audio interface", "audio preamp", "preamp board", "guitar effects unit"]):
        return "audio_device"
    if any(w in n for w in [
        "wi-fi router", "wifi router", "router",
        "small electronics", "multi-position selector switch", "selector switch",
        "rotary selector knob", "small charger", "charger", "centrifuge",
    ]):
        return "unknown"
    if any(w in n for w in ["dumbbell", "barbell"]) and not re.search(r"\b(rack|stand|tree|holder)\b", n):
        return "gym_weight"
    if any(w in n for w in ["paintbrush", "paintbrushes", "craft brush", "craft brushes", "brushes"]):
        return "paint_brush"
    if any(w in n for w in ["dry-erase marker", "dry-erase markers", "dry-erase"]):
        return "writing_implement"
    if any(w in n for w in ["heavy coat", "coat"]):
        return "fabric_textile"
    if any(w in n for w in ["cable bundle", "cable grommet", "pass-through hole", "grommet hole"]):
        return "electrical_cable"
    if any(w in n for w in ["small hinged plastic cover", "hinged plastic cover",
                             "compact latch release tab", "latch release"]):
        return "device_cover"
    if any(w in n for w in ["wire shelf", "shelf leg", "practice stand",
                             "wall display case", "display case"]):
        return "flat_surface"
    if any(w in n for w in ["heavy cabinet", "cabinet", " table"]):
        return "door_large"
    if any(w in n for w in ["tuning peg", "violin tuning", "tuning pin"]):
        return "rotary_shaft_spindle"
    if any(w in n for w in ["fan rotor", "fan lead", "small fan"]):
        return "fan_or_air_device"

    # a "hot baking tray" is a surface (flat_surface), not hot_food_or_drink
    if any(w in n for w in ["hot baking tray", "baking tray"]):
        return "flat_surface"

    if any(w in n for w in ["microcentrifuge tube", "microcentrifuge"]):
        return "glass_lab_tube"
    if any(w in n for w in ["paper packet", "salad dressing packet", "packet"]):
        return "paper_note_label"
    if "notebook cover" in n or "cardstock-and-board" in n:
        return "cardboard_panel"
    if any(w in n for w in ["zipper pull", "zipper pulls", "backpack zipper"]):
        return "zipper_loop"
    if any(w in n for w in ["drain basin", "pass-through hole", "grommet hole", "cable grommet"]):
        return "hole_or_drain_opening"
    if any(w in n for w in ["chicken tray", "raw chicken"]):
        return "small_vessel"
    if "cardstock" in n:
        return "cardboard_panel"
    if any(w in n for w in ["cabinet door", "metal cabinet door"]):
        return "door_large"
    if any(w in n for w in ["vinaigrette", "thinset mortar slurry", "wood filler", "mortar slurry"]):
        return "food_liquid"
    if any(w in n for w in ["viewer at the doorway", "viewer", "adult seated person"]):
        return "human_person"
    if any(w in n for w in ["small flashlight", "flashlight", "cordless candle",
                             "small camera", "camera"]):
        return "mobile_device"
    if n.strip() == "table":
        return "flat_surface"

    # granular_material
    if any(w in n for w in ["dried bread", "snack bags", "small bundle of snack"]):
        return "granular_material"

    if any(w in n for w in ["ceramic mug", "mug"]):
        return "small_vessel"
    if any(w in n for w in ["sealing wax", "rolled fondant", "fondant"]):
        return "soft_moldable_material"
    if any(w in n for w in ["tv remote", "remote control"]):
        return "tv_remote"
    if any(w in n for w in [
        "closed laptop", "laptop",
        "metal laptop docking station", "docking station",
        "small electronic control board", "control board",
        "small boxed instrument",
    ]):
        return "unknown"
    if "multimeter" in n:
        return "unknown"
    if any(w in n for w in ["phillips screwdriver", "screwdriver"]):
        return "screwdriver_driver"
    if (re.search(r"\b(?:pencils?|pens?|marker pens?|crayons?|highlighters?)\b", n)
            or any(w in n for w in ["dry-erase", "sketch tool", "sketch tools",
                                    "fine-tip pencil or marker"])) \
            and not re.search(r"\b(?:case|cases|box|boxes|sharpener|sharpeners|shavings|"
                              r"holder|caddy|line|stand|rack)\b", n):
        return "writing_implement"
    if any(w in n for w in [
        "tent pole", "bamboo stake", "bamboo garden stake",
        "bamboo plant stake", "flexible irrigation line", "irrigation line",
    ]):
        return "rod_dowel"
    if any(w in n for w in ["coiled garden hose", "garden hose bundle",
                             "heavy-duty trash bag", "trash bag", "wrapping paper"]):
        return "rolled_flexible_bundle"
    if any(w in n for w in ["silicone plug", "stopper", "plug/stopper"]):
        return "small_cap"
    if any(w in n for w in ["wheelbarrow", "wheelbarrow wheel"]):
        return "cart_or_wheeled_object"

    # toolbox_or_case (a "surge protector" is an electrical device, not a case)
    if any(w in n for w in ["surge protector", "power strip"]):
        return "unknown"
    if any(w in n for w in ["tool box", "toolbox", "zippered tool pouch", "hard-shell carry case"]):
        return "toolbox_or_case"

    if any(w in n for w in ["grocery list", "one-page contract"]):
        return "single_paper_sheet"
    if any(w in n for w in ["loose soil", "small patch of loose soil",
                             "tomato seedling root ball", "root ball"]):
        return "soft_moldable_material"
    if any(w in n for w in ["fresh basil", "basil seedling", "basil", "floating leaves"]):
        return "plant_stem"
    if any(w in n for w in ["framed photo", "framed photos", "wall display"]):
        return "cardboard_panel"
    if any(w in n for w in ["ash bucket", "ash"]):
        return "storage_container"
    if "dark shelf corner" in n or "shelf corner" in n:
        return "flat_surface"
    if any(w in n for w in [
        "packaged snack bars", "snack bars", "index cards", "appointment cards",
        "registration form", "workout plan sheet", "paper napkins", "paper scraps",
        "paper envelope", "paper poster", "thin laminated reference sheet",
        "folded paper note", "grocery list",
    ]):
        return "paper_stack"
    if any(w in n for w in ["micrometer stage", "micrometer"]):
        return "ruler_straightedge"
    if "glasses" in n:
        return "eyewear"
    if any(w in n for w in ["bundle of pens", "thin pens", "marker pen",
                             "bundle of pens or markers"]):
        return "writing_implement"
    if any(w in n for w in ["tripod", "piano bench", "bench"]):
        return "door_large"
    if any(w in n for w in ["paper tray", "archive box", "small plastic storage box full of",
                             "small plastic bin full of"]):
        return "book_or_box_stack"
    if any(w in n for w in ["alcohol-based cleaning fluid", "cleaning fluid",
                             "gravel and muddy rinse water", "rinse water"]):
        return "lab_liquid"
    if any(w in n for w in [
        "clear plastic cover", "smooth plastic cover sheet", "clear plastic film strip",
        "plastic cover sheet", "clear acrylic business card holder",
    ]):
        return "single_paper_sheet"
    if any(w in n for w in ["dry tissue", "tissue"]):
        return "fabric_textile"
    if any(w in n for w in ["packing tape", "tape"]):
        return "strap_band_tie"
    if any(w in n for w in ["thin produce bag", "produce bag"]):
        return "rolled_flexible_bundle"

    # straight_metal_rod ("bare copper wire" is thin_wire_cable)
    if any(w in n for w in ["bare copper wire", "copper wire"]):
        return "thin_wire_cable"

    # "metal tweezers" has its own tool category
    if any(w in n for w in ["metal tweezers", "tweezers"]):
        return "wrench_hand_tool"   # closest functional analog (fine manipulation tool)

    if any(w in n for w in ["small steel screw", "steel screw"]):
        return "threaded_rod_fastener"
    if any(w in n for w in ["small dc cooling fan", "dc cooling fan", "small powered speaker",
                             "small portable speaker", "portable speaker"]):
        return "fan_or_air_device"
    if any(w in n for w in ["plastic storage crate", "small plastic bin", "plastic storage box"]):
        return "storage_container"
    if any(w in n for w in [
        "unused wall cable pass-through hole", "desk cable grommet hole",
        "unused slot opening", "pass-through hole", "grommet hole",
    ]):
        return "hole_or_drain_opening"
    if any(w in n for w in ["small desk tools", "desk tools", "moving kitchen tool", "kitchen tool"]):
        return "unknown"
    if any(w in n for w in ["small carved wooden figurine", "wooden figurine",
                             "painted wooden trim piece", "wooden trim"]):
        return "cardboard_panel"
    if any(w in n for w in ["portable data logger", "data logger",
                             "treadmill control circuit", "square-shaft latch", "latch mechanism"]):
        return "unknown"
    if any(w in n for w in ["dropped coin", "coin"]):
        return "paper_clip_like"
    if "shelf edge" in n:
        return "flat_surface"
    if "room lights" in n or "room light" in n:
        return "fan_or_air_device"
    if n.strip() == "dust":
        return "granular_material"
    if "my face" in n or n.strip() == "face":
        return "shoulder_region"
    if "flashlight with a lanyard loop" in n:
        return "mobile_device"
    if any(w in n for w in [
        "plastic storage crate", "small plastic bin full of", "small plastic storage box full of",
        "small plastic storage box with", "small box under a shelf", "drink tray",
    ]):
        return "storage_container"
    if any(w in n for w in ["plastic crate"]):
        return "storage_container"
    if any(w in n for w in ["spoon", "teaspoon"]):
        return "kitchen_utensil"
    if any(w in n for w in ["receipt", "loose inventory form", "loose paper corner",
                             "thin laminated", "appointment card"]):
        return "paper_stack"
    if any(w in n for w in ["project board", "cork sheet"]):
        return "cardboard_panel"
    if any(w in n for w in ["loose felt pad", "felt pad"]):
        return "soft_moldable_material"
    if any(w in n for w in [
        "sawdust", "wood shavings", "eraser shavings", "graphite dust",
        "small compacted soil clods", "bag of slow-release granular fertilizer",
        "granular fertilizer",
    ]):
        return "granular_material"
    if any(w in n for w in [
        "portable radio", "radio", "lightweight desk lamp", "desk lamp",
        "small electronic component", "portable data logger",
    ]):
        return "unknown"
    if any(w in n for w in ["thin plastic bag", "plastic bag", "resealable plastic zipper",
                             "zip-top plastic bag"]):
        return "rolled_flexible_bundle"
    if any(w in n for w in ["narrow cable tie", "cable tie tail"]):
        return "strap_band_tie"
    if any(w in n for w in ["work gloves", "gloves", "wet work gloves"]):
        return "fabric_textile"
    if any(w in n for w in ["file drawer", "library desk"]):
        return "door_large"
    if any(w in n for w in ["pipette tip", "transfer pipette", "pipette"]):
        return "plastic_tube"
    if any(w in n for w in ["metal mounting tab", "thin metal mounting tab",
                             "small metal bracket", "small repair plate", "repair plate"]):
        return "straight_metal_rod"
    if any(w in n for w in ["low tool cart", "tool cart"]):
        return "cart_or_wheeled_object"
    if any(w in n for w in ["metal paperweight", "paperweight"]):
        return "stone_or_paver"

    # book_or_box_stack (a stack of pancakes is food, not box/book)
    if any(w in n for w in ["boxed tea bags", "tea bags"]):
        return "storage_container"

    if any(w in n for w in ["bare fingertips", "fingertips"]):
        return "shoulder_region"
    if any(w in n for w in ["desk lamp push switch", "push switch"]):
        return "small_hinged_flap"
    if any(w in n for w in ["sharp torn corner", "wooden board edge groove", "board edge groove"]):
        return "flat_surface"
    if any(w in n for w in ["small bundle of charging cables", "bundle of charging cables"]):
        return "electrical_cable"
    if any(w in n for w in ["threaded hole", "m6 threaded hole"]):
        return "hole_or_drain_opening"
    if any(w in n for w in ["very hot pan", "hot pan", "hot baking"]):
        return "hot_food_or_drink"
    if any(w in n for w in ["small tray", "laboratory sample tray", "sample tray",
                             "small desk organizer", "desk organizer"]):
        return "storage_container"
    if any(w in n for w in [
        "primed canvas panel", "canvas panel", "narrow board", "a narrow board",
        "loose plastic sheet", "plastic sheet", "protective cover", "clear plastic cover",
    ]):
        return "cardboard_panel"
    if any(w in n for w in ["sheet music", "loose papers", "old papers", "loose paper",
                             "loose inventory"]):
        return "paper_stack"
    if any(w in n for w in ["laboratory forceps", "forceps"]):
        return "straight_metal_rod"
    if any(w in n for w in ["thin soup broth", "soup broth", "diluted soap-water",
                             "soap-water runoff"]):
        return "food_liquid"
    if any(w in n for w in ["metal dowel end", "dowel end", "metal house key", "house key"]):
        return "straight_metal_rod"
    if any(w in n for w in ["soap dish", "suction-mounted soap"]):
        return "small_vessel"
    if any(w in n for w in ["bread-bag tie", "bag tie", "bent metal bread"]):
        return "strap_band_tie"
    if any(w in n for w in ["bay leaf", "bay"]):
        return "tag_label_small"
    if any(w in n for w in ["hose connector collar", "connector collar"]):
        return "sink_or_plumbing_fixture"
    if any(w in n for w in ["portable generator", "generator"]):
        return "unknown"
    if any(w in n for w in ["portable plastic bin", "portable bin"]):
        return "storage_container"
    if any(w in n for w in ["small sketch tools", "sketch tools"]):
        return "writing_implement"
    if any(w in n for w in ["picture frame corner", "frame corner", "picture frame"]):
        return "cardboard_panel"
    if any(w in n for w in ["air from the vent", "air from"]):
        return "fan_or_air_device"
    if any(w in n for w in ["small sample pouch", "sample pouch", "seam split"]):
        return "rolled_flexible_bundle"
    if any(w in n for w in ["air bladder valve", "valve port", "bladder valve"]):
        return "small_cap"

    # Routing for common objects, reached only if no earlier rule matched.
    if any(w in n for w in ["shopping cart", "grocery cart", "shopping trolley", "shopping basket", "grocery basket"]):
        return "cart_or_wheeled_object"
    if "goggle" in n:
        return "eyewear"
    if "whiteboard marker" in n or "dry-erase marker" in n:
        return "writing_implement"
    if "cutting board" in n or "chopping board" in n:
        return "flat_surface"
    if "garden hose" in n:
        return "rolled_flexible_bundle"
    if "textbook" in n or "hardcover book" in n or "paperback book" in n:
        return "cardboard_panel"
    if re.search(r"\bbroom\s*$", n):
        return "broom_sweeper"
    if re.search(r"\bchairs?\s*$", n) or re.search(r"\bstool\s*$", n):
        return "seat_chair"
    if re.search(r"\bmonitor\s*$", n) or "computer screen" in n:
        return "computer_monitor"
    if "bookshelf" in n or "bookcase" in n or "book shelf" in n or "shelving unit" in n:
        return "shelving_unit"
    if "backpack" in n or "rucksack" in n or "knapsack" in n:
        return "backpack_bag"
    if "watering can" in n or "watering pail" in n:
        return "watering_can"
    if "foam roller" in n or "massage roller" in n:
        return "foam_roller"
    if "blind" in n or "window shade" in n or "roller shade" in n:
        return "window_blinds"
    if re.search(r"\bclock\b", n):
        return "wall_clock"
    if re.search(r"\brugs?\b", n) or "floor mat" in n or "bath mat" in n or "door mat" in n:
        return "rug_mat"
    if "nightstand" in n or "bedside table" in n or "end table" in n:
        return "small_side_table"
    if "music stand" in n:
        return "music_stand"
    if "metronome" in n:
        return "metronome"

    if "pencil case" in n or "pencil pouch" in n:
        return "pencil_case"
    if "ceiling light" in n or "light fixture" in n or "pendant light" in n or "chandelier" in n:
        return "light_fixture"
    if "mouse pad" in n or "mousepad" in n:
        return "flat_surface"
    if re.search(r"\bmouse\s*$", n):
        return "computer_mouse"
    if "dish soap" in n or "soap bottle" in n or "soap dispenser" in n or "spray bottle" in n:
        return "soap_bottle"
    if "dumbbell rack" in n or "weight rack" in n or "dumbbell tree" in n:
        return "storage_rack"
    if "coco coir" in n or "seed-starting pellet" in n or "seed starter" in n or "peat pellet" in n:
        return "seed_starter_pellet"
    if "sketchbook" in n or "notebook" in n or "textbook" in n:
        return "book_notebook"
    if "duffel" in n or "duffle" in n or "gym bag" in n:
        return "backpack_bag"
    if "refrigerator door" in n or "fridge door" in n:
        return "door_large"
    if "framed certificate" in n or "framed diploma" in n or "framed print" in n:
        return "cardboard_panel"
    if "wastebasket" in n or "waste bin" in n or "trash can" in n or "rubbish bin" in n:
        return "storage_container"
    if re.search(r"\bshelf\s*$", n):
        return "shelving_unit"
    if n.strip() in ("desk", "computer lab desk", "lab desk", "office desk", "writing desk"):
        return "flat_surface"
    if n.strip() == "bed":
        return "bed_furniture"
    if re.search(r"\bmirror\b", n):
        return "wall_mirror"

    if "yoga mat" in n or "exercise mat" in n:
        return "rolled_flexible_bundle"
    if re.search(r"\bbins?\s*$", n):
        return "storage_container"
    if "carpet" in n:
        return "rug_mat"
    if re.search(r"\bframed\b", n) and re.search(r"\b(art|artwork|photo|photograph|print|picture|poster|certificate|diploma|landscape)\b", n):
        return "cardboard_panel"
    if re.search(r"\bcalendar\b", n) or re.search(r"\bplanner\b", n):
        return "calendar_planner"
    if "potted plant" in n or "desk plant" in n or "houseplant" in n or "potted succulent" in n:
        return "houseplant"
    if "toothpaste tube" in n or "tube of toothpaste" in n:
        return "squeeze_tube"
    if "toilet" in n and "paper" not in n:
        return "bathroom_fixture"
    if re.search(r"\bbooks\b", n) or "reference book" in n:
        return "book_notebook"
    if re.search(r"\bcart\s*$", n):
        return "cart_or_wheeled_object"

    return "unknown"


def recipient_kind(name):
    sig = recipient_signature(name)
    SIGNATURE_TO_KIND = _CFG["SIGNATURE_TO_KIND"]
    return SIGNATURE_TO_KIND.get(sig, "unknown")


def is_compatible_recipient(old_recipient, new_recipient):
    old_sig = recipient_signature(old_recipient)
    new_sig = recipient_signature(new_recipient)
    if old_sig not in SAFE_SIGNATURES or new_sig not in SAFE_SIGNATURES:
        return False
    old_kind = recipient_kind(old_recipient)
    new_kind = recipient_kind(new_recipient)
    if old_kind == "unknown" or new_kind == "unknown":
        return False
    return old_sig == new_sig and old_kind == new_kind


def get_affordance_text(example):
    try:
        return example["golds"][0]["gold_affordance"]["affordance"]
    except Exception:
        return ""


def normalize_text(value):
    if value is None:
        return ""
    if isinstance(value, list):
        return " ".join(str(v) for v in value if v not in [None, "NA", ""])
    return str(value)


def classify_affordance(text):
    text = normalize_text(text).lower()
    scores = {}
    for family, keywords in FAMILY_KEYWORDS.items():
        score = sum(1 for kw in keywords if kw in text)
        if score > 0:
            scores[family] = score
    if not scores:
        return None
    return max(scores.items(), key=lambda x: x[1])[0]


def find_recipient_item(example):
    """Return the item tagged "(recipient)", else the first item, else None."""
    items = example.get("items", [])
    for item in items:
        if "(recipient)" in item.get("name", "").lower():
            return item
    return items[0] if items else None


def build_signature_pools(dataset_split):
    """Return {signature: list of synonym sets}; each set holds surface forms of one object."""
    return dict(SYNONYM_SETS)


_NAME_PREPOSITIONS = {"on", "in", "at", "by", "with", "near", "under", "over", "beside",
                      "behind", "against", "around", "beneath", "atop", "inside", "between",
                      "alongside", "from", "for", "of", "onto", "into", "off"}


_QUANTITY_WORDS = {"pair", "set", "stack", "pile", "roll", "bundle", "heap", "bunch", "box",
                   "bag", "sheet", "piece", "handful", "cup", "bottle", "jar", "can", "stick",
                   "ball", "spool", "coil", "length", "strip", "sheaf", "ream", "pack", "packet"}


def _head_part(norm_name):
    """Return the name up to the first preposition ("dish towel on a wall hook" -> "dish towel").
    A quantity "of" ("pair of gloves") does not count."""
    words = norm_name.split()
    for i, w in enumerate(words):
        if w in _NAME_PREPOSITIONS and not (w == "of" and i > 0 and words[i - 1] in _QUANTITY_WORDS):
            return " ".join(words[:i])
    return norm_name


def _singular(word):
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith(("ches", "shes", "sses", "xes")):
        return word[:-2]
    if word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def _singular_head(name):
    """Return the name with its last word singularised ("cardboard boxes" -> "cardboard box")."""
    words = name.split()
    return " ".join(words[:-1] + [_singular(words[-1])]) if words else name


def _same_head_noun(a, b):
    """Return True when two names end in the same noun ("fruit bowl" / "mixing bowl")."""
    wa, wb = a.split(), b.split()
    return bool(wa and wb) and _singular(wa[-1]) == _singular(wb[-1])


# Group matching: "head" matches by full name, else by head noun ("smooth wooden
# shelf" -> group of "shelf"); "full" matches by full name only.
GROUP_MATCH_MODES = ("head", "full")
GROUP_MATCH_DEFAULT = "head"


def check_group_match(group_match):
    if group_match not in GROUP_MATCH_MODES:
        raise ValueError(f"group_match must be one of {GROUP_MATCH_MODES}, got {group_match!r}")
    return group_match


def full_name_key(name):
    """Return the normalised full name used to compare against group members."""
    return _singular_head(re.sub(r"\s+", " ", normalize_name(name).replace("-", " ")).strip())


def is_full_name_member(sig, item_name, synonym_pools):
    """Return True when the full ``item_name`` is in a synonym group of ``sig``."""
    key = full_name_key(item_name)
    return any(full_name_key(x) == key for s in synonym_pools.get(sig, []) for x in s)


def find_synonym_set(sig, item_name, synonym_pools, group_match=GROUP_MATCH_DEFAULT):
    """Return the synonym set of ``sig`` that contains ``item_name``, or []."""
    check_group_match(group_match)
    key = full_name_key(item_name)
    sets = synonym_pools.get(sig, [])
    # full-name match first
    for s in sets:
        if any(full_name_key(x) == key for x in s):
            return s
    if group_match != "head":
        return []
    norm = normalize_name(item_name)
    if re.search(r"\b(?:or|and)\b|/", norm):
        return []
    # head-noun match as fallback, restricted to the object-naming part
    head = _singular_head(_head_part(norm))
    for s in sets:
        for x in s:
            nx = _singular_head(normalize_name(x))
            if not _same_head_noun(head, nx):
                continue
            if re.search(r"(?<![\w])" + re.escape(nx) + r"(?![\w])", head) or \
               re.search(r"(?<![\w])" + re.escape(head) + r"(?![\w])", nx):
                return s
    return []


def build_problem(example):
    items_text = "\n".join(
        f"- {item['name']}: {item['description']} "
        f"(Interactable: {item['interactable']})"
        for item in example.get("items", [])
    )
    return f"""
TASK:
{example.get('task', '')}

ENVIRONMENT:
{example.get('environment', '')}

AVAILABLE ITEMS:
{items_text}
""".strip()


# Source dataset loading

def load_source_examples(path=None):
    """Return CreativityBench records from a local .json/.jsonl file or from Hugging Face."""
    if path is not None:
        path = Path(path)
        text = path.read_text(encoding="utf-8")
        if path.suffix.lower() == ".jsonl":
            rows = [json.loads(l) for l in text.splitlines() if l.strip()]
        else:
            rows = json.loads(text)
            if not isinstance(rows, list):
                raise ValueError(f"{path}: expected a JSON list of records")
    else:
        from datasets import load_dataset  # optional dependency
        dataset = load_dataset(DATASET_NAME)
        split = list(dataset.keys())[0]
        rows = list(dataset[split])
    return prepare_sources(rows)
