"""The objects a caption names, for `caption(verify_objects=true)`.

A verbatim port of VisionBench `caption_hallucination.py`'s matcher (SYNONYMS, NOT_OBJECTS, IRREGULAR, PATTERNS,
`mentioned`): the COCO categories CHAIR judges, which are the nouns Wave 1 CAP-3 measured SAM 3 against
(`wave1_cap3_screen.py`, `wave1_cap3_confirm.py`). Change nothing here without re-running that confirm: a noun this
does not find is reported as unchecked, never as verified. Torch-free (it is on the eager import path).
"""

from __future__ import annotations

import re

# Category -> the words and phrases that name it. Singular forms; plurals are generated.
SYNONYMS: dict[str, list[str]] = {
    "person": [
        "person",
        "people",
        "man",
        "woman",
        "boy",
        "girl",
        "child",
        "kid",
        "baby",
        "toddler",
        "lady",
        "guy",
        "gentleman",
        "adult",
        "teenager",
        "player",
        "skier",
        "surfer",
        "skateboarder",
        "snowboarder",
        "rider",
        "pedestrian",
        "worker",
        "chef",
        "cook",
        "officer",
        "policeman",
        "soldier",
        "couple",
        "family",
        "spectator",
        "batter",
        "catcher",
        "pitcher",
        "umpire",
        "athlete",
        "tourist",
        "customer",
        "vendor",
    ],
    "bicycle": ["bicycle", "bike", "cyclist"],
    "car": ["car", "sedan", "suv", "taxi", "cab", "jeep", "minivan", "van"],
    "motorcycle": ["motorcycle", "motorbike", "scooter", "moped", "dirt bike"],
    "airplane": ["airplane", "aeroplane", "plane", "jet", "aircraft", "airliner"],
    "bus": ["bus"],
    "train": ["train", "locomotive", "tram", "trolley", "subway car"],
    "truck": ["truck", "pickup truck", "lorry"],
    "boat": ["boat", "ship", "sailboat", "yacht", "canoe", "kayak", "ferry", "vessel"],
    "traffic light": ["traffic light", "traffic signal", "stoplight", "stop light"],
    "fire hydrant": ["fire hydrant", "hydrant"],
    "stop sign": ["stop sign"],
    "parking meter": ["parking meter"],
    "bench": ["bench"],
    "bird": ["bird", "pigeon", "seagull", "gull", "duck", "goose", "parrot", "crow", "sparrow", "swan", "owl", "eagle"],
    "cat": ["cat", "kitten", "kitty"],
    "dog": ["dog", "puppy", "pup"],
    "horse": ["horse", "pony", "foal"],
    "sheep": ["sheep", "lamb"],
    "cow": ["cow", "cattle", "bull", "calf", "ox"],
    "elephant": ["elephant"],
    "bear": ["bear"],
    "zebra": ["zebra"],
    "giraffe": ["giraffe"],
    "backpack": ["backpack", "rucksack"],
    "umbrella": ["umbrella", "parasol"],
    "handbag": ["handbag", "purse"],
    "tie": ["tie", "necktie"],
    "suitcase": ["suitcase", "luggage"],
    "frisbee": ["frisbee"],
    "skis": ["ski"],
    "snowboard": ["snowboard"],
    "sports ball": ["ball", "soccer ball", "football", "basketball", "baseball", "tennis ball", "volleyball"],
    "kite": ["kite"],
    "baseball bat": ["baseball bat", "bat"],
    "baseball glove": ["baseball glove", "mitt"],
    "skateboard": ["skateboard"],
    "surfboard": ["surfboard", "surf board"],
    "tennis racket": ["tennis racket", "racket", "racquet"],
    "bottle": ["bottle"],
    "wine glass": ["wine glass"],
    "cup": ["cup", "mug"],
    "fork": ["fork"],
    "knife": ["knife"],
    "spoon": ["spoon"],
    "bowl": ["bowl"],
    "banana": ["banana"],
    "apple": ["apple"],
    "sandwich": ["sandwich", "burger", "hamburger"],
    "orange": ["oranges"],  # singular "orange" is handled below: usually a colour
    "broccoli": ["broccoli"],
    "carrot": ["carrot"],
    "hot dog": ["hot dog", "hotdog"],
    "pizza": ["pizza"],
    "donut": ["donut", "doughnut"],
    "cake": ["cake", "cupcake"],
    "chair": ["chair", "stool"],
    "couch": ["couch", "sofa"],
    "potted plant": ["potted plant", "houseplant", "house plant", "flower pot", "flowerpot"],
    "bed": ["bed"],
    "dining table": ["dining table", "table"],
    "toilet": ["toilet", "toilet bowl", "toilet seat"],
    "tv": ["tv", "television"],
    "laptop": ["laptop"],
    "mouse": ["computer mouse", "mouse"],
    "remote": ["remote control", "tv remote"],
    "keyboard": ["keyboard"],
    "cell phone": ["cell phone", "cellphone", "phone", "smartphone", "mobile phone"],
    "microwave": ["microwave"],
    "oven": ["oven", "stove"],
    "toaster": ["toaster"],
    "sink": ["sink"],
    "refrigerator": ["refrigerator", "fridge"],
    "book": ["book"],
    "clock": ["clock"],
    "vase": ["vase"],
    "scissors": ["scissors"],
    "teddy bear": ["teddy bear", "teddy", "stuffed animal", "stuffed bear"],
    "hair drier": ["hair drier", "hair dryer", "blow dryer"],
    "toothbrush": ["toothbrush"],
}
# Phrases that contain a category word but do not name the object; consumed first, counted as nothing.
NOT_OBJECTS = [
    "bus stop",
    "train station",
    "train track",
    "train tracks",
    "railroad tracks",
    "baseball field",
    "baseball game",
    "baseball cap",
    "tennis court",
    "football field",
    "table cloth",
    "tablecloth",
    "dog house",
    "phone booth",
    "car park",
    "hot dog stand",
]
IRREGULAR = {
    "man": "men",
    "woman": "women",
    "child": "children",
    "person": "people",
    "knife": "knives",
    "mouse": "mice",
    "goose": "geese",
    "calf": "calves",
    "ox": "oxen",
    "foot": "feet",
    "policeman": "policemen",
    "gentleman": "gentlemen",
    "sheep": "sheep",
    "fish": "fish",
}
ORANGE_FRUIT_NEXT = {"slice", "slices", "wedge", "wedges", "peel", "peels", "fruit", "segments"}


def _forms(term: str) -> set[str]:
    *head, last = term.split()
    plurals = {last, last + "s", last + "es", IRREGULAR.get(last, last)}
    if last.endswith("y"):
        plurals.add(last[:-1] + "ies")
    return {" ".join([*head, p]) for p in plurals}


PATTERNS: list[tuple[str | None, str]] = sorted(
    [(cat, form) for cat, terms in SYNONYMS.items() for t in terms for form in _forms(t)]
    + [(None, form) for t in NOT_OBJECTS for form in _forms(t)],
    key=lambda p: -len(p[1].split()),
)


def mentioned(caption: str) -> set[str]:
    """The COCO categories a caption names. Longest phrases first, each word used once."""
    words = re.findall(r"[a-z]+", caption.lower())
    used = [False] * len(words)
    found: set[str] = set()
    for cat, form in PATTERNS:
        parts = form.split()
        n = len(parts)
        for i in range(len(words) - n + 1):
            if words[i : i + n] == parts and not any(used[i : i + n]):
                used[i : i + n] = [True] * n
                if cat:
                    found.add(cat)
    for i, w in enumerate(words):  # "an orange" the fruit, not "an orange shirt"
        if w == "orange" and not used[i]:
            nxt = words[i + 1] if i + 1 < len(words) else ""
            if nxt in ORANGE_FRUIT_NEXT or nxt == "":
                found.add("orange")
    return found
