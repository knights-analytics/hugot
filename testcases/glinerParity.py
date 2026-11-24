# Prints parity cases from the reference gliner package: uv run --with gliner glinerParity.py > glinerParity.json
import json
import sys

from gliner import GLiNER

LABELS = ["person", "organization", "location", "date"]
CASES = [
    ("en", "Barack Obama was born in Honolulu, Hawaii on August 4, 1961.", LABELS, True, False),
    ("en", "Apple Inc. hired Sarah Chen as head of research in Cupertino last Tuesday.", LABELS, True, False),
    ("en", "The University of California, Berkeley is located in the San Francisco Bay Area.", LABELS, False, False),
    ("en", "Contact Maria Gonzalez at Siemens AG for the Munich office.", ["person", "company", "city"], True, True),
    ("de", "Angela Merkel besuchte am 3. Oktober 2019 die Siemens AG in München.", LABELS, True, False),
    ("de", "Herr Müller arbeitet seit Januar bei der Deutschen Bahn in Frankfurt am Main.", LABELS, True, False),
    ("es", "Pedro Sánchez se reunió con representantes de Telefónica en Madrid el lunes.", LABELS, True, False),
    ("es", "La señora Isabel García vive en Barcelona desde 2015.", LABELS, False, False),
]

model = GLiNER.from_pretrained("urchade/gliner_multi-v2.1")
out = []
for lang, text, labels, flat, multi in CASES:
    ents = model.predict_entities(text, labels, flat_ner=flat, threshold=0.3, multi_label=multi)
    out.append({"lang": lang, "text": text, "labels": labels, "threshold": 0.3, "flat_ner": flat, "multi_label": multi,
                "entities": [{k: e[k] for k in ("start", "end", "text", "label", "score")} for e in ents]})
json.dump(out, sys.stdout, ensure_ascii=False, indent=1)
