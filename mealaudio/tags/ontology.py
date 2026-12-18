"""Resolve your taxonomy (a short list of AudioSet classes) against the official 527-class ontology."""
import csv
import os
from dataclasses import dataclass
from typing import Dict, List

RES = os.path.join(os.path.dirname(os.path.dirname(__file__)), "resources", "class_labels_indices.csv")


@dataclass
class ClassInfo:
    idx527: int
    mid: str
    name: str
    group: str = ""


class AudioSetOntology:
    def __init__(self, csv_path: str = RES):
        self.by_index: Dict[int, ClassInfo] = {}
        self.by_mid: Dict[str, ClassInfo] = {}
        self.by_name: Dict[str, ClassInfo] = {}
        with open(csv_path, newline="") as f:
            for r in csv.DictReader(f):
                c = ClassInfo(int(r["index"]), r["mid"], r["display_name"])
                self.by_index[c.idx527] = c
                self.by_mid[c.mid] = c
                self.by_name[c.name.lower()] = c

    def resolve(self, token: str) -> ClassInfo:
        t = token.strip().strip('"').strip("'")
        if t.startswith("/"):
            return self.by_mid[t]
        if t.isdigit():
            return self.by_index[int(t)]
        return self.by_name[t.lower()]

    def maybe_resolve(self, token: str):
        try:
            return self.resolve(token)
        except KeyError:
            return None


class Taxonomy:
    """Ordered list of target classes. Index in this list == output unit of the tag head."""

    def __init__(self, classes: List[ClassInfo]):
        self.classes = classes
        self.mid2t = {c.mid: i for i, c in enumerate(classes)}
        self.idx2t = {c.idx527: i for i, c in enumerate(classes)}
        self.name2t = {c.name.lower(): i for i, c in enumerate(classes)}

    def __len__(self):
        return len(self.classes)

    @property
    def names(self):
        return [c.name for c in self.classes]

    @classmethod
    def from_file(cls, path: str, ontology: AudioSetOntology = None):
        """Text file, one class per line:  <MID | index | exact display name> [| group]   ('#' = comment)."""
        ontology = ontology or AudioSetOntology()
        out = []
        with open(path) as f:
            for line in f:
                line = line.split("#", 1)[0].strip()
                if not line:
                    continue
                parts = [p.strip() for p in line.split("|")]
                c = ontology.resolve(parts[0])
                out.append(ClassInfo(c.idx527, c.mid, c.name, parts[1] if len(parts) > 1 else ""))
        assert len({c.mid for c in out}) == len(out), "duplicate classes in taxonomy file"
        return cls(out)

    def speech_index(self, mid: str = "/m/09x0r") -> int:
        if mid not in self.mid2t:
            raise ValueError("The taxonomy must contain 'Speech' (/m/09x0r): it gates the diarization branch.")
        return self.mid2t[mid]
