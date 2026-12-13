"""Exploratory seed-return diagnostic for the first frozen blind rating sheet."""

import csv
import sys

from cspace.agents import formalization, replay
from cspace.paths import ROOT
from experiments.formalization_review import load, read_ratings

# These categories were defined after seeing the blinded cases. They refer
# to the corresponding seed rule, not equivalence to the entire seed.
RESTORED = {"untie", "fixed_depth", "full_attention"}
REVISED = {"ffn_only_routing", "periodic_full_attention", "previous_block_retention"}


def classify(packets, ratings, seed, recipe):
    for case, pair in sorted(packets.items()):
        row = ratings[case]
        fam = row["family"]
        if fam not in RESTORED | REVISED or row["verdict"] != "yes":
            raise ValueError("Only valid for the first pilot and frozen Astra family codes")
        same = pair["child"] == seed and pair["child_recipe"] == recipe
        if same and fam not in RESTORED:
            raise ValueError("Normalized seed cannot be a retained departure")
        yield {
            "case": case,
            "direction": "restored" if fam in RESTORED else "revised",
            "exact_seed": int(same),
            "program_hash": replay.digest([pair["child"], pair["child_recipe"]]),
            "packet_hash": replay.digest(pair),
        }


if __name__ == "__main__":
    blind = replay.folder("formalization-20261212") / "blind"
    packets = {p.stem: load(p) for p in blind.glob("*.json")}
    ratings = read_ratings(ROOT / "docs/formalization/astra.tsv", packets)
    base = ROOT / "cspace/seeds/baseline_decoder"
    seed = formalization.clean_source((base / "model.py").read_text(encoding="utf-8"))
    rows = list(classify(packets, ratings, seed, load(base / "train_config.json")))
    if len(rows) != 48:
        raise ValueError("Unexpected pilot cases")
    writer = csv.DictWriter(sys.stdout, list(rows[0]), delimiter="\t", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
