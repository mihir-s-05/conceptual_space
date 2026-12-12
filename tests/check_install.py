"""Run from outside the checkout after installing the wheel."""
from cspace.agents.campaign import DEFAULT_BOX
from cspace.agents.protocol import RULES
from cspace.box import load_space, validate_space
from cspace.data import loader, prepare
from cspace.paths import SEEDS_DIR

validate_space(load_space(DEFAULT_BOX))
assert len(load_space(RULES)) == 7
validate_space(load_space(DEFAULT_BOX.with_name("lm_state_compute_v0.json")))
for seed in ("baseline_decoder", "controls/recurrent_depth", "controls/wide_shallow", "controls/depth_weighted"):
    for filename in ("model.py", "train_config.json", "NOTES.md"):
        assert (SEEDS_DIR / seed / filename).is_file(), (seed, filename)
