# Pass-through for verl-omni 197444136's recipe reward: its
# jpeg_compressibility.compute_score takes (solution_image, extra_info), but the visual reward
# manager also passes data_source and ground_truth. Same score; the extra keywords are dropped.
# Used on B200 for the 4-step baseline (2026-11-30) as well.
from verl_omni.utils.reward_score.jpeg_compressibility import compute_score as _jpeg


def compute_score(solution_image, extra_info=None, **_unused):
    return _jpeg(solution_image, extra_info)
