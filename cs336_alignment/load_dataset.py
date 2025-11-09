from vllm import LLM, SamplingParams
from datasets import load_dataset
from drgrpo_grader import r1_zero_reward_fn
for subject in ['prealgebra', 'precalculus', 'geometry', 'intermediate_algebra','counting_and_probability','number_theory']:
    dataset = load_dataset("EleutherAI/hendrycks_math",subject)
