import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from vllm import LLM, SamplingParams
from datasets import load_dataset
from drgrpo_grader import extract_boxed_answer, grade_answer_mathd, r1_zero_reward_fn

sampling_params = SamplingParams(
temperature=1.0, top_p=1.0, max_tokens=1024
)
sampling_params.stop = ["</answer>"]
sampling_params.include_stop_str_in_output = True

sampling_params

# file_path = './cs336_alignment/prompts/r1_zero.prompt'
# start,end=420,430

file_path = './cs336_alignment/prompts/my.prompt'
start,end = 260,270

# prompt_pre  = np.loadtxt(file_path)

with open(file_path, "r") as file:
    content = file.read()
    print(content)
pre1,pre2 = "\textbf{"+content[:start]+"}", content[end:]

def evaluate(llm:LLM ,dataset):
    format_reward = 0
    answer_reward = 0
    other_reward = 0
    length = len(dataset)
    for i in torch.arange(0, length, bsz):
        data_batch = dataset[i:i+bsz]
        # print(data_batch)
        prompts = [pre1+data_+pre2 for data_ in data_batch['problem']]

        outputs = llm.generate(prompts, sampling_params)
        # Print the outputs.
        for ind,output in enumerate(outputs):
            prompt = output.prompt
            generated_text = output.outputs[0].text
            solution = data_batch['solution'][ind]
            gene_answer, truth_answer = extract_boxed_answer(generated_text), extract_boxed_answer(solution)
            with open("./result/evaluate.tex", "a") as file:
                file.write("\n\n \item \n")
                # if generated_text!=None:
                file.write(prompt)
                file.write("\n\n AI gene:\n")
                file.write(generated_text)
                file.write("\n\n Original Solution: \n")
                file.write(solution)
            print(gene_answer, truth_answer)
            is_correct = grade_answer_mathd(gene_answer, truth_answer)
            print(is_correct)
            if is_correct:
                answer_reward+=1
            # print(f"Prompts: {prompts}\n, Generated text: {generated_text}")
            # reward = r1_zero_reward_fn(output.outputs[0].text, data_batch['solution'][ind], fast=True)
            # print(reward)
            # format_reward += reward['format_reward']
            # answer_reward += reward['answer_reward']
            # other_reward += reward['reward']
        print(f"Reward:{format_reward, answer_reward, other_reward}, total:{length}")
    return answer_reward/length


# def evaluate(generator, dataset):
#     format_reward = 0
#     answer_reward = 0
#     other_reward = 0
#     length = len(dataset)

#     for i in torch.arange(0, length, bsz):
#         data_batch = dataset[i:i+bsz]
#         # print(data_batch)
#         prompts = [pre1+data_+pre2 for data_ in data_batch['problem']]

#         # outputs = llm.generate(prompts, sampling_params)
#         outputs = generator(prompts, renormalize_logits=True, do_sample=True, use_cache=True)

#         # Print the outputs.
#         for ind,output in enumerate(outputs):
#             prompt = prompts[ind]
#             generated_text = output[0]["generated_text"]
#             solution = data_batch['solution'][ind]
#             gene_answer, truth_answer = extract_boxed_answer(generated_text), extract_boxed_answer(solution)
#             with open("./result/evaluate.tex", "a") as file:
#                 file.write("\n\n \item \n")
#                 # if generated_text!=None:
#                 file.write(prompt)
#                 file.write("\n\n AI gene:\n")
#                 file.write(generated_text)
#                 file.write("\n\n Original Solution: \n")
#                 file.write(solution)
#             print(gene_answer, truth_answer)
#             is_correct = grade_answer_mathd(gene_answer, truth_answer)
#             print(is_correct)
#             if is_correct:
#                 answer_reward+=1
#             # print(f"Prompts: {prompts}\n, Generated text: {generated_text}")
#             # reward = r1_zero_reward_fn(output.outputs[0].text, data_batch['solution'][ind], fast=True)
#             # print(reward)
#             # format_reward += reward['format_reward']
#             # answer_reward += reward['answer_reward']
#             # other_reward += reward['reward']
#         print(f"Reward:{format_reward, answer_reward, other_reward}, total:{length}")
#     return answer_reward/length

bsz=32

if __name__ == "__main__":
    dataset = load_dataset("EleutherAI/hendrycks_math",'algebra')
    dataset_train = dataset['train']
    model_id = "Qwen/Qwen2.5-Math-1.5B"
    # llm = LLM(model_id, dtype="bfloat16", gpu_memory_utilization=0.3)
    model_id = "Qwen/Qwen2.5-Math-1.5B"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    device = torch.device("cuda")
    model = AutoModelForCausalLM.from_pretrained(model_id,
    dtype=torch.bfloat16,
    ).to(device)
    generator = pipeline('text-generation', model=model, tokenizer=tokenizer, device=0)
    evaluate(generator ,dataset_train)
    
    