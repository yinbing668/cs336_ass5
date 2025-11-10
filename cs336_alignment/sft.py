import torch, random
import gc
import torch.multiprocessing as mp


from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from sft_helper import sft_microbatch_train_step, tokenize_prompt_and_output,get_response_log_probs
from evaluate import *
model_id = "Qwen/Qwen2.5-Math-1.5B"
tokenizer = AutoTokenizer.from_pretrained(model_id)
device = torch.device("cuda")
model = AutoModelForCausalLM.from_pretrained(model_id,
    torch_dtype=torch.bfloat16,
    ).to(device)
# llm = LLM(model_id,dtype=torch.bfloat16, gpu_memory_utilization=0.2)
dataset = load_dataset("EleutherAI/hendrycks_math",'algebra')
dataset_train = dataset['train']
dataset_test = dataset['test']
val_test_split = dataset_test.train_test_split(test_size=0.5, seed=42)
validation_dataset = val_test_split['train']
test_dataset = val_test_split['test']
llm = init_vllm(model_id,"cuda", 109, 0.5)
from evaluate_ori import evaluate

epoches = 1
batch_size = 6
gradient_accumulation_steps=2
normalize_constant=1.
optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5)
for epoch in range(epoches):
    data_length = len(dataset['train'])//20
    indexes = torch.arange(data_length)
    random.shuffle(indexes)
    for (idx,ind) in enumerate(torch.arange(0, data_length, step=batch_size)):
        print(ind)
        data_batch = dataset_train[indexes[ind:ind+batch_size]]
        data_batch = tokenize_prompt_and_output(data_batch['problem'], data_batch['solution'], tokenizer)
        # print(data_batch)
        input_ids,labels=data_batch['input_ids'].to(device), data_batch['labels'].to(device)
        output = get_response_log_probs(model,input_ids,labels , True)
        loss, _ = sft_microbatch_train_step(output['log_probs'], data_batch["response_mask"].to(device), gradient_accumulation_steps, normalize_constant)
        # print(loss.item())
        if (idx + 1) % gradient_accumulation_steps == 0:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
    
    load_policy_into_vllm_instance(model, llm)
    # local_save_path = 'trained_model'
    # model.save_pretrained(local_save_path)
    # tokenizer.save_pretrained(local_save_path)

    # llm = LLM(model=local_save_path, gpu_memory_utilization=0.25, dtype=torch.bfloat16)
    train_acc = evaluate(llm, dataset_train)
    val_acc = evaluate(llm, validation_dataset)
    print(f"Epoch:{epoch}, train_acc:{train_acc:.2f}, val_acc:{val_acc:.2f}")
    del llm    
    
    gc.collect()
    torch.cuda.empty_cache()