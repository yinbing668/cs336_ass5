from transformers import PreTrainedTokenizerBase
import torch
from torch import Tensor

def concat_list_of_list(fisrt, second):
    return [inp+oup for (inp, oup) in zip(fisrt, second)]

def tokenize_prompt_and_output(
        prompt_strs: list[str],
        output_strs: list[str],
        tokenizer: PreTrainedTokenizerBase,
) -> dict[str, Tensor]:
    """Tokenize the prompt and output strings, and construct a mask that is 1
    for the response tokens and 0 for other tokens (prompt or padding).

    Args:
        prompt_strs: list[str], the prompt strings.
        output_strs: list[str], the output strings.
        tokenizer: PreTrainedTokenizer, the tokenizer to use.

    Returns:
        dict[str, torch.Tensor]:
            "input_ids": torch.Tensor of shape (batch_size, max(prompt_and_output_lens) - 1):
                the tokenized prompt and output strings, with the final token sliced off.
            "labels": torch.Tensor of shape (batch_size, max(prompt_and_output_lens) - 1):
                shifted input_ids (i.e., the input_ids without the first token).
            "response_mask": torch.Tensor of shape (batch_size, max(prompt_and_output_lens) - 1):
                a mask on the response tokens in `labels`.
    """
    # print(tokenizer)
    # print("pad:",tokenizer.pad_token_type_id)
    prompt_ids = tokenizer(prompt_strs)["input_ids"]
    prompt_mask = [[0]*len(prompt_ids_) for prompt_ids_ in prompt_ids]
    
    output_toke = tokenizer(output_strs)
    output_ids = output_toke["input_ids"]
    output_mask = output_toke['attention_mask']
    
    concat_ids = concat_list_of_list(prompt_ids, output_ids)
    concat_mask = concat_list_of_list(prompt_mask, output_mask)
    
    max_length = max([len(ids) for ids in concat_ids])
    concat_mask = [mask_+[0]*(max_length-len(mask_)) for mask_ in concat_mask]
    concat_mask = torch.tensor(concat_mask)
    pad_id = tokenizer.pad_token_id
    concat_ids = [ids_+[pad_id]*(max_length-len(ids_)) for ids_ in concat_ids]
    concat_ids=torch.tensor(concat_ids)
    # print("input_ids",concat_ids[:,:-1])
    return {"input_ids":concat_ids[:,:-1], 
            "labels":concat_ids[:,1:],
            "response_mask": concat_mask[:,1:]
            }
        
def compute_entropy(logits: torch.Tensor) -> torch.Tensor:
    logits_max,_ = torch.max(logits, dim=-1, keepdim=True)
    logits = logits-logits_max
    logits_exp = torch.exp(logits)
    prob = logits_exp/logits_exp.sum(dim=-1, keepdim=True)
    log_prob = torch.log(prob)
    entropy = -torch.sum(prob*log_prob, dim=-1)
    return entropy

def get_response_log_probs(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    return_token_entropy: bool,
) -> torch.Tensor:
    outputs = model(input_ids).logits
    if return_token_entropy:
        entropy = compute_entropy(outputs)
    # print(outputs)
    shape = outputs.shape[:2]
    outputs = torch.flatten(outputs, end_dim=1)
    outputs_max,_ = torch.max(outputs, dim=-1, keepdim=True)
    outputs = outputs-outputs_max
    log_sum = torch.log(torch.sum(outputs.exp(), dim=-1))
    logits = outputs[torch.arange(outputs.shape[0]),labels.flatten()]
    log_prob = logits-log_sum
    return {
        "log_probs":log_prob.view(shape),
        "token_entropy":entropy
    }
    
def masked_normalize(
    tensor: torch.Tensor,
    mask: torch.Tensor,
    dim: int | None = None,
    normalize_constant: float = 1.0,
) -> torch.Tensor:
    tensor = tensor*mask
    if dim!=None:
        tensor_sum = torch.sum(tensor, dim=dim)
    else:
        tensor_sum = torch.sum(tensor)
    
    # tensor_sum = tensor_sum/tensor.shape[0]
    return tensor_sum/normalize_constant
    
def sft_microbatch_train_step(
    policy_log_probs: torch.Tensor,
    response_mask: torch.Tensor,
    gradient_accumulation_steps: int,
    normalize_constant: int | None = 1.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:

    loss = -1*masked_normalize(policy_log_probs, response_mask, dim = None, normalize_constant=normalize_constant)
    loss = loss/policy_log_probs.shape[0]
    loss = loss/(gradient_accumulation_steps)
    loss.backward()
    return (loss, dict())


