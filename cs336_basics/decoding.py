import torch

from cs336_basics import softmax

def decoding(model, tokenizer, prompt, max_new_tokens, temperature, top_p, device):
    original_mode = model.training  # Store the original training mode
    assert temperature > 0, "Temperature must be greater than 0"
    assert 0 < top_p <= 1, "top_p must be in the range (0, 1]"
    try:
        model.eval()
        end_of_sequence_token_id = tokenizer.encode("<|endoftext|>")  # Replace with the actual end-of-sequence token ID
        if prompt != "":
            tokens = tokenizer.encode(prompt)
        else:
            tokens = [end_of_sequence_token_id[0]]  # Start with the end-of-sequence token if no prompt is provided
        input_ids = torch.tensor(tokens, dtype=torch.int64, device=device).unsqueeze(0)  # Add batch dimension
        
        with torch.no_grad():
            for _ in range(max_new_tokens):
                sliding_window=input_ids[:, -model.context_length:]  # Keep only the last context_length tokens
                logits = model(sliding_window)
                logits = logits[:, -1, :] / temperature  # Get the logits for the last token and apply temperature
                probs = softmax.softmax(logits,d=-1)  # Convert logits to probabilities

                # Apply top-p sampling
                sorted_probs, sorted_indices = torch.sort(probs, descending=True)
                cumulative_probs = torch.cumsum(sorted_probs, dim=-1) #累计求和（值等于原来的数组该索引前所有概率值之和） assert top_p > 0 and top_p <= 1, "top_p must be in the range (0, 1]"
                sorted_indices_to_remove = cumulative_probs >= top_p #找到累计概率大于top_p的位置
                sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()#把删除标记整体向右移动一位。第一次超过阈值的那个 token
                sorted_indices_to_remove[..., 0] = 0 #保证概率最大的 token 一定不会被删除

                indices_to_remove = sorted_indices[sorted_indices_to_remove] #找到真正需要删除的 token ID
                probs[0, indices_to_remove] = 0 #将原始概率中对应 token 的概率清零。
                probs /= probs.sum()  # 重新归一化
                next_token_id = torch.multinomial(probs, num_samples=1) #按照概率分布随机抽取一个 token ID。
                if next_token_id.item() == end_of_sequence_token_id[0]:
                    break  # Stop if the end-of-sequence token is generated
                input_ids = torch.cat([input_ids, next_token_id], dim=-1) #沿最后一维拼接新生成的 token。下一轮就可以使用新的输入继续预测。
        generated_tokens = input_ids[0, len(tokens):].tolist()  # Exclude the prompt tokens
        generated_text = tokenizer.decode(generated_tokens)
    finally:
        model.train(original_mode)  # Restore the original training mode
    return generated_text