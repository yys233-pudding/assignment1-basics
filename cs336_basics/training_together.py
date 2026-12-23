
import torch

from cs336_basics.checkpointing import load_checkpoint, save_checkpoint
from cs336_basics.cross_entropy import cross_entropy
from cs336_basics.data_loading import data_loading
from cs336_basics.gradient_clipping import gradient_clipping
from cs336_basics.learning_rate_schedule import get_lr_cosine_schedule



def training_together(model, train_dataset,verify_dataset, optimizer, batch_size, context_length, num_iterations, device, max_learning_rate, min_learning_rate, warmup_iters, cosine_cycle_iters,eval_interval,eval_iters):
    filename = "checkpoint.pt"
    try:
        iteration = load_checkpoint(filename, model, optimizer)
    except FileNotFoundError:
        iteration = 0
    for i in range(iteration, num_iterations):
        dataloader = data_loading(train_dataset, batch_size, context_length, device)
        inputs, labels = dataloader
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = cross_entropy(outputs, labels)
        loss.backward()
        grad=gradient_clipping([p for p in model.parameters()], max_l2_norm=1.0)
        learning_rate_schedule = get_lr_cosine_schedule(i, max_learning_rate, min_learning_rate, warmup_iters, cosine_cycle_iters)
        for param_group in optimizer.param_groups:
            param_group['lr'] = learning_rate_schedule
        optimizer.step()
        if (i + 1) % 100 == 0:
            save_checkpoint(model, optimizer, i+1, f"checkpoint.pt")
        if (i + 1) % 10 == 0:
            print(f"Iteration {i + 1}/{num_iterations}, Loss: {loss.item():.4f}, Learning Rate: {learning_rate_schedule:.6f},gradient clipping: {grad:.4f}")
        with torch.no_grad():
            if (i + 1) % eval_interval == 0:
                model.eval()
                total_eval_loss = 0.0
                for j in range(eval_iters):
                    dataloader = data_loading(verify_dataset, batch_size, context_length, device)
                    inputs, labels = dataloader
                    outputs = model(inputs)
                    loss = cross_entropy(outputs, labels)
                    total_eval_loss += loss.item()
                avg_eval_loss = total_eval_loss / eval_iters
                print(f"Evaluation Loss after {i + 1} iterations: {avg_eval_loss:.4f}")
                model.train()
    save_checkpoint(model, optimizer, num_iterations, f"checkpoint.pt")