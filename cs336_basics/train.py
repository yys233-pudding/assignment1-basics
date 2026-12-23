import argparse
import wandb
import numpy as np
import torch

from cs336_basics.AdamW import AdamW
from cs336_basics.training_together import training_together
from cs336_basics.transformer_lm import transformer_lm

def main():
    project = "cs336_basics_assignment1"  
    name = "transformer_lm_training"
    argparser = argparse.ArgumentParser()
    argparser.add_argument("--batch_size", type=int, required=False, default=32, help="Batch size for training.")
    argparser.add_argument("--context_length", type=int, required=False, default=256, help="Context length for training.")
    argparser.add_argument("--num_iterations", type=int, required=False, default=10000, help="Number of training iterations.")
    argparser.add_argument("--device", type=str, required=False, default="cpu", help="Device to use for training (e.g., 'cpu' or 'cuda').")
    argparser.add_argument("--max_learning_rate", type=float, required=True, help="Maximum learning rate for the cosine schedule.")
    argparser.add_argument("--min_learning_rate", type=float, required=True, help="Minimum learning rate for the cosine schedule.")
    argparser.add_argument("--warmup_iters", type=int, required=True, help="Number of warmup iterations for the learning rate schedule.")
    argparser.add_argument("--cosine_cycle_iters", type=int, required=True, help="Number of iterations for one cosine cycle in the learning rate schedule.")
    argparser.add_argument("--eval_interval", type=int, required=False, default=100, help="Interval (in iterations) at which to evaluate the model on the verification dataset.")
    argparser.add_argument("--eval_iters", type=int, required=False, default=10, help="Number of evaluation iterations to perform at each evaluation interval.")
    argparser.add_argument("--vocab_size", type=int, required=True, help="Size of the vocabulary.")
    argparser.add_argument("--d_model", type=int, required=True, help="Dimension of the model.")
    argparser.add_argument("--num_layers", type=int, required=True, help="Number of transformer layers.")
    argparser.add_argument("--num_heads", type=int, required=True, help="Number of attention heads.")
    argparser.add_argument("--d_ff", type=int, required=True, help="Dimension of the feed-forward network.")
    argparser.add_argument("--theta", type=float, required=True, help="Theta value for RoPE positional encoding.")
    argparser.add_argument("--save_path", type=str, required=False, default="checkpoint.pt", help="Path to save the model checkpoint.")
    args = argparser.parse_args()
    params_dict = vars(args)
    with wandb.init(project=project, name=name, config=params_dict):
        lm= transformer_lm(args.vocab_size, args.context_length, args.d_model, args.num_layers, args.num_heads, args.d_ff, args.context_length, args.theta)
        lm.to(args.device)
        lm.train()
        training_dataset= np.memmap("train.bin", dtype=np.uint32, mode="r")
        verifying_dataset= np.memmap("verify.bin", dtype=np.uint32, mode="r")
        AdamW_optimizer = AdamW(lm.parameters(), lr=args.max_learning_rate)
        training_together(
            model=lm,
            train_dataset=training_dataset,
            verify_dataset=verifying_dataset,
            optimizer=AdamW_optimizer,
            batch_size=args.batch_size,
            context_length=args.context_length,
            num_iterations=args.num_iterations,
            device=args.device,
            max_learning_rate=args.max_learning_rate,
            min_learning_rate=args.min_learning_rate,
            warmup_iters=args.warmup_iters,
            cosine_cycle_iters=args.cosine_cycle_iters,
            eval_interval=args.eval_interval,
            eval_iters=args.eval_iters,
            save_path=args.save_path
        )
main()
    
