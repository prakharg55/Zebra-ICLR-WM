from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
import torch
import os


def main(model_path, model_out_dir, n_dim=256, n_layers=4, n_heads=4, max_sol_len=9):
    model_name = model_path.split("/")[-1]

    max_puzzle_lenghts = {
        9: 91,
        12: 128,
        15: 164,
        16: 164,
        18: 193,
        20: 207,
        24: 248,
        25: 248,
        30: 292,
        36: 347,
    }
    max_puzzle_len = max_puzzle_lenghts[max_sol_len]

    vocab = {
        "0": 0,
        "a0": 1,
        "a1": 2,
        "a2": 3,
        "a3": 4,
        "a4": 5,
        "a5": 6,
        "h0": 7,
        "h1": 8,
        "h2": 9,
        "h3": 10,
        "h4": 11,
        "h5": 12,
        "v0": 13,
        "v1": 14,
        "v2": 15,
        "v3": 16,
        "v4": 17,
        "v5": 18,
        "equal": 19,
        "notequal": 20,
        "immediateleft": 21,
        "nbr": 22,
        "ends": 23,
        "leftof": 24,
        "inbetween": 25,
        "LHS": 26,
        "RHS": 27,
        "c": 28,
        "n": 29,
        "CLUE_END": 30,
        "ANSWER": 31,
        "<|endoftext|>": 32,
    }
    max_length = max_puzzle_len + max_sol_len * 3 + 1

    if not os.path.exists(model_path + ".pt"):
        model = GPT2LMHeadModel.from_pretrained(model_path)
        torch.save(model.state_dict(), model_path + ".pt")

    tokenizer_instance = Tokenizer(WordLevel(vocab, unk_token="<|endoftext|>"))
    tokenizer_instance.pre_tokenizer = Whitespace()
    wl_tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer_instance,
        bos_token="<|endoftext|>",
        eos_token="<|endoftext|>",
        pad_token="<|endoftext|>",
    )
    wl_tokenizer.save_pretrained(
        f"/scratch/gpfs/SJLESLIE/prakhar/models_for_grpo/{model_name}"
    )

    config = GPT2Config(
        vocab_size=len(vocab),
        bos_token_id=vocab["<|endoftext|>"],
        eos_token_id=vocab["<|endoftext|>"],
        pad_token_id=vocab["<|endoftext|>"],
        n_positions=max_length,
        n_embd=n_dim,
        n_layer=n_layers,
        n_head=n_heads,
    )

    model = GPT2LMHeadModel(config=config)
    model.resize_token_embeddings(len(vocab))

    ckpt_path = model_path + ".pt"
    state_dict = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(state_dict, strict=False)

    model.config.architectures = ["GPT2LMHeadModel"]
    model.eval()
    model.save_pretrained(f"{model_out_dir}/{model_name}")


if __name__ == "__main__":
    model_path = "/scratch/gpfs/SJLESLIE/prakhar/zebra/gpt2_zebra_sft_55_256d_4l_4h_0.0001lr_random1_maxsollen9"
    model_out_dir = "/scratch/gpfs/SJLESLIE/prakhar/zebra/models_for_grpo"
    main(model_path, model_out_dir)