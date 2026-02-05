from transformers import (
    GPT2LMHeadModel,
    PreTrainedTokenizerFast,
    set_seed,
)
from datasets import load_dataset
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
import torch
import os
import random
import numpy as np
from copy import deepcopy
import argparse


def randomize_seq_order(solution, random_seq_order):
    if random_seq_order == False:
        return solution
    solution = solution.split()
    triplets = [solution[i : i + 3] for i in range(0, len(solution), 3)]
    random.shuffle(triplets)
    solution = [" ".join(triplet) for triplet in triplets]
    return " ".join(solution)


def tokenize_text(examples):
    texts = [
        puzzle + " " + solution
        for puzzle, solution in zip(examples["puzzle"], examples["solution"])
    ]
    tokenized = wl_tokenizer(texts, padding="max_length", max_length=max_length)
    tokenized["labels"] = deepcopy(tokenized["input_ids"])
    for i in range(len(examples["puzzle"])):
        puzzle_len = len(examples["puzzle"][i].split())
        tokenized["labels"][i][:puzzle_len] = [-100] * puzzle_len
    return tokenized


def process_rollout(rollout):
    rollout = rollout.split()
    cell_dict = dict()
    c = 0
    while len(rollout) >= 3:
        row = rollout.pop(0)
        col = rollout.pop(0)
        val = rollout.pop(0)
        if "<|endoftext|>" in (row, col, val):
            break
        if (row, col) not in cell_dict:
            cell_dict[(row, col)] = {"values": [], "indexes": []}
        cell_dict[(row, col)]["values"].append(val)
        cell_dict[(row, col)]["indexes"].append(c)
        c += 1
    return cell_dict


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed_value", type=int, default=55)
    parser.add_argument(
        "--model_name",
        type=str,
        default="/scratch/gpfs/SJLESLIE/prakhar/zebra/models_for_grpo/gpt2_zebra_sft_55_256d_4l_4h_0.0001lr_random1_maxsollen9",
    )
    parser.add_argument(
        "--test_data_file",
        type=str,
        default="/scratch/gpfs/SJLESLIE/prakhar/puzzles_data/zebra_test_data_new.csv",
    )
    parser.add_argument("--max_sol_len", type=int, default=9)

    args = parser.parse_args()
    seed_value = args.seed_value
    model_name = args.model_name
    test_data_file = args.test_data_file
    max_sol_len = args.max_sol_len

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

    os.environ["WANDB_DISABLED"] = "true"

    random.seed(seed_value)
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed_value)
        torch.cuda.manual_seed_all(seed_value)
    set_seed(seed_value)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    model = GPT2LMHeadModel.from_pretrained(model_name)

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    model.to(device)

    tokenizer_instance = Tokenizer(WordLevel(vocab, unk_token="<|endoftext|>"))
    tokenizer_instance.pre_tokenizer = Whitespace()
    wl_tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer_instance,
        bos_token="<|endoftext|>",
        eos_token="<|endoftext|>",
        pad_token="<|endoftext|>",
    )

    dataset = load_dataset("csv", data_files=test_data_file)
    dataset = dataset.map(tokenize_text, batched=True)
    dataset.set_format(
        "torch",
        columns=["input_ids", "labels", "attention_mask"],
        output_all_columns=True,
    )
    dataset = dataset.shuffle(seed=seed_value)
    dataset = dataset.filter(
        lambda example: len(example["solution"].split()) // 3 <= max_sol_len
    )

    for i in range(1):
        example = dataset["train"][i]
        print("Example Puzzle:", example["puzzle"])
        print("Solver Solution:", example["solution"])
        print("Input IDs: ", example["input_ids"])
        print("Input IDs Decoded", wl_tokenizer.decode(example["input_ids"]))
        print("Labels: ", example["labels"])
        print("Attention Mask: ", example["attention_mask"])
        print("\n")
    print(dataset)

    percent_cells_correct = []
    fully_solved = []
    order_scores = []
    model.eval()
    with torch.no_grad():
        i = 0
        for example in dataset["train"]:
            input_ids = (
                example["input_ids"][: len(example["puzzle"].split())]
                .unsqueeze(0)
                .to(model.device)
            )
            assert wl_tokenizer.decode(input_ids[0]) == example["puzzle"]
            attention_mask = (
                example["attention_mask"][: input_ids.shape[1]]
                .unsqueeze(0)
                .to(model.device)
            )
            generated_ids = model.generate(
                input_ids,
                attention_mask=attention_mask,
                max_length=max_length,
            )
            actual = example["solution"]
            solution = wl_tokenizer.decode(
                generated_ids[0][input_ids.shape[1] :], skip_special_tokens=True
            )

            actual_dict = process_rollout(actual)
            solution_dict = process_rollout(solution)

            correct = 0
            score = 0
            c = 0
            for row, col in actual_dict:
                assert (
                    len(actual_dict[(row, col)]["values"]) == 1
                    and len(actual_dict[(row, col)]["indexes"]) == 1
                )
                actual_val = actual_dict[(row, col)]["values"][0]
                actual_ind = actual_dict[(row, col)]["indexes"][0]
                if (row, col) not in solution_dict:
                    continue
                solution_vals = solution_dict[(row, col)]["values"]
                solution_inds = solution_dict[(row, col)]["indexes"]
                assert len(solution_vals) == len(solution_inds)
                if len(set(solution_vals)) > 1:
                    continue
                if solution_vals[0] == actual_val:
                    correct += 1
                if len(solution_inds) == 1:
                    c += 1
                    score += 1 / (1 + abs(actual_ind - solution_inds[0]))
            if c == 0:
                score = 0
            else:
                score = score / c

            percent_cells_correct.append(correct / len(actual_dict))
            fully_solved.append(int(correct == len(actual_dict)))
            order_scores.append(score)

            print("puzzle:", example["puzzle"])
            print("actual:", example["solution"])
            print("predic:", solution)
            print(
                f"Eval Sample {i}: Cell Acc={correct/len(actual_dict)}, Order Score={score}\n",
                flush=True,
            )
            i += 1

    metrics = {
        "total_puzzles": len(fully_solved),
        "puzzles_correctly_solved": sum(fully_solved),
        "mean_cell_accuracy": sum(percent_cells_correct) / len(percent_cells_correct),
        "mean_puzzle_accuracy": sum(fully_solved) / len(fully_solved),
        "mean_order_score": sum(order_scores) / len(order_scores),
    }
    print(metrics)
