from transformers import (
    GPT2LMHeadModel,
    PreTrainedTokenizerFast,
    TrainerCallback,
    set_seed,
)
from datasets import DatasetDict, load_dataset
from trl import GRPOConfig, GRPOTrainer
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
        puzzle + " " + randomize_seq_order(solution, random_seq_order)
        for puzzle, solution in zip(examples["puzzle"], examples["solution"])
    ]
    tokenized = wl_tokenizer(texts, padding="max_length", max_length=max_length)
    tokenized["labels"] = deepcopy(tokenized["input_ids"])
    for i in range(len(examples["puzzle"])):
        puzzle_len = len(examples["puzzle"][i].split())
        tokenized["labels"][i][:puzzle_len] = [-100] * puzzle_len
    tokenized["prompt"] = examples["puzzle"]
    tokenized["completion"] = examples["solution"]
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


class TestGenerationCallback(TrainerCallback):
    def on_evaluate(self, args, state, control, **kwargs):
        model = kwargs["model"]
        percent_cells_correct = []
        fully_solved = []
        order_scores = []
        model.eval()
        with torch.no_grad():
            for i, example in enumerate(dataset["test"]):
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

                if i < 5:
                    print("puzzle:", example["puzzle"])
                    print("actual:", example["solution"])
                    print("predic:", solution)
                    print(
                        f"Eval Sample {i}: Cell Acc={correct/len(actual_dict)}, Order Score={score}\n"
                    )

        metrics = {
            "eval_cell_accuracy": sum(percent_cells_correct)
            / len(percent_cells_correct),
            "eval_puzzle_accuracy": sum(fully_solved) / len(fully_solved),
            "eval_order_score": sum(order_scores) / len(order_scores),
            "epoch": state.epoch,
            "step": state.global_step,
        }
        print(metrics)


def reward_func_cellacc(prompts, completions, **kwargs):
    percent_cells_correct = []
    fully_solved = []

    for i in range(len(prompts)):
        actual = kwargs["labels"][i].tolist()
        solution = completions[i]
        actual = [i for i in actual if (i != -100 and i != vocab["<|endoftext|>"])]
        actual = wl_tokenizer.decode(actual, skip_special_tokens=True)
        assert len(actual.split()) % 3 == 0

        actual_dict = process_rollout(actual)
        solution_dict = process_rollout(
            " ".join(solution.split()[: len(actual.split())])
        )

        correct = 0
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

        percent_cells_correct.append(correct / len(actual_dict))
        fully_solved.append(int(correct == len(actual_dict)))

    rewards = [CELL_SCALE * fully_solved[i] for i in range(len(prompts))]
    return rewards


def reward_func_order(prompts, completions, **kwargs):
    rewards = []

    for i in range(len(prompts)):
        actual = kwargs["labels"][i].tolist()
        solution = completions[i]
        actual = [i for i in actual if (i != -100 and i != vocab["<|endoftext|>"])]
        actual = wl_tokenizer.decode(actual, skip_special_tokens=True)
        assert len(actual.split()) % 3 == 0

        actual_dict = process_rollout(actual)
        solution_dict = process_rollout(
            " ".join(solution.split()[: len(actual.split())])
        )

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
            if len(solution_inds) > 1:
                continue
            c += 1
            score += 1 / (1 + abs(actual_ind - solution_inds[0]))

        if c == 0:
            score = 0
        else:
            score = score / c

        rewards.append(ORDER_SCALE * score)
    return rewards


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cell_share", type=float, default=0.5
    )  # cellshare 0.9 corresponds to 0.9:0.1 solver:order weight
    parser.add_argument("--random_seq_order", type=int, default=0)  # 0 for solver order
    parser.add_argument("--seed_value", type=int, default=55)
    parser.add_argument("--num_epochs", type=int, default=6)
    parser.add_argument("--eval_size", type=int, default=512)
    parser.add_argument(
        "--model_name",
        type=str,
        default="/scratch/path/zebra/models_for_grpo/gpt2_zebra_sft_55_256d_4l_4h_0.0001lr_random1_maxsollen9",
    )
    parser.add_argument("--save_model_name", type=str, default=None)
    parser.add_argument(
        "--train_data_file",
        type=str,
        default="/scratch/path/puzzles_data/zebra_train_data_new.csv",
    )
    parser.add_argument("--run_name", type=str, default=None)
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--max_sol_len", type=int, default=9)

    args = parser.parse_args()
    random_seq_order = bool(args.random_seq_order)
    seed_value = args.seed_value
    num_epochs = args.num_epochs
    model_name = args.model_name
    save_model_name = args.save_model_name
    train_data_file = args.train_data_file
    run_name = args.run_name
    eval_size = args.eval_size
    lr = args.lr
    max_sol_len = args.max_sol_len

    CELL_SCALE = 1
    ORDER_SCALE = 1
    TARGET_CELL_SHARE = args.cell_share
    assert 0 <= TARGET_CELL_SHARE <= 1
    if save_model_name is None:
        save_model_name = model_name + f"_grpo_cellshare{TARGET_CELL_SHARE}"
    if run_name is None:
        run_name = model_name.split("/")[-1] + f"_grpo_cellshare{TARGET_CELL_SHARE}"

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

    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")
    os.environ.setdefault("LOCAL_RANK", "0")
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ["MASTER_PORT"] = str(20000 + (os.getpid() % 40000))
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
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
    wl_tokenizer.save_pretrained(model_name)

    dataset = load_dataset("csv", data_files=train_data_file)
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

    train_test_split = dataset["train"].train_test_split(
        test_size=eval_size, seed=seed_value
    )
    dataset = DatasetDict(
        {"train": train_test_split["train"], "test": train_test_split["test"]}
    )

    model.eval()
    prompts, completions, labels_for_kwargs = [], [], []
    c = 0
    with torch.no_grad():
        for example in dataset["test"]:
            input_ids = (
                example["input_ids"][: len(example["puzzle"].split())]
                .unsqueeze(0)
                .to(model.device)
            )
            attention_mask = (
                example["attention_mask"][: input_ids.shape[1]]
                .unsqueeze(0)
                .to(model.device)
            )
            generated_ids = model.generate(
                input_ids, attention_mask=attention_mask, max_length=max_length
            )
            solution = wl_tokenizer.decode(
                generated_ids[0][input_ids.shape[1] :], skip_special_tokens=True
            )

            prompts.append(example["puzzle"])
            completions.append(solution)
            labels_for_kwargs.append(example["labels"])
            if c < 5:
                print("puzzle:", example["puzzle"])
                print("actual:", example["solution"])
                print("predic:", solution)
                print()
            c += 1

    kwargs_boot = {"labels": labels_for_kwargs}
    mean_cell = float(np.mean(reward_func_cellacc(prompts, completions, **kwargs_boot)))
    mean_ord = float(np.mean(reward_func_order(prompts, completions, **kwargs_boot)))
    print("Mean Cell Accuracy:", mean_cell)
    print("Mean Order Score:", mean_ord)

    if TARGET_CELL_SHARE == 0:
        CELL_SCALE = 0
        ORDER_SCALE = 0 if mean_ord == 0 else (1 / mean_ord)
    elif TARGET_CELL_SHARE == 1:
        CELL_SCALE = 0 if mean_cell == 0 else (1 / mean_cell)
        ORDER_SCALE = 0
    else:
        TARGET_ORDER_SHARE = 1 - TARGET_CELL_SHARE
        CELL_SCALE = 0 if mean_cell == 0 else (TARGET_CELL_SHARE / mean_cell)
        ORDER_SCALE = 0 if mean_ord == 0 else (TARGET_ORDER_SHARE / mean_ord)
    print(
        f"Bootstrapped reward scales: CELL_SCALE={CELL_SCALE}, ORDER_SCALE={ORDER_SCALE}"
    )

    training_args = GRPOConfig(
        output_dir=f"/scratch/path/zebra/results_{run_name}",
        num_train_epochs=num_epochs,
        per_device_train_batch_size=128,
        per_device_eval_batch_size=128,
        eval_strategy="steps",
        save_strategy="steps",
        save_total_limit=1,
        report_to="none",
        run_name=run_name,
        seed=seed_value,
        max_completion_length=max_sol_len * 3,
        max_prompt_length=max_puzzle_len,
        use_vllm=True,
        vllm_mode="colocate",
        num_generations=8,
        loss_type="dr_grpo",
        logging_steps=500,
        learning_rate=lr,
        weight_decay=0.01,
        beta=0.01,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
    )

    trainer = GRPOTrainer(
        model=model,
        reward_funcs=[reward_func_cellacc, reward_func_order],
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["test"],
        callbacks=[TestGenerationCallback()],
    )

    model.train()
    trainer.train()

    trainer.save_model(save_model_name)
    torch.save(model.state_dict(), save_model_name + ".pt")

    model.eval()
    with torch.no_grad():
        for example in dataset["test"]:
            input_ids = (
                example["input_ids"][: len(example["puzzle"].split())]
                .unsqueeze(0)
                .to(model.device)
            )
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
            print("puzzle:", example["puzzle"])
            print("actual:", example["solution"])
            print(
                "predic:",
                wl_tokenizer.decode(
                    generated_ids[0][input_ids.shape[1] :], skip_special_tokens=True
                ),
            )
            print()
