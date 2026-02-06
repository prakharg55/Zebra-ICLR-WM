# https://github.com/kulinshah98/llm-reasoning-logic-puzzles

import pickle
import csv


def main(data_file, outfile):
    with open(data_file, "rb") as file:
        data = pickle.load(file)

    print(len(data))
    print(data[0])

    d = dict()

    with open(outfile, "w", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["puzzle", "solution"])

        ele1_solution_incomplete = 0
        min_puzzle_len = 999
        max_puzzle_len = 0
        min_solution_len = 999
        max_solution_len = 0
        min_total_len = 999
        max_total_len = 0
        duplicates = 0

        counter = 0
        for ele1, ele2, ele3 in data:
            counter += 1
            if counter % 100000 == 0:
                print(counter)

            ele2 = [list(map(str, i)) for i in ele2]
            ele3 = [list(map(str, i)) for i in ele3]

            num_houses = len(ele2[0])
            num_attributes = len(ele2) - 1

            assert (
                num_houses in range(3, 7)
                and num_attributes in range(3, 7)
                and len(ele3) == num_houses * num_attributes
            )

            puzzle = ele1[: ele1.index("ANSWER") + 1]

            clues = 0
            while ele1[0] != "ANSWER":
                clues += 1

                clue_type = ele1.pop(0)
                assert clue_type in (
                    "=",
                    "!=",
                    "immediate-left",
                    "nbr",
                    "ends",
                    "left-of",
                    "inbetween",
                )

                lhs = ele1.pop(0)
                assert lhs == "LHS"

                while ele1[0] in ("c", "n"):
                    c_n = ele1.pop(0)

                    attr_house = ele1.pop(0)
                    val = ele1.pop(0)
                    if c_n == "c":
                        assert int(attr_house) in range(num_attributes) and int(
                            val
                        ) in range(num_houses)
                    else:
                        assert int(attr_house) == 0 and int(val) in range(num_houses)

                rhs = ele1.pop(0)
                assert rhs == "RHS"

                while ele1[0] in ("c", "n"):
                    c_n = ele1.pop(0)

                    attr_house = ele1.pop(0)
                    val = ele1.pop(0)
                    if c_n == "c":
                        assert int(attr_house) in range(num_attributes) and int(
                            val
                        ) in range(num_houses)
                    else:
                        assert int(attr_house) == 0 and int(val) in range(num_houses)

                clue_end = ele1.pop(0)
                assert clue_end == "CLUE_END"

            answer = ele1.pop(0)
            assert answer == "ANSWER"

            assert ele2[0] == list(map(str, range(num_houses)))
            ele2.pop(0)

            reconstructed_solution = []
            for row, col in ele3:
                val = ele2[int(row)][int(col)]
                assert (
                    int(row) in range(num_attributes)
                    and int(col) in range(num_houses)
                    and int(val) in range(num_houses)
                )
                reconstructed_solution.extend([row, col, val])

            if len(ele1) == len(reconstructed_solution):
                assert ele1 == reconstructed_solution
            else:
                ele1_solution_incomplete += 1
                assert ele1 == reconstructed_solution[: len(ele1)]

            mapping = {
                "=": "equal",
                "!=": "notequal",
                "immediate-left": "immediateleft",
                "left-of": "leftof",
            }
            puzzle = [mapping.get(item, item) for item in puzzle]

            if len(puzzle) < min_puzzle_len:
                min_puzzle_len = len(puzzle)
            if len(puzzle) > max_puzzle_len:
                max_puzzle_len = len(puzzle)
            if len(reconstructed_solution) < min_solution_len:
                min_solution_len = len(reconstructed_solution)
            if len(reconstructed_solution) > max_solution_len:
                max_solution_len = len(reconstructed_solution)
            if len(puzzle) + len(reconstructed_solution) < min_total_len:
                min_total_len = len(puzzle) + len(reconstructed_solution)
            if len(puzzle) + len(reconstructed_solution) > max_total_len:
                max_total_len = len(puzzle) + len(reconstructed_solution)

            assert len(reconstructed_solution) % 3 == 0
            if len(reconstructed_solution) // 3 in d:
                if " ".join(puzzle) in d[len(reconstructed_solution) // 3]:
                    duplicates += 1
                    assert (
                        " ".join(reconstructed_solution)
                        == d[len(reconstructed_solution) // 3][" ".join(puzzle)]
                    )
                    continue
                else:
                    d[len(reconstructed_solution) // 3][" ".join(puzzle)] = " ".join(
                        reconstructed_solution
                    )
            else:
                d[len(reconstructed_solution) // 3] = {
                    " ".join(puzzle): " ".join(reconstructed_solution)
                }

            new_reconstructed_solution = []
            for k in range(len(reconstructed_solution)):
                if k % 3 == 0:
                    new_reconstructed_solution.append("a" + reconstructed_solution[k])
                elif k % 3 == 1:
                    new_reconstructed_solution.append("h" + reconstructed_solution[k])
                else:
                    new_reconstructed_solution.append("v" + reconstructed_solution[k])

            new_puzzle = []
            while puzzle:
                if puzzle[0] == "n":
                    n = puzzle.pop(0)
                    attr_house = puzzle.pop(0)
                    assert attr_house == "0"
                    val = puzzle.pop(0)
                    new_puzzle.extend([n, attr_house, "h" + val])
                    continue
                if puzzle[0] == "c":
                    c = puzzle.pop(0)
                    attr_house = puzzle.pop(0)
                    val = puzzle.pop(0)
                    new_puzzle.extend([c, "a" + attr_house, "v" + val])
                    continue
                new_puzzle.append(puzzle.pop(0))

            writer.writerow(
                [" ".join(new_puzzle), " ".join(new_reconstructed_solution)]
            )

        print("element 1 solution is incomplete =", ele1_solution_incomplete)
        print("min_puzzle_len =", min_puzzle_len)
        print("max_puzzle_len =", max_puzzle_len)
        print("min_solution_len =", min_solution_len)
        print("max_solution_len =", max_solution_len)
        print("min_total_len =", min_total_len)
        print("max_total_len =", max_total_len)
        print("duplicates =", duplicates)

    total = 0
    for i in sorted(list(d.keys())):
        total += len(d[i])
        max_puzzle_len = 0
        min_puzzle_len = 999
        max_soln_len = 0
        min_soln_len = 999
        for j in d[i]:
            puzzle_len = len(j.split())
            soln_len = len(d[i][j].split())
            if puzzle_len > max_puzzle_len:
                max_puzzle_len = puzzle_len
            if puzzle_len < min_puzzle_len:
                min_puzzle_len = puzzle_len
            if soln_len > max_soln_len:
                max_soln_len = soln_len
            if soln_len < min_soln_len:
                min_soln_len = soln_len
        print(
            f"{i}, {len(d[i])}, max_puzzle_len: {max_puzzle_len}, min_puzzle_len: {min_puzzle_len}, max_soln_len: {max_soln_len}, min_soln_len: {min_soln_len}"
        )

    print("total =", total)


if __name__ == "__main__":
    test_or_train = "train"
    data_file = (
        f"/scratch/path/puzzles_data/zebra-{test_or_train}-data.pkl"
    )
    outfile = f"/scratch/path/puzzles_data/zebra_{test_or_train}_data_new.csv"
    main(data_file, outfile)
