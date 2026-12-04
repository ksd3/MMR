"""State, transition, traversal order, and dynamic-programming combinations."""

from question_model import Question


DP_QUESTIONS = (
    Question(
        "dp-line-ways", "Dynamic programming", "step", "Count paths from solved smaller states",
        "Write step_ways(distance, steps). Count ordered sequences of "
        "allowed positive distinct steps that sum to the nonnegative "
        "distance. Use a bottom-up array indexed by distance. The "
        "empty sequence is one way to reach zero.",
        "step_ways(5, [1, 3]) -> 4",
        """
        assert step_ways(0, []) == 1
        assert step_ways(3, []) == 0
        assert step_ways(5, [1, 3]) == 4
        assert step_ways(6, [2, 4]) == 3
        assert step_ways(5, [2, 4]) == 0
        """,
    ),
    Question(
        "dp-grid-paths", "Dynamic programming", "combine", "Combine grid traversal with two predecessor states",
        "Write grid_path_count(blocked). Given a rectangular boolean "
        "grid, count paths from the top left to the bottom right "
        "using only right or down steps through cells marked False. "
        "An empty grid or blocked endpoint gives zero. Use row-major DP.",
        "grid_path_count([[False, False], [False, False]]) -> 2",
        """
        assert grid_path_count([]) == grid_path_count([[]]) == 0
        assert grid_path_count([[True]]) == 0
        assert grid_path_count([[False]]) == 1
        assert grid_path_count([[False, False], [False, True]]) == 0
        assert grid_path_count([[False, False, False], [False, True, False], [False, False, False]]) == 2
        """,
    ),
    Question(
        "dp-zero-one-knapsack", "Dynamic programming", "combine", "Update capacities backward when items are single-use",
        "Write knapsack(items, capacity). Each (weight, value) has "
        "positive integer weight and integer value. Each item can be "
        "chosen once. Return maximum total value within the nonnegative "
        "capacity. Use one DP row in O(len(items) × capacity) time.",
        "knapsack([(2, 5), (3, 6), (4, 7)], 5) -> 11",
        """
        assert knapsack([], 10) == 0
        assert knapsack([(2, 5)], 6) == 5
        assert knapsack([(2, 5), (3, 6), (4, 7)], 5) == 11
        assert knapsack([(2, -9), (1, 7), (1, 7)], 2) == 14
        assert knapsack([(1, 9)], 0) == 0
        """,
    ),
    Question(
        "dp-unbounded-minimum", "Dynamic programming", "combine", "Update states forward when choices can be reused",
        "Write minimum_pieces(sizes, target). Use any number of "
        "each positive integer size. Minimize the number of pieces "
        "whose sizes sum to the nonnegative target. Use one-dimensional "
        "DP. Return None if no exact sum is possible.",
        "minimum_pieces([1, 3, 4], 6) -> 2",
        """
        assert minimum_pieces([], 0) == 0
        assert minimum_pieces([], 4) is None
        assert minimum_pieces([2, 4], 5) is None
        assert minimum_pieces([1, 3, 4], 6) == 2
        assert minimum_pieces([3], 12) == 4
        """,
    ),
    Question(
        "dp-edit-distance", "Dynamic programming", "combine", "Match two prefixes using three transitions",
        "Write edit_distance(left, right). Insertion, deletion, and "
        "replacement each cost one. Matching characters cost zero. "
        "Return the minimum cost using a DP over prefixes.",
        "edit_distance('abc', 'azc') -> 1",
        """
        assert edit_distance("", "") == 0
        assert edit_distance("", "abcd") == edit_distance("abcd", "") == 4
        assert edit_distance("abc", "azc") == 1
        assert edit_distance("kitten", "sitting") == 3
        assert edit_distance("aab", "aba") == 2
        """,
    ),
    Question(
        "lis-tails", "Dynamic programming", "combine", "Keep the smallest tail for each subsequence length",
        "Write lis_length(items). Return the length of a longest "
        "strictly increasing subsequence. Maintain increasing tail "
        "values and search them in O(log n) per item. Equal values "
        "must not increase the length.",
        "lis_length([4, 2, 2, 9, 3, 5]) -> 3",
        """
        assert lis_length([]) == 0
        assert lis_length([4, 2, 2, 9, 3, 5]) == 3
        assert lis_length([1, 1, 1]) == 1
        assert lis_length([4, 3, 2, 1]) == 1
        assert lis_length([1, 3, 5, 2, 4, 6]) == 4
        """,
    ),
    Question(
        "dp-interval-splits", "Dynamic programming", "combine", "Solve shorter intervals before trying each split",
        "Write merge_cost(weights). Adjacent groups may be merged "
        "at a cost equal to their combined weight. Return the minimum "
        "cost to merge all nonnegative weights into one group. Use "
        "interval DP and prefix sums in O(n³). Zero or one group costs zero.",
        "merge_cost([4, 1, 3]) -> 12",
        """
        assert merge_cost([]) == merge_cost([9]) == 0
        assert merge_cost([4, 1, 3]) == 12
        assert merge_cost([1, 1, 1, 1]) == 8
        assert merge_cost([5, 0, 0, 5]) == 15
        assert merge_cost([5, 2, 4, 7]) == 35
        """,
    ),
    Question(
        "dp-tree-independent-set", "Dynamic programming", "combine", "Carry take and skip states back from each child",
        "Write independent_weight(graph, weights). Given an undirected "
        "tree on vertices 0 through n-1, choose vertices so no two "
        "are adjacent and maximize total weight. Use two states per "
        "vertex in a rooted DFS. The empty selection is allowed.",
        "independent_weight([[1, 2], [0], [0]], [7, 5, 4]) -> 9",
        """
        assert independent_weight([], []) == 0
        assert independent_weight([[]], [-3]) == 0
        assert independent_weight([[1, 2], [0], [0]], [7, 5, 4]) == 9
        assert independent_weight([[1], [0, 2], [1, 3], [2]], [3, 5, 4, 8]) == 13
        """,
    ),
    Question(
        "dp-mask-assignment", "Dynamic programming", "combine", "Encode chosen columns as a mask",
        "Write assign_minimum(cost). For a square n by n integer "
        "matrix, assign each row a different column and minimize "
        "the total cost. Use bitmask DP in O(n × 2**n). Return zero "
        "for an empty matrix.",
        "assign_minimum([[4, 1], [2, 7]]) -> 3",
        """
        from itertools import permutations

        assert assign_minimum([]) == 0
        for cost in ([[4, 1], [2, 7]], [[-5, 0, 8], [-4, 3, 1], [2, -9, 2]], [[6, 5, 9, 7], [3, 1, 6, 4], [5, 8, 1, 8], [0, 9, 8, 0]]):
            expected = min(sum(cost[i][col] for i, col in enumerate(choice)) for choice in permutations(range(len(cost))))
            assert assign_minimum(cost) == expected, cost
        """,
    ),
    Question(
        "dp-digit-sum-mod", "Dynamic programming", "combine", "Track whether a digit prefix is still tight",
        "Write digit_sum_count(limit, modulus, remainder). Count "
        "integers in [0, limit] whose decimal digit sum has the "
        "given remainder modulo the positive modulus. Use digit DP "
        "with digit position, current remainder, and a tight flag. "
        "Zero has digit sum zero.",
        "digit_sum_count(12, 3, 0) -> 5",
        """
        assert digit_sum_count(0, 3, 0) == 1
        assert digit_sum_count(0, 3, 1) == 0
        assert digit_sum_count(12, 3, 0) == 5
        for limit, modulus in ((9, 14), (98, 7), (132, 6)):
            for remainder in range(modulus):
                expected = sum(sum(map(int, str(value))) % modulus == remainder for value in range(limit + 1))
                assert digit_sum_count(limit, modulus, remainder) == expected
        assert digit_sum_count(10**18 - 1, 1, 0) == 10**18
        """,
    ),
)
