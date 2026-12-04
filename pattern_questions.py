"""Drills for loop shapes, invariants, and combinations of small patterns."""

from question_model import Question


PATTERN_QUESTIONS = (
    Question(
        "ragged-flatten", "Ragged lists", "step", "Traverse rows of different lengths",
        "Write flatten_rows(rows). Use an outer loop over the rows and an "
        "inner loop over the current row. Append each value to one result in "
        "row-major order. A row may be empty. Preserve every input row.",
        "flatten_rows([[8, 2], [], [5], [1, 9, 4]]) -> [8, 2, 5, 1, 9, 4]",
        """
        assert flatten_rows([]) == []
        assert flatten_rows([[], []]) == []
        rows = [[8, 2], [], [5], [1, 9, 4]]
        assert flatten_rows(rows) == [8, 2, 5, 1, 9, 4] and rows == [[8, 2], [], [5], [1, 9, 4]]
        """,
    ),
    Question(
        "ragged-coordinates", "Ragged lists", "step", "Name both indices in a nested loop",
        "Write indexed_cells(rows). Return (row_index, column_index, value) "
        "for each cell in row-major order. Restart the column index in each "
        "row and retain the original row indices even when some rows are empty.",
        "indexed_cells([[8, 2], [], [5]]) -> [(0, 0, 8), (0, 1, 2), (2, 0, 5)]",
        """
        assert indexed_cells([]) == []
        assert indexed_cells([[], [4], [], [9, 0]]) == [(1, 0, 4), (3, 0, 9), (3, 1, 0)]
        assert indexed_cells([[8, 2], [], [5]]) == [(0, 0, 8), (0, 1, 2), (2, 0, 5)]
        """,
    ),
    Question(
        "ragged-row-totals", "Ragged lists", "step", "Reset a running total for each row",
        "Write row_totals(rows). In each row, start a fresh total and add "
        "its cells individually. Return one total per row, with zero for an empty row.",
        "row_totals([[8, 2], [], [5, -7]]) -> [10, 0, -2]",
        """
        assert row_totals([]) == []
        assert row_totals([[8, 2], [], [5, -7]]) == [10, 0, -2]
        assert row_totals([[], [4], [-1, -2, -3], []]) == [0, 4, -6, 0]
        """,
    ),
    Question(
        "ragged-column-totals", "Ragged lists", "combine", "Carry column totals across rows",
        "Write column_totals(rows). Return one sum per column up to the "
        "longest row's length. A missing cell contributes zero. Accumulate "
        "only cells that exist, so work is linear in the rows and cells.",
        "column_totals([[8, 2], [], [5, -7, 3]]) -> [13, -5, 3]",
        """
        assert column_totals([]) == []
        assert column_totals([[], []]) == []
        assert column_totals([[8, 2], [], [5, -7, 3]]) == [13, -5, 3]
        assert column_totals([[0, 1, 4], [-3], [3, -1]]) == [0, 0, 4]
        """,
    ),
    Question(
        "ragged-first-match", "Ragged lists", "combine", "Exit both loops when a value matches",
        "Write find_cell(rows, target). Search the rows left to right and "
        "top to bottom. Return the first matching (row, column) or None.",
        "find_cell([[], [2, 8, 8], [8]], 8) -> (1, 1)",
        """
        assert find_cell([], 8) is None
        assert find_cell([[], [2, 8, 8], [8]], 8) == (1, 1)
        assert find_cell([[1], [], [4, None]], None) == (2, 1)
        assert find_cell([[], [3]], 4) is None
        """,
    ),
    Question(
        "ragged-neighbors", "Ragged lists", "combine", "Check bounds against the destination row",
        "Write grid_neighbors(rows, row, col). Given an existing cell, return "
        "the coordinates of existing orthogonal neighbors in up, down, left, "
        "right order. Each destination row can have a different length.",
        "grid_neighbors([[1], [2, 3, 4], [5, 6]], 1, 1) -> [(2, 1), (1, 0), (1, 2)]",
        """
        assert grid_neighbors([[1]], 0, 0) == []
        assert grid_neighbors([[1], [2, 3, 4], [5, 6]], 1, 1) == [(2, 1), (1, 0), (1, 2)]
        assert grid_neighbors([[1, 2], [], [3]], 0, 0) == [(0, 1)]
        assert grid_neighbors([[1, 2, 3], [4, 5, 6], [7, 8]], 1, 1) == [(0, 1), (2, 1), (1, 0), (1, 2)]
        """,
    ),
    Question(
        "ragged-flood-fill", "Ragged lists", "combine", "Combine nested traversal, bounds checks, and flood fill",
        "Write count_regions(rows). Each cell is 0 or 1. Return the number "
        "of regions of 1s connected orthogonally. Scan the ragged rows and "
        "start a BFS or DFS for each unvisited 1. Preserve the input.",
        "count_regions([[1, 1], [], [1, 0, 1], [1, 1]]) -> 3",
        """
        assert count_regions([]) == 0 and count_regions([[], [0]]) == 0
        rows = [[1, 1], [], [1, 0, 1], [1, 1]]
        assert count_regions(rows) == 3 and rows == [[1, 1], [], [1, 0, 1], [1, 1]]
        assert count_regions([[1, 0], [0, 1]]) == 2
        assert count_regions([[1, 1, 1], [0, 1], [1, 1, 1]]) == 1
        """,
    ),
    Question(
        "parse-counted-lines", "Contest input", "combine", "Read a count before each ragged list",
        "Write parse_rows(text). Split whitespace-separated integers. The "
        "first integer is a nonnegative row count. Each row starts with its "
        "nonnegative length followed by exactly that many integers. Input is "
        "well formed and line breaks can appear anywhere. Return the rows.",
        "parse_rows('3\u005cn2 8 2\u005cn0\u005cn3 1 9 4') -> [[8, 2], [], [1, 9, 4]]",
        r"""
        assert parse_rows("0\n") == []
        assert parse_rows("3\n2 8 2\n0\n3 1 9 4") == [[8, 2], [], [1, 9, 4]]
        assert parse_rows("2 3\n-1 0\n9 1\n7\n") == [[-1, 0, 9], [7]]
        """,
    ),
    Question(
        "prefix-with-zero", "Prefix and difference arrays", "step", "Put a sentinel at the start of a prefix array",
        "Write prefix_totals(items). Return a list of length len(items) + 1 "
        "with prefix[0] = 0 and prefix[i] equal to the sum of items[:i].",
        "prefix_totals([4, -2, 5]) -> [0, 4, 2, 7]",
        """
        assert prefix_totals([]) == [0]
        assert prefix_totals([4, -2, 5]) == [0, 4, 2, 7]
        assert prefix_totals([0, -1, 1, 0]) == [0, 0, -1, 0, 0]
        """,
    ),
    Question(
        "range-additions", "Prefix and difference arrays", "combine", "Mark both ends of each range update",
        "Write range_additions(size, updates). Start with size zeros. Each "
        "(left, right, delta) adds delta to the valid half-open range "
        "[left, right). Use a difference array and one prefix scan to return "
        "the final list in O(size + len(updates)) time.",
        "range_additions(5, [(0, 3, 2), (2, 5, -1)]) -> [2, 2, 1, -1, -1]",
        """
        assert range_additions(0, [(0, 0, 3)]) == []
        assert range_additions(4, []) == [0, 0, 0, 0]
        assert range_additions(5, [(0, 3, 2), (2, 5, -1)]) == [2, 2, 1, -1, -1]
        assert range_additions(3, [(0, 3, 7), (1, 1, 9), (2, 3, -7)]) == [7, 7, 0]
        """,
    ),
    Question(
        "prefix-grid", "Prefix and difference arrays", "implement", "Build a two-dimensional prefix table",
        "Write prefix_grid(grid) for a rectangular integer grid. Return a "
        "table with an extra row and column of zeros at the start. Entry "
        "prefix[r][c] sums the top-left rectangle of height r and width c. "
        "An empty grid has zero rows and zero columns. Work in O(rows × columns + rows) time.",
        "prefix_grid([[2, 5], [1, 3]]) -> [[0, 0, 0], [0, 2, 7], [0, 3, 11]]",
        """
        assert prefix_grid([]) == [[0]]
        assert prefix_grid([[], []]) == [[0], [0], [0]]
        assert prefix_grid([[2, 5], [1, 3]]) == [[0, 0, 0], [0, 2, 7], [0, 3, 11]]
        assert prefix_grid([[1, -4, 2]]) == [[0, 0, 0, 0], [0, 1, -3, -1]]
        """,
    ),
    Question(
        "rectangle-sum", "Prefix and difference arrays", "combine", "Recover a rectangle with four prefix lookups",
        "Write rectangle_sum(prefix, top, left, bottom, right). Given a "
        "2D prefix table with a zero row and column, sum the valid half-open "
        "rectangle [top, bottom) × [left, right) in O(1) time. Empty ranges sum to zero.",
        "rectangle_sum([[0, 0, 0], [0, 2, 7], [0, 3, 11]], 0, 1, 2, 2) -> 8",
        """
        prefix = [[0, 0, 0], [0, 2, 7], [0, 3, 11]]
        assert rectangle_sum(prefix, 0, 1, 2, 2) == 8
        assert rectangle_sum(prefix, 1, 1, 2, 2) == 3
        assert rectangle_sum(prefix, 0, 0, 2, 2) == 11
        assert rectangle_sum(prefix, 1, 0, 1, 2) == 0
        """,
    ),
    Question(
        "prefix-frequency-scan", "Prefix and difference arrays", "combine", "Count matching earlier prefixes",
        "Write count_sum_ranges(items, target). Count nonempty contiguous "
        "ranges summing to target. Scan once with a running prefix sum and "
        "a frequency map of earlier prefix sums. Values can be negative.",
        "count_sum_ranges([2, -2, 2], 2) -> 3",
        """
        assert count_sum_ranges([], 0) == 0
        assert count_sum_ranges([2, -2, 2], 2) == 3
        assert count_sum_ranges([0, 0, 0], 0) == 6
        assert count_sum_ranges([-2, -1, 4, -1], -1) == 2
        """,
    ),
    Question(
        "rolling-window-total", "Window and stack invariants", "combine", "Remove the old value and add the new one",
        "Write rolling_totals(items, width). Use a running sum and update "
        "it in O(1) per move to return all width-wide window totals. Width "
        "is positive. Return [] if it exceeds the input length.",
        "rolling_totals([3, -1, 4, 2], 2) -> [2, 3, 6]",
        """
        assert rolling_totals([], 1) == []
        assert rolling_totals([3], 2) == []
        assert rolling_totals([3, -1, 4, 2], 2) == [2, 3, 6]
        assert rolling_totals([-2, 9, -3], 1) == [-2, 9, -3]
        assert rolling_totals([-2, 9, -3], 3) == [4]
        """,
    ),
    Question(
        "shrink-window", "Window and stack invariants", "combine", "Shrink a variable-length window until it is valid",
        "Write longest_sum_window(items, limit). Values and limit are "
        "nonnegative. Grow the window on the right and shrink it on the left "
        "when the sum exceeds limit. Return the maximum valid length in "
        "linear time. An empty window has length zero.",
        "longest_sum_window([2, 0, 3, 1, 1], 5) -> 4",
        """
        assert longest_sum_window([], 0) == 0
        assert longest_sum_window([8, 9], 5) == 0
        assert longest_sum_window([0, 0, 3, 0, 0], 0) == 2
        assert longest_sum_window([2, 0, 3, 1, 1], 5) == 4
        """,
    ),
    Question(
        "previous-smaller-index", "Window and stack invariants", "implement", "Maintain a monotonic stack of indices",
        "Write previous_smaller(items). For each index, report the closest "
        "earlier index with a strictly smaller value, or -1. Use a monotonic "
        "stack so each index is pushed and popped at most once.",
        "previous_smaller([3, 3, 1, 4, 2]) -> [-1, -1, -1, 2, 2]",
        """
        assert previous_smaller([]) == []
        assert previous_smaller([3, 3, 1, 4, 2]) == [-1, -1, -1, 2, 2]
        assert previous_smaller([1, 2, 3, 4]) == [-1, 0, 1, 2]
        assert previous_smaller([4, 3, 2, 1]) == [-1, -1, -1, -1]
        """,
    ),
    Question(
        "window-maximums", "Window and stack invariants", "combine", "Expire old indices from a monotonic deque",
        "Write window_maximums(items, width). Return the maximum of each "
        "contiguous window of positive width in linear time. Use a deque of "
        "candidate indices. If width exceeds the length, return [].",
        "window_maximums([2, 5, 5, 1, 4, 2], 3) -> [5, 5, 5, 4]",
        """
        assert window_maximums([], 1) == []
        assert window_maximums([2, 5], 3) == []
        assert window_maximums([2, 5, 5, 1, 4, 2], 3) == [5, 5, 5, 4]
        assert window_maximums([5, 4, 3, 2, 1], 2) == [5, 4, 3, 2]
        assert window_maximums([-3, -1, -5], 1) == [-3, -1, -5]
        """,
    ),
    Question(
        "lower-bound", "Binary search patterns", "implement", "Find the first position where a value fits",
        "Write lower_bound(items, target). Use binary search to return the "
        "first index in a nondecreasing list with value at least target, "
        "or len(items) if no such index exists.",
        "lower_bound([1, 3, 3, 7], 3) -> 1",
        """
        assert lower_bound([], 2) == 0
        for target, index in ((0, 0), (3, 1), (4, 3), (7, 3), (8, 4)):
            assert lower_bound([1, 3, 3, 7], target) == index, (target, index)
        """,
    ),
    Question(
        "first-true", "Binary search patterns", "implement", "Binary-search a monotone predicate",
        "Write first_true(low, high, predicate). Search integers in the "
        "half-open interval [low, high). The predicate is False then True "
        "with at most one transition. Return the first True integer, or "
        "high if there is none. Use logarithmically many predicate calls.",
        "first_true(-6, 8, lambda x: x >= -2) -> -2",
        """
        from unittest.mock import Mock

        for low, high, threshold, expected in ((-6, 8, -2, -2), (2, 2, 2, 2), (3, 10, 50, 10), (4, 8, 4, 4), (0, 10**9, 700000000, 700000000)):
            def test(value):
                assert low <= value < high, value
                return value >= threshold
            predicate = Mock(side_effect=test)
            assert first_true(low, high, predicate) == expected, expected
            assert predicate.call_count <= (high - low).bit_length(), predicate.call_count
        """,
    ),
    Question(
        "binary-search-capacity", "Binary search patterns", "combine", "Search on an answer using a feasibility scan",
        "Write minimum_capacity(weights, batches). Pack nonnegative integer "
        "weights into at most batches consecutive groups, preserving order. "
        "Return the smallest possible maximum group sum. Batches is positive. "
        "Use binary search and a greedy feasibility scan. Return 0 for no weights.",
        "minimum_capacity([4, 2, 3, 5], 2) -> 8",
        """
        assert minimum_capacity([], 2) == 0
        assert minimum_capacity([4, 2, 3, 5], 2) == 8
        assert minimum_capacity([9, 0, 2], 1) == 11
        assert minimum_capacity([9, 0, 2], 5) == 9
        assert minimum_capacity([0, 0, 0], 1) == 0
        assert minimum_capacity([10**12, 1, 10**12], 2) == 10**12 + 1
        """,
    ),
    Question(
        "compress-coordinates", "Ordering and sweeps", "implement", "Replace values with their sorted ranks",
        "Write coordinate_ranks(items). Give the smallest distinct value "
        "rank zero, followed by consecutive ranks in increasing order. "
        "Return the ranks in the original input order and preserve the input.",
        "coordinate_ranks([50, -7, 50, 100]) -> [1, 0, 1, 2]",
        """
        assert coordinate_ranks([]) == []
        items = [50, -7, 50, 100]
        assert coordinate_ranks(items) == [1, 0, 1, 2] and items == [50, -7, 50, 100]
        assert coordinate_ranks([-10**12, 10**12, 0, -10**12]) == [0, 2, 1, 0]
        """,
    ),
    Question(
        "merge-intervals", "Ordering and sweeps", "combine", "Sort intervals, then scan to merge",
        "Write merge_intervals(intervals). Each pair gives a closed interval "
        "with left <= right. Sort a copy and merge pairs that overlap, "
        "including intervals with a shared endpoint. Return sorted tuples.",
        "merge_intervals([(5, 8), (1, 3), (3, 6), (10, 10)]) -> [(1, 8), (10, 10)]",
        """
        assert merge_intervals([]) == []
        intervals = [(5, 8), (1, 3), (3, 6), (10, 10)]
        assert merge_intervals(intervals) == [(1, 8), (10, 10)]
        assert intervals == [(5, 8), (1, 3), (3, 6), (10, 10)]
        assert merge_intervals([(2, 3), (0, 8), (4, 8)]) == [(0, 8)]
        """,
    ),
    Question(
        "sweep-overlap", "Ordering and sweeps", "combine", "Sweep start and end events with a running count",
        "Write peak_overlap(intervals). Return the largest number of "
        "simultaneously active half-open intervals [left, right). Ignore "
        "empty intervals and use a sorted event sweep, including when an "
        "interval starts exactly where another ends.",
        "peak_overlap([(0, 3), (2, 5), (3, 8)]) -> 2",
        """
        assert peak_overlap([]) == 0
        assert peak_overlap([(4, 4)]) == 0
        assert peak_overlap([(0, 3), (2, 5), (3, 8)]) == 2
        assert peak_overlap([(-2, 6), (0, 5), (0, 1), (0, 1)]) == 4
        assert peak_overlap([(0, 2), (2, 4), (4, 9)]) == 1
        """,
    ),
    Question(
        "greedy-interval-count", "Ordering and sweeps", "combine", "Choose the earliest finishing interval",
        "Write schedule_count(intervals). Each half-open interval has positive "
        "length. Return the maximum number of non-overlapping intervals you "
        "can choose. Sort by finish time and make one greedy scan.",
        "schedule_count([(0, 5), (0, 2), (2, 4), (4, 6)]) -> 3",
        """
        assert schedule_count([]) == 0
        assert schedule_count([(0, 5), (0, 2), (2, 4), (4, 6)]) == 3
        assert schedule_count([(-5, -2), (-4, 2), (-2, 0), (0, 3)]) == 3
        assert schedule_count([(1, 4), (1, 4), (1, 4)]) == 1
        """,
    ),
    Question(
        "enumerate-ragged-choices", "Backtracking", "combine", "Choose one element at each recursion level",
        "Write row_choices(rows). Generate all lists formed by taking "
        "one value from each row. Recurse with a working list and undo "
        "each choice when returning. Visit choices in row order, keep "
        "duplicates, and store an independent list for each result. "
        "Zero rows give one empty choice. An empty row gives no choices.",
        "row_choices([[1, 2], [7], [8, 9]]) -> [[1, 7, 8], [1, 7, 9], [2, 7, 8], [2, 7, 9]]",
        """
        assert row_choices([]) == [[]]
        assert row_choices([[1], [], [2]]) == []
        assert row_choices([[1, 2], [7], [8, 9]]) == [[1, 7, 8], [1, 7, 9], [2, 7, 8], [2, 7, 9]]
        result = row_choices([[3, 3], [5]])
        assert result == [[3, 5], [3, 5]] and result[0] is not result[1]
        """,
    ),
    Question(
        "backtrack-distinct-permutations", "Backtracking", "combine", "Undo a choice and prune duplicate branches",
        "Write distinct_permutations(items) for a list of integers. "
        "Use backtracking to generate each distinct permutation once "
        "in lexicographic order. Correctly handle repeated values. "
        "The empty list has one permutation.",
        "distinct_permutations([2, 1, 1]) -> [[1, 1, 2], [1, 2, 1], [2, 1, 1]]",
        """
        from itertools import permutations

        for items in ([], [4], [2, 1, 1], [3, 3, 3], [0, -1, 0, 6]):
            expected = [list(values) for values in sorted(set(permutations(items)))]
            assert distinct_permutations(items) == expected, items
        """,
    ),
    Question(
        "bounded-sum-witness", "Constructive patterns", "combine", "Turn a feasibility check into a witness",
        "Write bounded_counts(caps, total). For nonnegative integer caps "
        "and total, return a list of integers with sum total and each "
        "value between zero and its corresponding cap. Return None "
        "if impossible. Find a witness in one pass.",
        "bounded_counts([2, 0, 4], 4) may return [2, 0, 2]",
        """
        for caps, total in (([], 0), ([2, 0, 4], 4), ([0, 0], 0), ([10**18, 0, 10**18], 10**18 + 1)):
            actual = bounded_counts(caps, total)
            assert len(actual) == len(caps) and sum(actual) == total
            assert all(type(x) is int and 0 <= x <= cap for x, cap in zip(actual, caps))
        assert bounded_counts([], 1) is None
        assert bounded_counts([2, 0, 4], 7) is None
        """,
    ),
    Question(
        "match-occurrence-indices", "Constructive patterns", "combine", "Match repeated values by consuming stored indices",
        "Write matching_indices(left, right). Return a list mapping each "
        "left index to a different right index with the same value. "
        "Consume right indices in original order for each value. Return "
        "None unless both inputs have the same multiset of hashable values.",
        "matching_indices([8, 2, 8], [8, 8, 2]) -> [0, 2, 1]",
        """
        assert matching_indices([], []) == []
        assert matching_indices([8, 2, 8], [8, 8, 2]) == [0, 2, 1]
        assert matching_indices([None, 4, None], [None, None, 4]) == [0, 2, 1]
        assert matching_indices([8, 2, 8], [8, 2, 2]) is None
        assert matching_indices([8], [8, 9]) is None
        """,
    ),
)
