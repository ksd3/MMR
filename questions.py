"""Ordered Python drills with examples, supplied code, and grader cases.

Each attempt uses a fresh namespace. Execute provided_code, the submission,
and checks in that order. The grader cases raise on the first failed check.
"""

from textwrap import dedent

from advanced_structure_questions import ADVANCED_STRUCTURE_QUESTIONS
from balanced_tree_questions import BALANCED_TREE_QUESTIONS
from contest_graph_questions import CONTEST_GRAPH_QUESTIONS
from contest_toolkit_questions import CONTEST_TOOLKIT_QUESTIONS
from dp_questions import DP_QUESTIONS
from graph_questions import GRAPH_QUESTIONS
from pattern_questions import PATTERN_QUESTIONS
from question_checks import (
    COLLIDING_KEY,
    HASH_MAP_CHECKS,
    INWARD_PARTITION,
    INWARD_PARTITION_CHECKS,
    INWARD_QUICKSORT_CHECKS,
    LIST_PARTITION,
    LIST_PARTITION_CHECKS,
    LIST_QUICKSORT_CHECKS,
    MERGE,
    NODE,
    in_place_sort_checks,
)
from question_model import Question
from representation_questions import (
    ARRAY_REPRESENTATION,
    HASH_MAP_REPRESENTATION,
    LINKED_LIST_REPRESENTATION,
    QUEUE_REPRESENTATION,
    STACK_REPRESENTATION,
)


QUESTIONS = (
    *ARRAY_REPRESENTATION,
    Question(
        "copy-values", "Traversal", "step", "Visit each value",
        "Write copy_values(items). Loop directly over the values and append each "
        "one to a new list in the original order. Return that list.",
        "copy_values([8, 2, 8]) -> [8, 2, 8]",
        """
        for items in ([], [3], [8, 2, 8]):
            result = copy_values(items)
            assert result == items and result is not items, (items, result)
        """,
    ),
    Question(
        "index-with-range", "Traversal", "step", "Visit each index",
        "Write indexed_values(items). Use range and len to loop over indices. "
        "Return a list of (index, value) pairs.",
        "indexed_values([8, 2, 8]) -> [(0, 8), (1, 2), (2, 8)]",
        """
        assert indexed_values([]) == []
        assert indexed_values([8, 2, 8]) == [(0, 8), (1, 2), (2, 8)]
        """,
    ),
    Question(
        "index-with-enumerate", "Traversal", "step", "Practice enumerate",
        "Write indexed_values(items). Use enumerate and unpack the index and "
        "value on each iteration. Return a list of (index, value) pairs.",
        "indexed_values(['a', 'b']) -> [(0, 'a'), (1, 'b')]",
        """
        assert indexed_values([]) == []
        assert indexed_values(["a", "b"]) == [(0, "a"), (1, "b")]
        """,
    ),
    Question(
        "reverse-by-index", "Traversal", "step", "Traverse backward",
        "Write reverse_values(items). Use range with a negative step to visit "
        "indices from right to left and return the resulting list.",
        "reverse_values([4, 1, 6]) -> [6, 1, 4]",
        """
        assert reverse_values([]) == []
        assert reverse_values([7]) == [7]
        assert reverse_values([4, 1, 6]) == [6, 1, 4]
        """,
    ),
    Question(
        "stride-by-two", "Traversal", "step", "Take every other value",
        "Write alternate_values(items). Use range with a step of two to collect "
        "values at indices 0, 2, 4, and so on.",
        "alternate_values([3, 4, 5, 6, 7]) -> [3, 5, 7]",
        """
        assert alternate_values([]) == []
        assert alternate_values([9]) == [9]
        assert alternate_values([3, 4, 5, 6, 7]) == [3, 5, 7]
        assert alternate_values([8, 0, 6, 0]) == [8, 6]
        """,
    ),
    Question(
        "zip-pairs", "Traversal", "step", "Pair two lists",
        "Write pair_values(left, right). Use zip and return pairs of values "
        "at the same position. Stop at the end of the shorter input.",
        "pair_values([1, 2, 3], ['a', 'b']) -> [(1, 'a'), (2, 'b')]",
        """
        assert pair_values([], ["a"]) == []
        assert pair_values([1, 2, 3], ["a", "b"]) == [(1, "a"), (2, "b")]
        assert pair_values([1], ["a", "b"]) == [(1, "a")]
        """,
    ),
    Question(
        "unequal-strides", "Two pointers", "step", "Move two indices at different speeds",
        "Write stride_pairs(items). Start both indices at zero. Collect "
        "(items[slow], items[fast]), then advance slow by one and fast by two. "
        "Stop when either index runs out.",
        "stride_pairs([10, 20, 30, 40, 50]) -> [(10, 10), (20, 30), (30, 50)]",
        """
        assert stride_pairs([]) == []
        assert stride_pairs([1]) == [(1, 1)]
        assert stride_pairs([10, 20, 30, 40, 50]) == [(10, 10), (20, 30), (30, 50)]
        assert stride_pairs([1, 2, 3, 4]) == [(1, 1), (2, 3)]
        """,
    ),
    Question(
        "outside-pairs", "Two pointers", "step", "Walk inward from both ends",
        "Write outside_pairs(items). Return a list of (left_value, right_value) "
        "pairs, starting at the ends and stepping inward. If the list has a "
        "middle element, include it once as a pair with itself.",
        "outside_pairs([8, 3, 9, 1, 5]) -> [(8, 5), (3, 1), (9, 9)]",
        """
        assert outside_pairs([]) == []
        assert outside_pairs([5]) == [(5, 5)]
        assert outside_pairs([8, 3, 9, 1, 5]) == [(8, 5), (3, 1), (9, 9)]
        assert outside_pairs([5, 3, 7, 9]) == [(5, 9), (3, 7)]
        """,
    ),
    Question(
        "collect-evens", "Two pointers", "step", "Collect values that pass a test",
        "Write collect_evens(items). Visit each integer once and return the even "
        "values in their original order.",
        "collect_evens([5, 0, -4, 3, 8]) -> [0, -4, 8]",
        """
        assert collect_evens([]) == []
        assert collect_evens([1, 3]) == []
        assert collect_evens([5, 0, -4, 3, 8]) == [0, -4, 8]
        """,
    ),
    Question(
        "compact-evens", "Two pointers", "implement", "Use separate read and write indices",
        "Write compact_evens(items). Use one index to scan and one to write even "
        "values into the prefix of the same list, keeping their original order. "
        "Return the prefix length. The list's length stays the same and the "
        "contents after the prefix can be anything.",
        """
        items = [5, 0, -4, 3, 8]
        compact_evens(items) -> 3
        items[:3] -> [0, -4, 8]
        """,
        """
        for original, expected in (([], []), ([1, 3], []), ([2, 4], [2, 4]), ([5, 0, -4, 3, 8], [0, -4, 8])):
            items = original.copy()
            count = compact_evens(items)
            assert count == len(expected), (original, count)
            assert len(items) == len(original) and items[:count] == expected, (original, items)
        """,
    ),
    Question(
        "is-nondecreasing", "Two pointers", "step", "Check whether a list is sorted",
        "Write is_nondecreasing(items). Compare neighboring values and return "
        "True if no value is smaller than its predecessor. Equal neighbors are "
        "allowed. Empty and singleton lists count as sorted.",
        "is_nondecreasing([1, 2, 2, 5]) -> True",
        """
        assert is_nondecreasing([]) is True
        assert is_nondecreasing([9]) is True
        assert is_nondecreasing([1, 2, 2, 5]) is True
        assert is_nondecreasing([1, 4, 3]) is False
        """,
    ),
    Question(
        "fixed-windows", "Windows and prefixes", "step", "Slide a fixed-width window",
        "Write fixed_windows(items, width). Use two bounds to collect every "
        "contiguous slice of the given positive width in left-to-right order. "
        "Return an empty list when the width exceeds the input length.",
        "fixed_windows([1, 2, 3, 4], 2) -> [[1, 2], [2, 3], [3, 4]]",
        """
        assert fixed_windows([], 1) == []
        assert fixed_windows([1, 2], 3) == []
        assert fixed_windows([1, 2], 2) == [[1, 2]]
        assert fixed_windows([9, 2], 1) == [[9], [2]]
        assert fixed_windows([1, 2, 3, 4], 2) == [[1, 2], [2, 3], [3, 4]]
        """,
    ),
    Question(
        "prefix-sums", "Windows and prefixes", "step", "Build running sums",
        "Write prefix_sums(items). Keep a running total and return one total "
        "per element, including that element in its total.",
        "prefix_sums([4, -2, 5]) -> [4, 2, 7]",
        """
        assert prefix_sums([]) == []
        assert prefix_sums([5]) == [5]
        assert prefix_sums([4, -2, 5]) == [4, 2, 7]
        assert prefix_sums([0, 1, -1, 0]) == [0, 1, 0, 0]
        """,
    ),
    Question(
        "prefix-products", "Windows and prefixes", "step", "Build running products",
        "Write prefix_products(items). Keep a running product and return one "
        "product per element, including that element in its product.",
        "prefix_products([2, -3, 4]) -> [2, -6, -24]",
        """
        assert prefix_products([]) == []
        assert prefix_products([2, -3, 4]) == [2, -6, -24]
        assert prefix_products([0, 1, -1]) == [0, 0, 0]
        """,
    ),
    Question(
        "range-sum", "Windows and prefixes", "step", "Get a range sum from prefixes",
        "Write range_sum(prefix, left, right). The prefix list has one running "
        "total per element. Return the sum from left through right, inclusive, "
        "using at most two prefix lookups. Bounds are valid.",
        "range_sum([4, 2, 7, 10], 1, 3) -> 6",
        """
        assert range_sum([4, 2, 7, 10], 1, 3) == 6
        assert range_sum([4, 2, 7, 10], 0, 2) == 7
        assert range_sum([4, 2, 7, 10], 1, 1) == -2
        assert range_sum([-9], 0, 0) == -9
        """,
    ),
    Question(
        "batch-range-sums", "Windows and prefixes", "combine", "Compute several range sums",
        "Write range_sums(items, ranges). Build one inclusive prefix list, then "
        "return one sum per (left, right) pair, in order. Both bounds in each "
        "pair are inclusive and valid.",
        "range_sums([4, -2, 5, 3], [(1, 3), (0, 0), (2, 3)]) -> [6, 4, 8]",
        """
        assert range_sums([], []) == []
        assert range_sums([4], []) == []
        assert range_sums([4, -2, 5, 3], [(1, 3), (0, 0), (2, 3)]) == [6, 4, 8]
        assert range_sums([2, -4, 2], [(0, 2), (1, 1), (0, 2)]) == [0, -4, 0]
        """,
    ),
    Question(
        "linear-search", "Search", "implement", "Write linear search",
        "Write linear_search(items, target). Scan from left to right and return "
        "the first matching index. Return -1 when the target is absent.",
        "linear_search([8, 3, 2, 3], 3) -> 1",
        """
        assert linear_search([], 3) == -1
        assert linear_search([8, 3, 2, 3], 3) == 1
        assert linear_search([8, 3, 2, 3], 2) == 2
        assert linear_search([8, 3, 2, 3], 9) == -1
        """,
    ),
    Question(
        "binary-search", "Search", "implement", "Write binary search",
        "Write binary_search(items, target) for a nondecreasing list. Use "
        "inclusive search bounds and narrow them after each midpoint comparison. "
        "Return any matching index or -1 when the target is absent.",
        "binary_search([1, 3, 7, 9, 12], 9) -> 3",
        """
        assert binary_search([], 9) == -1
        assert binary_search([3], 3) == 0
        assert binary_search([3], 2) == -1
        for index, value in enumerate([1, 3, 7, 9, 12, 19]):
            assert binary_search([1, 3, 7, 9, 12, 19], value) == index, value
        assert binary_search([1, 3, 7, 9, 12], 8) == -1
        assert binary_search([1, 3, 3, 3, 9], 3) in (1, 2, 3)
        """,
    ),
    Question(
        "binary-search-range", "Search", "implement", "Search only within bounds",
        "Write binary_search_range(items, target, low, high). Use binary search "
        "on the nondecreasing part from low through high, inclusive. Return a "
        "matching original index or -1. An empty range has low greater than high.",
        "binary_search_range([80, 2, 4, 9, 3], 9, 1, 3) -> 3",
        """
        assert binary_search_range([], 9, 0, -1) == -1
        assert binary_search_range([80, 2, 4, 9, 3], 9, 1, 3) == 3
        assert binary_search_range([80, 2, 4, 9, 3], 2, 1, 3) == 1
        assert binary_search_range([1, 2, 3, 4], 4, 1, 2) == -1
        assert binary_search_range([1, 2, 3, 4], 3, 2, 2) == 2
        """,
    ),
    Question(
        "exchange-sort", "Elementary sorts", "implement", "Write exchange sort",
        "Write exchange_sort(items). For each index, compare its value with each "
        "later value and swap whenever the later value is smaller. Sort in place "
        "and return None.",
        """
        items = [4, 1, 3, 2]
        exchange_sort(items) -> None
        items -> [1, 2, 3, 4]
        """,
        in_place_sort_checks("exchange_sort"),
    ),
    Question(
        "bubble-pass", "Elementary sorts", "step", "Write one bubble pass",
        "Write bubble_pass(items, stop). Scan adjacent pairs within items[:stop] "
        "from left to right. Swap each out-of-order pair once as you encounter it. "
        "Return None. The exclusive stop is between zero and len(items).",
        """
        items = [4, 1, 3, 2, 0]
        bubble_pass(items, 4) -> None
        items -> [1, 3, 2, 4, 0]
        """,
        """
        for initial, stop, expected in (([4, 1, 3, 2, 0], 4, [1, 3, 2, 4, 0]), ([2, 1], 1, [2, 1]), ([], 0, [])):
            items = initial.copy()
            assert bubble_pass(items, stop) is None and items == expected, (initial, stop, items)
        """,
    ),
    Question(
        "bubble-sort", "Elementary sorts", "implement", "Write bubble sort",
        "Write bubble_sort(items). Repeat adjacent-swap passes. Shorten the "
        "unsorted prefix after each pass. Sort in place and return None.",
        """
        items = [3, 8, 1]
        bubble_sort(items) -> None
        items -> [1, 3, 8]
        """,
        in_place_sort_checks("bubble_sort"),
    ),
    Question(
        "insert-into-prefix", "Elementary sorts", "step", "Insert one value into a sorted prefix",
        "Write insert_at(items, index). Assume items[:index] is sorted. Save "
        "items[index], shift larger values one spot right, and insert the saved "
        "value. Leave items after index untouched and return None.",
        """
        items = [1, 3, 7, 2, 0]
        insert_at(items, 3) -> None
        items -> [1, 2, 3, 7, 0]
        """,
        """
        for initial, index, expected in (
            ([1, 3, 7, 2, 0], 3, [1, 2, 3, 7, 0]), ([3, 2, 1], 1, [2, 3, 1]),
            ([1, 1, 1, 0], 2, [1, 1, 1, 0]), ([8, 2], 0, [8, 2]),
        ):
            items = initial.copy()
            assert insert_at(items, index) is None and items == expected, (initial, index, items)
        """,
    ),
    Question(
        "insertion-sort", "Elementary sorts", "implement", "Write insertion sort",
        "Write insertion_sort(items). Grow a sorted prefix one element at a "
        "time by shifting larger values to the right and inserting the saved "
        "element. Sort in place and return None.",
        """
        items = [7, 2, 4, 2]
        insertion_sort(items) -> None
        items -> [2, 2, 4, 7]
        """,
        in_place_sort_checks("insertion_sort"),
    ),
    Question(
        "minimum-index", "Elementary sorts", "step", "Find the minimum index in a suffix",
        "Write min_index(items, start). Among indices from start to the end, "
        "return the index of the smallest value. Break ties in favor of the "
        "first occurrence. The suffix is nonempty.",
        "min_index([0, 7, 3, 3, 5], 1) -> 2",
        """
        assert min_index([8], 0) == 0
        assert min_index([0, 7, 3, 3, 5], 1) == 2
        assert min_index([8, 3, 1], 0) == 2
        """,
    ),
    Question(
        "selection-sort", "Elementary sorts", "implement", "Write selection sort",
        "Write selection_sort(items). Repeatedly find the minimum in the "
        "unsorted suffix and swap it into the suffix's first position. "
        "Sort in place and return None.",
        """
        items = [4, 1, 0]
        selection_sort(items) -> None
        items -> [0, 1, 4]
        """,
        in_place_sort_checks("selection_sort"),
    ),
    Question(
        "merge-two-lists", "Merge sort", "step", "Merge two sorted lists",
        "Write merge(left, right). Use one index per sorted input. Take the "
        "smaller front value each time, then append any leftover values. Return "
        "the merged list and preserve both inputs.",
        "merge([1, 3, 6], [2, 3, 8]) -> [1, 2, 3, 3, 6, 8]",
        """
        for left, right in (([], []), ([], [1]), ([1], []), ([1, 3, 6], [2, 3, 8]), ([-2, 7], [0])):
            before_left, before_right = left.copy(), right.copy()
            actual = merge(left, right)
            assert actual == sorted(before_left + before_right), (before_left, before_right, actual)
            assert left == before_left and right == before_right
        """,
    ),
    Question(
        "merge-sort", "Merge sort", "implement", "Write merge sort",
        "Write merge_sort(items). Handle the empty and singleton cases. Split "
        "the list, sort both halves recursively, and call the provided merge "
        "to combine them. Return the sorted result and preserve the input.",
        "merge_sort([4, 1, 3, 1, 0]) -> [0, 1, 1, 3, 4]",
        """
        original_merge = merge
        calls = []

        def merge(left, right):
            calls.append((len(left), len(right)))
            return original_merge(left, right)

        for original in ([], [7], [4, 1, 3, 1, 0], [2, 1], [-3, 0, -8, 5]):
            items = original.copy()
            calls.clear()
            result = merge_sort(items)
            assert result == sorted(original) and items == original, (original, result, items)
            assert len(calls) == max(0, len(items) - 1), ("expected one merge per split", calls)
        """,
        MERGE,
    ),
    Question(
        "random-list-partition", "Quicksort", "step", "Partition into two lists",
        "Write partition(items) for a nonempty list. Choose a pivot index with "
        "random.randint(0, len(items) - 1). Return (smaller, rest, pivot). Put "
        "each other value in smaller if it is less than the pivot, or in rest "
        "otherwise. Preserve input order within each group and leave items unchanged.",
        "partition([6, 3, 5, 1, 4, 2]) with pivot index 1 -> ([1, 2], [6, 5, 4], 3)",
        LIST_PARTITION_CHECKS,
    ),
    Question(
        "quicksort-with-lists", "Quicksort", "implement", "Combine recursively sorted partitions",
        "Write quicksort(items) using the provided randomized partition(items). "
        "Return the sorted result while preserving the input. Call partition on "
        "each nontrivial recursive range, and put the pivot between the sorted groups.",
        "quicksort([6, 3, 5, 3, 4, 2]) -> [2, 3, 3, 4, 5, 6]",
        LIST_QUICKSORT_CHECKS,
        LIST_PARTITION,
    ),
    Question(
        "random-inward-partition", "Quicksort", "step", "Partition in place with two pointers",
        "Write partition(items, low, high) for a nonempty inclusive range. Pick "
        "the pivot value with random.randint(low, high), starting the inward scan "
        "with the pivot in its original position. Swap as the pointers scan. "
        "Return (left_end, right_start). The left range contains values at most "
        "the pivot and the right range values at least the pivot. At most one "
        "element can lie between them and it must equal the pivot. Both ranges "
        "must be shorter than the original range. Leave values outside it untouched.",
        """
        items = [6, 3, 5, 1, 4, 2]
        partition(items, 0, 5) with pivot index 1 -> (1, 2)
        items -> [2, 1, 5, 3, 4, 6]
        """,
        INWARD_PARTITION_CHECKS,
    ),
    Question(
        "quicksort-with-bounds", "Quicksort", "implement", "Recurse on inclusive bounds",
        "Write quicksort(items, low, high) using the provided inward partition. "
        "Sort only the inclusive range in place and return None. Stop on empty "
        "and singleton ranges. Partition returns (left_end, right_start).",
        """
        items = [9, 3, 0, 3, -1, 8]
        quicksort(items, 1, 4) -> None
        items -> [9, -1, 0, 3, 3, 8]
        """,
        INWARD_QUICKSORT_CHECKS,
        INWARD_PARTITION,
    ),
    Question(
        "quicksort-from-memory", "Quicksort", "combine", "Write both quicksort functions from memory",
        "Write partition(items, low, high) and quicksort(items, low, high). "
        "Use an inward two-pointer scan with a fresh pivot chosen by "
        "random.randint(low, high). Start scanning with the chosen pivot at "
        "its original position. Partition returns the inclusive end of the left "
        "range and the inclusive start of the right range. Values on the left "
        "are at most the pivot and values on the right are at least the pivot. "
        "The ranges must shrink, with at most one pivot-equal value between them. "
        "Quicksort calls partition and sorts the requested range in place, "
        "returning None. Preserve elements outside the range.",
        """
        items = [6, 3, 5, 1, 4, 2]
        quicksort(items, 0, 5) -> None
        items -> [1, 2, 3, 4, 5, 6]
        """,
        INWARD_PARTITION_CHECKS + INWARD_QUICKSORT_CHECKS,
    ),
    *STACK_REPRESENTATION,
    Question(
        "stack-push", "Stacks", "step", "Push onto a stack",
        "Write stack_push(stack, value). The end of the list is the top. "
        "Put the value at the top, mutate the list, and return None.",
        """
        stack = [3, 5]
        stack_push(stack, 8) -> None
        stack -> [3, 5, 8]
        """,
        """
        stack = []
        assert stack_push(stack, 3) is None and stack == [3]
        assert stack_push(stack, None) is None and stack == [3, None]
        """,
    ),
    Question(
        "stack-pop", "Stacks", "step", "Pop from a stack",
        "Write stack_pop(stack). The end of the list is the top. Remove and "
        "return the top value. Raise IndexError if the stack is empty.",
        """
        stack = [3, 5]
        stack_pop(stack) -> 5
        stack -> [3]
        """,
        """
        from unittest import TestCase

        stack = [3, None]
        assert stack_pop(stack) is None and stack == [3]
        assert stack_pop(stack) == 3 and stack == []
        with TestCase().assertRaises(IndexError):
            stack_pop(stack)
        """,
    ),
    Question(
        "stack-class", "Stacks", "implement", "Implement Stack",
        "Write a list-backed Stack. Stack() starts empty. push(value) adds a "
        "value and returns None. pop() removes and returns the top. peek() "
        "returns the top without removing it. Both raise IndexError when empty. "
        "Support len(stack). Each instance has independent storage.",
        """
        stack = Stack()
        stack.push(3)
        stack.push(5)
        stack.pop() -> 5
        stack.peek() -> 3
        """,
        """
        from unittest import TestCase

        stack, other = Stack(), Stack()
        assert len(stack) == 0
        with TestCase().assertRaises(IndexError):
            stack.peek()
        assert stack.push(3) is None
        stack.push(None)
        assert len(stack) == 2 and len(other) == 0
        assert stack.peek() is None and len(stack) == 2
        assert stack.pop() is None and stack.pop() == 3 and len(stack) == 0
        with TestCase().assertRaises(IndexError):
            stack.pop()
        """,
    ),
    *QUEUE_REPRESENTATION,
    Question(
        "refill-outbox", "Queues", "step", "Transfer between two stacks",
        "Write refill_outbox(inbox, outbox). If outbox is empty, pop values "
        "from the end of inbox and append them to outbox until inbox is empty. "
        "If outbox already contains values, leave both stacks alone. Return None.",
        """
        inbox, outbox = [1, 2, 3], []
        refill_outbox(inbox, outbox) -> None
        inbox, outbox -> ([], [3, 2, 1])
        """,
        """
        inbox, outbox = [1, 2, 3], []
        assert refill_outbox(inbox, outbox) is None
        assert inbox == [] and outbox == [3, 2, 1]
        inbox.append(4)
        assert refill_outbox(inbox, outbox) is None
        assert inbox == [4] and outbox == [3, 2, 1]
        """,
    ),
    Question(
        "queue-class", "Queues", "implement", "Implement a queue with two stacks",
        "Write Queue using two lists as stacks. Queue() starts empty. "
        "enqueue(value) returns None. dequeue() removes the oldest value and "
        "peek() reads it. Both raise IndexError when empty. Support len(queue). "
        "Refill the outgoing stack only when it is empty.",
        """
        queue = Queue()
        queue.enqueue('a')
        queue.enqueue('b')
        queue.dequeue() -> 'a'
        queue.peek() -> 'b'
        """,
        """
        from unittest import TestCase

        queue, other = Queue(), Queue()
        assert len(queue) == 0 and queue.enqueue("a") is None
        queue.enqueue("b")
        assert queue.peek() == "a" and len(queue) == 2 and len(other) == 0
        assert queue.dequeue() == "a"
        queue.enqueue("c")
        queue.enqueue(None)
        assert queue.dequeue() == "b"
        assert queue.peek() == "c" and len(queue) == 2
        assert queue.dequeue() == "c" and queue.dequeue() is None
        assert len(queue) == 0
        with TestCase().assertRaises(IndexError):
            queue.dequeue()
        with TestCase().assertRaises(IndexError):
            queue.peek()
        """,
    ),
    *LINKED_LIST_REPRESENTATION,
    Question(
        "prepend-node", "Linked lists", "step", "Link a new node at the front",
        "Write prepend_node(head, value). Use the provided Node class to create "
        "a new head whose next reference is head. The old head may be None.",
        """
        head = Node('b')
        new_head = prepend_node(head, 'a')
        new_head.value -> 'a'
        new_head.next is head -> True
        """,
        """
        head = Node("b", Node("c"))
        new_head = prepend_node(head, "a")
        assert new_head is not head and new_head.value == "a" and new_head.next is head
        assert head.next.value == "c"
        only = prepend_node(None, 3)
        assert only.value == 3 and only.next is None
        """,
        NODE,
    ),
    Question(
        "linked-values", "Linked lists", "step", "Traverse a chain of nodes",
        "Write linked_values(head). Follow next references on the supplied Node "
        "class until None. Return the values in order and preserve all links.",
        "linked_values(Node('a', Node('b'))) -> ['a', 'b']",
        """
        assert linked_values(None) == []
        tail = Node("c")
        middle = Node("b", tail)
        head = Node("a", middle)
        assert linked_values(head) == ["a", "b", "c"]
        assert head.next is middle and middle.next is tail and tail.next is None
        assert linked_values(Node(None)) == [None]
        """,
        NODE,
    ),
    Question(
        "linked-list-class", "Linked lists", "implement", "Implement a singly linked list",
        "Write LinkedList using the provided Node class. LinkedList() starts "
        "empty. prepend(value) and append(value) return None. pop_front() "
        "removes and returns the first value or raises IndexError when empty. "
        "Support len(linked) and iteration in head-to-tail order.",
        """
        linked = LinkedList()
        linked.append('b')
        linked.prepend('a')
        list(linked) -> ['a', 'b']
        linked.pop_front() -> 'a'
        """,
        """
        from unittest import TestCase

        linked, other = LinkedList(), LinkedList()
        assert len(linked) == 0 and list(linked) == []
        with TestCase().assertRaises(IndexError):
            linked.pop_front()
        assert linked.append("b") is None
        assert linked.prepend("a") is None
        linked.append(None)
        assert len(linked) == 3 and list(linked) == ["a", "b", None]
        assert len(other) == 0
        assert linked.pop_front() == "a" and linked.pop_front() == "b"
        assert linked.pop_front() is None and len(linked) == 0
        linked.append("new")
        assert list(linked) == ["new"]
        """,
        NODE,
    ),
    *HASH_MAP_REPRESENTATION,
    Question(
        "hash-bucket-index", "Hash maps", "step", "Map a hash to a bucket",
        "Write bucket_index(key, bucket_count) for a hashable key and a positive "
        "bucket count. Use Python's hash and modulo to return the bucket index.",
        "bucket_index(17, 5) -> 2",
        COLLIDING_KEY + dedent("""
        assert bucket_index(17, 5) == 2
        assert bucket_index(Key("custom"), 5) == 1
        assert bucket_index(Key("custom"), 1) == 0
        assert bucket_index(("x", 5), 8) == hash(("x", 5)) % 8
        """),
    ),
    Question(
        "hash-bucket-find", "Hash maps", "step", "Find a key in one bucket",
        "Write find_entry(bucket, key). A bucket is a list of (key, value) "
        "tuples. Return the index of the equal key or -1 if absent. Compare "
        "keys by equality so different objects can represent the same key.",
        "find_entry([('a', 7), ('b', 9)], 'b') -> 1",
        COLLIDING_KEY + dedent("""
        assert find_entry([], "a") == -1
        assert find_entry([("a", 7), ("b", 9)], "b") == 1
        bucket = [(Key("a"), 1), (Key("b"), 2)]
        assert find_entry(bucket, Key("b")) == 1
        assert find_entry(bucket, Key("c")) == -1
        """),
    ),
    Question(
        "hash-bucket-put", "Hash maps", "step", "Insert or replace an entry in a bucket",
        "Write put_entry(bucket, key, value). Mutate the list of (key, value) "
        "tuples. If an equal key exists, update its entry in place and return "
        "False. Otherwise append an entry and return True.",
        """
        bucket = [('a', 7), ('b', 9)]
        put_entry(bucket, 'a', 5) -> False
        bucket -> [('a', 5), ('b', 9)]
        """,
        COLLIDING_KEY + dedent("""
        bucket = []
        assert put_entry(bucket, Key("a"), None) is True
        assert put_entry(bucket, Key("b"), 9) is True
        assert put_entry(bucket, Key("a"), 5) is False
        assert bucket == [(Key("a"), 5), (Key("b"), 9)], bucket
        """),
    ),
    Question(
        "hash-bucket-remove", "Hash maps", "step", "Remove an entry from a bucket",
        "Write pop_entry(bucket, key). Remove the tuple with the equal key and "
        "return its value. Preserve the relative order of the remaining tuples. "
        "Raise KeyError when the key is missing.",
        """
        bucket = [('a', 7), ('b', 9)]
        pop_entry(bucket, 'a') -> 7
        bucket -> [('b', 9)]
        """,
        COLLIDING_KEY + dedent("""
        from unittest import TestCase

        bucket = [(Key("a"), 7), (Key("b"), None), (Key("c"), 9)]
        assert pop_entry(bucket, Key("b")) is None
        assert bucket == [(Key("a"), 7), (Key("c"), 9)]
        with TestCase().assertRaises(KeyError):
            pop_entry(bucket, Key("absent"))
        assert bucket == [(Key("a"), 7), (Key("c"), 9)]
        """),
    ),
    Question(
        "hash-rehash-buckets", "Hash maps", "step", "Redistribute entries into new buckets",
        "Write rehash_buckets(buckets, bucket_count). Return a new list of "
        "distinct bucket lists with the requested positive count. Visit each old "
        "entry in bucket order and append it to the new bucket at "
        "hash(key) % bucket_count. Preserve the old buckets.",
        "rehash_buckets([[(4, 'a')], [(1, 'b'), (7, 'c')]], 3) -> [[], [(4, 'a'), (1, 'b'), (7, 'c')], []]",
        """
        buckets = [[(4, "a")], [(1, "b"), (7, "c")]]
        result = rehash_buckets(buckets, 3)
        assert result == [[], [(4, "a"), (1, "b"), (7, "c")], []], result
        assert len({id(bucket) for bucket in result}) == 3
        assert buckets == [[(4, "a")], [(1, "b"), (7, "c")]]
        assert rehash_buckets([[], []], 1) == [[]]
        assert rehash_buckets([[(4, "a"), (7, "b")]], 2) == [[(4, "a")], [(7, "b")]]
        """,
    ),
    Question(
        "hash-map-class", "Hash maps", "implement", "Implement a fixed-capacity hash map",
        "Write HashMap(bucket_count) for a positive number of buckets. "
        "Use separate chaining with a list of buckets. Support put(key, value), "
        "which inserts or replaces and returns None, get(key, default=None), "
        "pop(key), key in table, and len(table). pop removes the key and returns "
        "its value or raises KeyError. Keep the number of buckets fixed and use "
        "the bucket lists as the key-value store.",
        """
        table = HashMap(3)
        table.put(1, 'first')
        table.put(4, 'second')
        table.get(4) -> 'second'
        len(table) -> 2
        """,
        HASH_MAP_CHECKS,
    ),
    Question(
        "resizable-hash-map", "Hash maps", "implement", "Add explicit resizing to a hash map",
        "Write HashMap(bucket_count) with separate chaining, put(key, value) "
        "returning None, get(key, default=None), pop(key) raising KeyError when "
        "absent, key in table, and len(table). Add resize(bucket_count), which "
        "rehashes entries into the new positive bucket count and returns None. "
        "Expose the current capacity as table.bucket_count.",
        """
        table = HashMap(3)
        table.put(4, 'value')
        table.resize(8) -> None
        table.bucket_count -> 8
        table.get(4) -> 'value'
        """,
        HASH_MAP_CHECKS + dedent("""
        table = HashMap(3)
        values = {1: "a", 4: None, 8: "c", -7: "d", Key("equal by value"): "e"}
        for key, value in values.items():
            table.put(key, value)
        for capacity in (1, 8, 2):
            assert table.resize(capacity) is None and table.bucket_count == capacity
            assert len(table) == len(values)
            for key, value in values.items():
                assert key in table and table.get(key, "missing") == value, (capacity, key)
        assert table.pop(Key("equal by value")) == "e"
        assert table.get(Key("equal by value"), 10) == 10
        table.put(4, "updated")
        assert len(table) == 4 and table.get(4) == "updated"
        """),
    ),
    *GRAPH_QUESTIONS,
    Question(
        "window-sums", "Bridge exercises", "combine", "Combine sliding windows and prefix sums",
        "Write window_sums(items, width). Build a prefix sum once and return "
        "the total for each contiguous window of the given positive width. "
        "Return an empty list if the width exceeds the input length.",
        "window_sums([3, -1, 4, 2], 2) -> [2, 3, 6]",
        """
        assert window_sums([], 1) == []
        assert window_sums([3], 2) == []
        assert window_sums([3, -1, 4, 2], 2) == [2, 3, 6]
        assert window_sums([3, -1], 1) == [3, -1]
        assert window_sums([3, -1], 2) == [2]
        """,
    ),
    Question(
        "stack-reverse", "Bridge exercises", "combine", "Use a stack to reverse values",
        "Write reverse_with_stack(items). Push each value onto a list-backed "
        "stack, then pop values into a new result list. Return it and preserve "
        "the input list.",
        "reverse_with_stack([3, 7, 5]) -> [5, 7, 3]",
        """
        assert reverse_with_stack([]) == []
        items = [3, 7, 5]
        assert reverse_with_stack(items) == [5, 7, 3] and items == [3, 7, 5]
        assert reverse_with_stack([None, None, 3]) == [3, None, None]
        """,
    ),
    Question(
        "frequency-table", "Bridge exercises", "combine", "Count values with a map",
        "Write frequencies(items) for a list of hashable values. Use a dict "
        "to keep one running count per value. Return the dict.",
        "frequencies(['red', 'blue', 'red']) -> {'red': 2, 'blue': 1}",
        """
        assert frequencies([]) == {}
        assert frequencies(["red", "blue", "red"]) == {"red": 2, "blue": 1}
        assert frequencies([None, (1, 2), None]) == {None: 2, (1, 2): 1}
        """,
    ),
    Question(
        "first-repeat", "Bridge exercises", "combine", "Remember values already seen",
        "Write first_repeat_index(items) for a list of hashable values. Use a "
        "set of seen values and scan from left to right. Return the index of "
        "the first value you encounter a second time, or -1.",
        "first_repeat_index(['a', 'b', 'b', 'a']) -> 2",
        """
        assert first_repeat_index([]) == -1
        assert first_repeat_index(["a", "b", "b", "a"]) == 2
        assert first_repeat_index([None, None]) == 1
        assert first_repeat_index([3, 6, 9]) == -1
        """,
    ),
    Question(
        "same-frequencies", "Bridge exercises", "combine", "Compare two frequency tables",
        "Write same_frequencies(left, right) for lists of hashable values. "
        "Return True when both lists contain the same number of occurrences "
        "of every value, regardless of order. Use counts in a dict.",
        "same_frequencies([2, 1, 2], [2, 2, 1]) -> True",
        """
        assert same_frequencies([], []) is True
        assert same_frequencies([2, 1, 2], [2, 2, 1]) is True
        assert same_frequencies([2, 1, 2], [2, 1, 1]) is False
        assert same_frequencies([1], [1, 2]) is False
        assert same_frequencies([None, (1, 2)], [(1, 2), None]) is True
        """,
    ),
    *PATTERN_QUESTIONS,
    *ADVANCED_STRUCTURE_QUESTIONS,
    *BALANCED_TREE_QUESTIONS,
    *CONTEST_GRAPH_QUESTIONS,
    *CONTEST_TOOLKIT_QUESTIONS,
    *DP_QUESTIONS,
)


if __name__ == "__main__":
    from argparse import ArgumentParser
    from random import choice

    parser = ArgumentParser(description="Browse the Python practice questions.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("question", nargs="?", metavar="QUESTION", choices=[question.id for question in QUESTIONS])
    mode.add_argument("--random", action="store_true", help="show one random question")
    args = parser.parse_args()
    if args.question or args.random:
        if args.random:
            question = choice(QUESTIONS)
            print(f"{question.id} ({question.topic})\n")
        else:
            question = next(question for question in QUESTIONS if question.id == args.question)
        print(f"{question.title}\n\n{question.prompt}\n\n{question.example}")
        if question.provided_code:
            print(f"\nProvided Python code\n\n{question.provided_code}")
    else:
        current_topic = None
        for question in QUESTIONS:
            if question.topic != current_topic:
                current_topic = question.topic
                print(f"\n{current_topic}")
            print(f"  {question.id:<27} {question.title} [{question.level}]")
