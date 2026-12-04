"""Reusable grading cases and scaffolds for the Python question bank."""

from textwrap import dedent


def in_place_sort_checks(function_name):
    return dedent(f"""
        for original in ([], [4], [1, 2, 3], [3, 2, 1], [3, -1, 3, 0, 2]):
            items = original.copy()
            result = {function_name}(items)
            assert result is None, ("expected an in-place sort returning None", result)
            assert items == sorted(original), (original, items)
    """)


MERGE = dedent("""
    def merge(left, right):
        result = []
        i = j = 0
        while i < len(left) and j < len(right):
            if left[i] <= right[j]:
                result.append(left[i])
                i += 1
            else:
                result.append(right[j])
                j += 1
        return result + left[i:] + right[j:]
""")

LIST_PARTITION = dedent("""
    import random

    def partition(items):
        pivot_index = random.randint(0, len(items) - 1)
        pivot = items[pivot_index]
        smaller = []
        rest = []
        for index, value in enumerate(items):
            if index != pivot_index:
                if value < pivot:
                    smaller.append(value)
                else:
                    rest.append(value)
        return smaller, rest, pivot
""")

LIST_PARTITION_CHECKS = dedent("""
    from unittest.mock import patch

    for original in ([7], [9, 3, 1, 3, 8], [1, 2, 3], [5, 5, 5]):
        for index, pivot in enumerate(original):
            items = original.copy()
            with patch("random.randint", return_value=index) as pick:
                smaller, rest, actual_pivot = partition(items)
                pick.assert_called_once_with(0, len(items) - 1)
            remaining = original[:index] + original[index + 1:]
            assert actual_pivot == pivot, (original, index, actual_pivot)
            assert smaller == [value for value in remaining if value < pivot], (original, index, smaller)
            assert rest == [value for value in remaining if value >= pivot], (original, index, rest)
            assert items == original, ("input was changed", original, items)
""")

INWARD_PARTITION = dedent("""
    import random

    def partition(items, low, high):
        pivot = items[random.randint(low, high)]
        left, right = low, high
        while left <= right:
            while items[left] < pivot:
                left += 1
            while items[right] > pivot:
                right -= 1
            if left <= right:
                items[left], items[right] = items[right], items[left]
                left += 1
                right -= 1
        return right, left
""")

INWARD_PARTITION_CHECKS = dedent("""
    from unittest.mock import patch

    for original, low, high in (
        ([9], 0, 0), ([1, 2], 0, 1), ([2, 1], 0, 1),
        ([100, 6, 3, 5, 1, 4, 2, -100], 1, 6),
        ([3, 1, 3, 2], 0, 3), ([4, 4, 4, 4], 0, 3),
    ):
        for index in range(low, high + 1):
            items = original.copy()
            pivot = original[index]
            with patch("random.randint", return_value=index) as pick:
                left_end, right_start = partition(items, low, high)
                pick.assert_called_once_with(low, high)
            assert low - 1 <= left_end < high, (original, index, left_end)
            assert low < right_start <= high + 1, (original, index, right_start)
            assert right_start - left_end in (1, 2), (left_end, right_start)
            assert all(value <= pivot for value in items[low:left_end + 1]), (pivot, items)
            assert all(value == pivot for value in items[left_end + 1:right_start]), (pivot, items)
            assert all(value >= pivot for value in items[right_start:high + 1]), (pivot, items)
            assert sorted(items[low:high + 1]) == sorted(original[low:high + 1]), (original, items)
            assert items[:low] == original[:low] and items[high + 1:] == original[high + 1:], items
""")

LIST_QUICKSORT_CHECKS = dedent("""
    from collections import Counter
    from unittest.mock import patch

    original_partition = partition
    calls = []

    def tracked_partition(items):
        assert len(items) > 1, ("partition called on a base case", items)
        calls.append(tuple(items))
        return original_partition(items)

    def expected_partitions(items):
        if len(items) < 2:
            return []
        pivot = items[0]
        smaller = [value for value in items[1:] if value < pivot]
        rest = [value for value in items[1:] if value >= pivot]
        return [tuple(items)] + expected_partitions(smaller) + expected_partitions(rest)

    partition = tracked_partition
    for original in ([], [4], [5, -1, 3, 3, 2], [3, 2, 1], [1, 2, 3], [2, 2, 2]):
        items = original.copy()
        calls.clear()
        with patch("random.randint", side_effect=lambda low, high: low):
            result = quicksort(items)
        assert result == sorted(original), (original, result)
        assert items == original, ("input was changed", original, items)
        assert Counter(calls) == Counter(expected_partitions(original)), ("expected one partition per nontrivial range", original, calls)
    partition = original_partition
""")

INWARD_QUICKSORT_CHECKS = dedent("""
    from unittest.mock import patch

    original_partition = partition
    calls = []
    expected_calls = []

    def tracked_partition(items, low, high):
        assert low < high, ("partition called on a base case", low, high)
        calls.append((low, high))
        left_end, right_start = original_partition(items, low, high)
        if low < left_end:
            expected_calls.append((low, left_end))
        if right_start < high:
            expected_calls.append((right_start, high))
        return left_end, right_start

    partition = tracked_partition
    for original, low, high in (
        ([], 0, -1), ([7], 0, 0), ([2, 1], 0, 1),
        ([1, 2, 3, 4], 0, 3), ([4, 3, 2, 1], 0, 3),
        ([5, 5, 5, 5], 0, 3), ([9, 3, 0, 3, -1, 8], 1, 4),
    ):
        for endpoint in (0, 1):
            items = original.copy()
            calls.clear()
            expected_calls[:] = [(low, high)] if low < high else []
            with patch("random.randint", side_effect=lambda a, b: (a, b)[endpoint]) as pick:
                result = quicksort(items, low, high)
            expected = original[:low] + sorted(original[low:high + 1]) + original[high + 1:]
            assert result is None and items == expected, (original, low, high, result, items)
            assert [call.args for call in pick.call_args_list] == calls, ("expected one random pivot per partition", calls)
            assert sorted(calls) == sorted(expected_calls), ("expected one partition per nontrivial range", original, calls)
    partition = original_partition
""")

NODE = dedent("""
    class Node:
        def __init__(self, value, next=None):
            self.value = value
            self.next = next
""")

COLLIDING_KEY = dedent("""
    class Key:
        def __init__(self, value):
            self.value = value

        def __eq__(self, other):
            return isinstance(other, Key) and self.value == other.value

        def __hash__(self):
            return -9
""")

HASH_MAP_CHECKS = COLLIDING_KEY + dedent("""
    table = HashMap(3)
    first, second, absent = Key("first"), Key("second"), Key("absent")
    assert len(table) == 0 and absent not in table
    assert table.get(absent) is None and table.get(absent, 27) == 27
    assert table.put(first, None) is None
    table.put(second, "second value")
    assert len(table) == 2 and first in table and second in table
    assert table.get(Key("first"), 27) is None
    table.put(Key("first"), "updated")
    assert len(table) == 2 and table.get(first) == "updated"
    assert table.pop(first) == "updated"
    assert first not in table and second in table and len(table) == 1
    assert table.pop(second) == "second value" and len(table) == 0
    try:
        table.pop(first)
    except KeyError:
        pass
    else:
        raise AssertionError("pop must raise KeyError for a missing key")
""")
