"""Range queries, number theory, bit patterns, and string matching."""

from question_model import Question


CONTEST_TOOLKIT_QUESTIONS = (
    Question(
        "fenwick-index-walks", "Range query structures", "step", "Walk Fenwick parents and update ancestors",
        "Write prefix_indices(index) and update_indices(index, size) "
        "for one-based Fenwick indices. Prefix walks down by subtracting "
        "the lowest set bit until zero. Update walks up by adding it "
        "until passing size. Return visited indices in order. Prefix "
        "may start at zero, and update starts between one and size.",
        "prefix_indices(13) -> [13, 12, 8]",
        """
        assert prefix_indices(0) == []
        assert prefix_indices(13) == [13, 12, 8]
        assert update_indices(3, 16) == [3, 4, 8, 16]
        assert update_indices(8, 10) == [8]
        """,
    ),
    Question(
        "fenwick-sums", "Range query structures", "implement", "Implement point updates and prefix sums",
        "Write Fenwick(size), initially zero. add(index, delta) updates "
        "a zero-based index. prefix(end) sums [0, end). range_sum(left, "
        "right) sums [left, right). Use an internal Fenwick tree so "
        "updates and queries take O(log size). Bounds are valid.",
        "tree = Fenwick(5); tree.add(1, 7); tree.range_sum(1, 3) -> 7",
        """
        from random import Random

        assert Fenwick(0).range_sum(0, 0) == 0
        tree, rng = Fenwick(31), Random(98)
        expected = [0] * 31
        for _ in range(180):
            index, value = rng.randrange(31), rng.randrange(-10, 11)
            tree.add(index, value)
            expected[index] += value
            left, right = sorted((rng.randrange(32), rng.randrange(32)))
            assert tree.prefix(right) == sum(expected[:right])
            assert tree.range_sum(left, right) == sum(expected[left:right])
        """,
    ),
    Question(
        "segment-tree-min", "Range query structures", "implement", "Build a segment tree with point assignment",
        "Write SegmentMin(items) for a nonempty list of integers. "
        "set(index, value) replaces one value. minimum(left, right) "
        "returns the minimum in the valid, nonempty half-open range "
        "[left, right). Use a segment tree with logarithmic updates and "
        "queries. Preserve the original input list.",
        "tree = SegmentMin([3, -2, 8]); tree.minimum(0, 2) -> -2",
        """
        from random import Random

        rng = Random(4)
        original = [rng.randrange(-50, 51) for _ in range(37)]
        before = original.copy()
        expected = original.copy()
        tree = SegmentMin(original)
        for _ in range(180):
            index, value = rng.randrange(37), rng.randrange(-100, 101)
            tree.set(index, value)
            expected[index] = value
            left = rng.randrange(37)
            right = rng.randrange(left + 1, 38)
            assert tree.minimum(left, right) == min(expected[left:right])
        assert original == before
        single = SegmentMin([10**30])
        assert single.minimum(0, 1) == 10**30
        """,
    ),
    Question(
        "lazy-segment-sums", "Range query structures", "combine", "Delay updates until a segment needs to split",
        "Write RangeAddSum(items), a lazy segment tree over a nonempty "
        "integer list. add(left, right, delta) adds to the valid half-open "
        "range. total(left, right) returns its sum. Empty updates do "
        "nothing and empty queries return zero. Both operations must "
        "take O(log n). Preserve the original list.",
        "tree = RangeAddSum([3, -2, 8]); tree.add(1, 3, 4); tree.total(0, 3) -> 17",
        """
        from random import Random

        rng = Random(43)
        original = [rng.randrange(-4, 5) for _ in range(25)]
        expected = original.copy()
        before = original.copy()
        tree = RangeAddSum(original)
        tree.add(0, 25, -8)
        expected = [value - 8 for value in expected]
        for _ in range(210):
            left, right = sorted((rng.randrange(26), rng.randrange(26)))
            delta = rng.randrange(-30, 31)
            tree.add(left, right, delta)
            for index in range(left, right):
                expected[index] += delta
            a, b = sorted((rng.randrange(26), rng.randrange(26)))
            assert tree.total(a, b) == sum(expected[a:b]), (a, b)
        assert tree.total(0, 25) == sum(expected) and tree.total(2, 2) == 0
        assert original == before
        """,
    ),
    Question(
        "sparse-table-min", "Range query structures", "implement", "Combine two overlapping power-of-two blocks",
        "Write SparseMin(items) for a nonempty static list. Precompute "
        "minimums of power-of-two blocks. minimum(left, right) returns "
        "the minimum of the valid nonempty half-open range in O(1), "
        "after O(n log n) preprocessing.",
        "SparseMin([9, 3, 7, 1, 8]).minimum(1, 4) -> 1",
        """
        for items in ([3], [9, 3, 7, 1, 8], list(range(20, -1, -1)), [5, -1, -1, 7, 0, 2]):
            table = SparseMin(items)
            for left in range(len(items)):
                for right in range(left + 1, len(items) + 1):
                    assert table.minimum(left, right) == min(items[left:right]), (left, right)
        """,
    ),
    Question(
        "offline-range-thresholds", "Range query structures", "combine", "Combine a sorted sweep with a Fenwick tree",
        "Write counts_at_most(items, queries). For each (left, right, "
        "threshold), count items at most threshold in the valid "
        "half-open range [left, right). Return results in input query "
        "order. Process queries offline by threshold with a Fenwick "
        "tree. Preserve both inputs.",
        "counts_at_most([5, 2, 5, -1], [(0, 4, 2), (0, 3, 5)]) -> [2, 3]",
        """
        from random import Random

        assert counts_at_most([], [(0, 0, 4)]) == [0]
        assert counts_at_most([5, 2, 5, -1], [(0, 4, 2), (0, 3, 5)]) == [2, 3]
        rng = Random(15)
        items = [rng.randrange(-10, 11) for _ in range(40)]
        queries = [(left, right, rng.randrange(-12, 13)) for left in range(40) for right in range(left, 41)]
        before_items, before_queries = items.copy(), queries.copy()
        expected = [sum(value <= threshold for value in items[left:right]) for left, right, threshold in queries]
        assert counts_at_most(items, queries) == expected
        assert items == before_items and queries == before_queries
        """,
    ),
    Question(
        "euclidean-gcd", "Number theory", "step", "Reduce a pair by taking the remainder",
        "Write gcd(a, b) for integers of either sign. Use Euclid's "
        "remainder loop and return a nonnegative result. gcd(0, 0) is zero.",
        "gcd(-42, 30) -> 6",
        """
        for a, b, expected in ((0, 0, 0), (0, -7, 7), (-42, 30, 6), (17, 31, 1), (10**12, 10**8, 10**8)):
            assert gcd(a, b) == expected, (a, b)
        """,
    ),
    Question(
        "extended-euclid", "Number theory", "implement", "Carry coefficients with the Euclidean reductions",
        "Write extended_gcd(a, b), returning (g, x, y) with g equal "
        "to the nonnegative gcd and a*x + b*y == g. Inputs are "
        "integers, including zero and negatives.",
        "extended_gcd(30, 18) may return (6, -1, 2)",
        """
        from math import gcd

        for a, b in ((0, 0), (0, -7), (-19, 0), (30, 18), (-30, 18), (30, -18), (55, 89)):
            g, x, y = extended_gcd(a, b)
            assert g == gcd(a, b) and a * x + b * y == g, (a, b, g, x, y)
        """,
    ),
    Question(
        "modular-power", "Number theory", "step", "Square the base and consume one exponent bit",
        "Write mod_pow(base, exponent, modulus). Exponent is "
        "nonnegative and modulus positive. Use repeated squaring to "
        "compute the result in O(log(exponent + 1)) time.",
        "mod_pow(7, 5, 13) -> 11",
        """
        for base, exponent, modulus in ((7, 5, 13), (-5, 9, 17), (0, 0, 5), (8, 1, 1), (12, 10**12 + 7, 998244353)):
            assert mod_pow(base, exponent, modulus) == pow(base, exponent, modulus)
        """,
    ),
    Question(
        "prime-sieve", "Number theory", "implement", "Mark composite multiples from each surviving prime",
        "Write primes_up_to(limit). Use the sieve of Eratosthenes "
        "to return every prime <= the nonnegative limit in increasing order.",
        "primes_up_to(11) -> [2, 3, 5, 7, 11]",
        """
        assert primes_up_to(0) == primes_up_to(1) == []
        assert primes_up_to(2) == [2]
        assert primes_up_to(11) == [2, 3, 5, 7, 11]
        assert primes_up_to(49)[-3:] == [41, 43, 47]
        assert len(primes_up_to(10000)) == 1229
        """,
    ),
    Question(
        "prime-factor-exponents", "Number theory", "implement", "Divide out each prime factor before moving on",
        "Write factor_exponents(n) for a positive integer. Use trial "
        "division up to the square root of the remaining value and "
        "return a dict mapping prime factors to exponents.",
        "factor_exponents(360) -> {2: 3, 3: 2, 5: 1}",
        """
        assert factor_exponents(1) == {}
        assert factor_exponents(97) == {97: 1}
        assert factor_exponents(360) == {2: 3, 3: 2, 5: 1}
        assert factor_exponents(2**6 * 101**2) == {2: 6, 101: 2}
        """,
    ),
    Question(
        "choose-mod-prime", "Number theory", "combine", "Precompute factorials and inverse factorials",
        "Write Binomial(limit, prime), with 0 <= limit < prime. "
        "Precompute factorials and inverse factorials modulo prime. "
        "choose(n, k) returns C(n, k) modulo prime in O(1), with "
        "0 <= n <= limit. Return zero if k is outside [0, n].",
        "Binomial(12, 101).choose(8, 4) -> 70",
        """
        from math import comb

        for limit, prime in ((0, 2), (12, 101), (52, 998244353), (12, 13)):
            table = Binomial(limit, prime)
            for n in range(limit + 1):
                for k in range(-1, n + 2):
                    expected = comb(n, k) % prime if 0 <= k <= n else 0
                    assert table.choose(n, k) == expected, (n, k, prime)
        """,
    ),
    Question(
        "xor-prefix-ranges", "Bits and masks", "combine", "Cancel matching prefixes with XOR",
        "Write range_xors(items, queries). Build prefix XORs once. "
        "Return the XOR of each valid half-open range [left, right) "
        "in query order. Empty ranges have XOR zero.",
        "range_xors([5, 3, 5], [(0, 3), (1, 3), (1, 1)]) -> [3, 6, 0]",
        """
        assert range_xors([], [(0, 0)]) == [0]
        assert range_xors([5, 3, 5], [(0, 3), (1, 3), (1, 1)]) == [3, 6, 0]
        assert range_xors([3, 3, 7], [(0, 2), (2, 3)]) == [0, 7]
        """,
    ),
    Question(
        "mask-set-indices", "Bits and masks", "step", "Visit only set bits",
        "Write bit_indices(mask) for a nonnegative integer. Return "
        "indices of the set bits from least to most significant. Use "
        "a bit loop that makes one iteration per set bit.",
        "bit_indices(22) -> [1, 2, 4]",
        """
        assert bit_indices(0) == []
        assert bit_indices(22) == [1, 2, 4]
        assert bit_indices((1 << 500) | 1) == [0, 500]
        """,
    ),
    Question(
        "enumerate-submasks", "Bits and masks", "implement", "Clear to the next smaller submask",
        "Write submasks(mask). Return all nonnegative submasks in "
        "decreasing order, including mask and zero. Use time proportional "
        "to the number of submasks.",
        "submasks(10) -> [10, 8, 2, 0]",
        """
        assert submasks(0) == [0]
        assert submasks(10) == [10, 8, 2, 0]
        assert submasks(7) == list(range(7, -1, -1))
        assert submasks((1 << 24) | 1) == [(1 << 24) | 1, 1 << 24, 1, 0]
        """,
    ),
    Question(
        "all-mask-sums", "Bits and masks", "combine", "Reuse the sum with one bit removed",
        "Write mask_sums(items). For each mask in [0, 2**n), return "
        "the sum of items whose index bits are set. Reuse a smaller "
        "mask's sum so work is O(2**n).",
        "mask_sums([2, 7]) -> [0, 2, 7, 9]",
        """
        assert mask_sums([]) == [0]
        assert mask_sums([2, 7]) == [0, 2, 7, 9]
        assert mask_sums([2, -3, 5]) == [0, 2, -3, -1, 5, 7, 2, 4]
        """,
    ),
    Question(
        "string-prefix-function", "String algorithms", "implement", "Fall back through shorter matching borders",
        "Write prefix_function(text). Return the length of the "
        "longest proper prefix that is also a suffix ending at each "
        "position. Use the linear-time prefix function algorithm.",
        "prefix_function('ababa') -> [0, 0, 1, 2, 3]",
        """
        assert prefix_function("") == []
        assert prefix_function("ababa") == [0, 0, 1, 2, 3]
        assert prefix_function("aaaa") == [0, 1, 2, 3]
        assert prefix_function("aabaaab") == [0, 1, 0, 1, 2, 2, 3]
        """,
    ),
    Question(
        "kmp-overlapping-matches", "String algorithms", "combine", "Resume from a border after each match",
        "Write find_matches(text, pattern). Use KMP to return the "
        "start indices of all matches, including overlaps. The "
        "empty pattern matches at every boundary, including the end.",
        "find_matches('aaaaa', 'aaa') -> [0, 1, 2]",
        """
        assert find_matches("", "") == [0]
        assert find_matches("abc", "") == [0, 1, 2, 3]
        assert find_matches("aaaaa", "aaa") == [0, 1, 2]
        assert find_matches("a#b#a#b", "a#b") == [0, 4]
        assert find_matches("ababcabc", "abc") == [2, 5]
        assert find_matches("abc", "abcd") == []
        """,
    ),
    Question(
        "string-z-function", "String algorithms", "implement", "Reuse a known prefix-matching window",
        "Write z_function(text). At position i > 0 store the length "
        "of the longest match between text and text[i:]. Set the first "
        "entry to zero. Reuse the rightmost known match to run in linear time.",
        "z_function('ababa') -> [0, 0, 3, 0, 1]",
        """
        assert z_function("") == []
        assert z_function("a") == [0]
        assert z_function("ababa") == [0, 0, 3, 0, 1]
        assert z_function("aaaaa") == [0, 4, 3, 2, 1]
        assert z_function("aabaaab") == [0, 1, 0, 2, 3, 1, 0]
        """,
    ),
    Question(
        "substring-rolling-hash", "String algorithms", "combine", "Remove the contribution of an earlier hash prefix",
        "Write RollingHash(text, base, modulus) for a positive modulus. "
        "Precompute hashes and base powers so part(left, right) returns "
        "the polynomial hash of text[left:right] in O(1). Starting at "
        "zero, each character updates h to (h*base + ord(char)) modulo modulus.",
        "RollingHash('abc', 31, 101).part(1, 3) -> 6",
        """
        for text, base, modulus in (("", 31, 101), ("abc", 31, 101), ("abΩab", 19, 997), ("xyz", 3, 1)):
            table = RollingHash(text, base, modulus)
            for left in range(len(text) + 1):
                for right in range(left, len(text) + 1):
                    expected = 0
                    for char in text[left:right]:
                        expected = (expected * base + ord(char)) % modulus
                    assert table.part(left, right) == expected, (text, left, right)
        """,
    ),
    Question(
        "point-orientation", "Geometry", "step", "Use the sign of a cross product",
        "Write turn(a, b, c) for three integer coordinate pairs. Return "
        "1 for a counterclockwise turn from a through b to c, -1 for "
        "clockwise, and zero if collinear. Use integer arithmetic.",
        "turn((0, 0), (3, 0), (2, 4)) -> 1",
        """
        assert turn((0, 0), (3, 0), (2, 4)) == 1
        assert turn((0, 0), (2, 4), (3, 0)) == -1
        assert turn((1, 1), (1, 1), (3, 2)) == 0
        assert turn((0, 0), (10**18, 10**18 - 1), (10**18 + 1, 10**18)) == 1
        """,
    ),
    Question(
        "polygon-double-area", "Geometry", "combine", "Accumulate cross products around a closed boundary",
        "Write twice_area(points) using the shoelace formula. Points "
        "are integer-coordinate vertices of a simple polygon in boundary "
        "order, with the closing edge implicit. Return twice the "
        "nonnegative area as an integer. Fewer than three points give zero.",
        "twice_area([(0, 0), (3, 0), (0, 1)]) -> 3",
        """
        assert twice_area([]) == twice_area([(0, 0), (1, 2)]) == 0
        assert twice_area([(0, 0), (3, 0), (0, 1)]) == 3
        assert twice_area([(0, 1), (3, 0), (0, 0)]) == 3
        assert twice_area([(-1, 0), (2, 0), (2, 4), (-1, 4)]) == 24
        """,
    ),
)
