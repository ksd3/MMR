"""Drills for deques, heaps, disjoint sets, trees, and tries."""

from textwrap import dedent

from question_model import Question


TREE_NODE = dedent("""
    class TreeNode:
        def __init__(self, key, left=None, right=None):
            self.key = key
            self.left = left
            self.right = right
""")


ADVANCED_STRUCTURE_QUESTIONS = (
    Question(
        "declare-deque", "Deques", "step", "Declare a deque and use both ends",
        "Write declare_deque(). Use collections.deque. Start with 2 and 3 "
        "in order. Add 1 at the left and 4 at the right, then return the deque.",
        "declare_deque()[0] -> 1",
        """
        from collections import deque

        first, second = declare_deque(), declare_deque()
        assert isinstance(first, deque) and list(first) == [1, 2, 3, 4]
        assert first is not second and first == second
        """,
    ),
    Question(
        "deque-operations", "Deques", "step", "Translate operations to deque endpoints",
        "Write deque_output(operations). Start empty and apply (operation, value) "
        "pairs. Operation is 'append', 'appendleft', 'pop', or 'popleft'. "
        "The value is ignored on removals, which are all valid. Return "
        "the removed values in operation order.",
        "deque_output([('append', 7), ('appendleft', 2), ('pop', None)]) -> [7]",
        """
        assert deque_output([]) == []
        assert deque_output([("append", 7), ("appendleft", 2), ("pop", None)]) == [7]
        assert deque_output([("appendleft", None), ("append", 2), ("popleft", 8), ("pop", None)]) == [None, 2]
        """,
    ),
    Question(
        "validate-deque-trace", "Deques", "implement", "Check a deque's operation trace",
        "Write valid_deque_trace(events). Start empty. Events are a list of "
        "two-tuples. 'append' and 'appendleft' add the given value. 'pop' and "
        "'popleft' give the expected removed value. Reject malformed events, "
        "unknown operations, underflow, and mismatches. Leftover values are allowed.",
        "valid_deque_trace([('append', 7), ('appendleft', 2), ('popleft', 7)]) -> False",
        """
        assert valid_deque_trace([]) is True
        trace = [("append", 7), ("appendleft", 2), ("popleft", 2), ("append", None), ("pop", None)]
        assert valid_deque_trace(trace) is True
        for invalid in (
            None, (), [("pop", None)], [("unknown", 1)], [["append", 1]],
            [("append", 7), ("appendleft", 2), ("popleft", 7)],
            [("append", 7), ("appendleft", 2), ("pop", 2)],
        ):
            assert valid_deque_trace(invalid) is False, invalid
        """,
    ),
    Question(
        "ring-deque", "Deques", "implement", "Implement a fixed-capacity circular deque",
        "Write RingDeque(capacity) for a positive capacity. Use a fixed-size "
        "list and wrap indices around its ends. append and appendleft return "
        "None or raise OverflowError when full. pop and popleft return the "
        "removed value or raise IndexError when empty. Support len(deque). "
        "Each operation must be O(1), and None is a valid stored value.",
        """
        queue = RingDeque(2)
        queue.append(9)
        queue.appendleft(3)
        queue.popleft() -> 3
        """,
        """
        from collections import deque
        from random import Random
        from unittest import TestCase

        rng = Random(94)
        for capacity in (1, 2, 7):
            queue, reference = RingDeque(capacity), deque()
            other = RingDeque(capacity)
            for _ in range(350):
                action = rng.choice(("append", "appendleft", "pop", "popleft"))
                actual, expected = getattr(queue, action), getattr(reference, action)
                if action.startswith("append"):
                    value = rng.choice((None, -1, 7, 12))
                    if len(reference) == capacity:
                        with TestCase().assertRaises(OverflowError):
                            actual(value)
                    else:
                        assert actual(value) is expected(value) is None
                elif reference:
                    assert actual() == expected(), (action, capacity)
                else:
                    with TestCase().assertRaises(IndexError):
                        actual()
                assert len(queue) == len(reference) and len(other) == 0
        """,
    ),
    Question(
        "declare-min-heap", "Heaps", "step", "Build a min-heap from a list",
        "Write declare_heap(). Put 7, -2, 4, and 7 into a fresh list and "
        "turn it into a min-heap with heapq.heapify. Return the heap list.",
        "declare_heap()[0] -> -2",
        """
        from heapq import heappop

        heap, other = declare_heap(), declare_heap()
        assert isinstance(heap, list) and heap is not other
        assert len(heap) == len(other) == 4
        assert all(heap[(i - 1) // 2] <= heap[i] for i in range(1, len(heap))), heap
        assert [heappop(heap) for _ in range(4)] == [-2, 4, 7, 7]
        assert len(other) == 4
        """,
    ),
    Question(
        "validate-min-heap", "Heaps", "step", "Check a heap's local ordering invariant",
        "Write is_min_heap(value). Return True for a list of integers in "
        "which every parent is at most either of its children. Children of "
        "index i are at 2*i+1 and 2*i+2 when present. Equal keys and an "
        "empty list are valid. Reject booleans and malformed values.",
        "is_min_heap([1, 5, 3, 8, 6]) -> True",
        """
        for value in ([], [7], [1, 5, 3, 8, 6], [-2, -2, -1, 0], [1, 3]):
            assert is_min_heap(value) is True, value
        for value in (None, (1, 2), [[1]], [False], [1, 0], [1, 5, 3, 4], [1, 4, 2, 4, 3]):
            assert is_min_heap(value) is False, value
        """,
    ),
    Question(
        "min-heap-sift-down", "Heaps", "step", "Restore heap order below one index",
        "Write sift_down(heap, index). The subtrees of index's children "
        "already satisfy min-heap order. Move the item down by swapping "
        "with the smaller child when necessary. Favor the left child on "
        "ties, mutate the heap, and return None.",
        """
        heap = [9, 2, 3, 4, 5]
        sift_down(heap, 0) -> None
        heap -> [2, 4, 3, 9, 5]
        """,
        """
        for initial, index, expected in (
            ([9, 2, 3, 4, 5], 0, [2, 4, 3, 9, 5]),
            ([1, 9, 3, 5], 1, [1, 5, 3, 9]),
            ([8, 2, 2], 0, [2, 8, 2]),
            ([1, 2], 1, [1, 2]),
        ):
            heap = initial.copy()
            assert sift_down(heap, index) is None and heap == expected, (initial, heap)
        """,
    ),
    Question(
        "heapify-bottom-up", "Heaps", "implement", "Build a heap bottom-up",
        "Write heapify(items). Transform the given list into a min-heap in "
        "place. Sift down from each non-leaf starting at the last one. "
        "Preserve the multiset, use O(n) time, and return None.",
        "items = [9, 2, 3, 4, 5]; heapify(items); items[0] -> 2",
        """
        from random import Random

        rng = Random(11)
        for values in ([], [3], [9, 2, 3, 4, 5], [rng.randrange(-20, 20) for _ in range(101)]):
            heap = values.copy()
            assert heapify(heap) is None
            assert sorted(heap) == sorted(values)
            assert all(heap[(i - 1) // 2] <= heap[i] for i in range(1, len(heap))), heap
        """,
    ),
    Question(
        "min-heap-class", "Heaps", "implement", "Implement a list-backed min-heap",
        "Write MinHeap(). Support push(value) returning None, peek() "
        "returning the smallest value, pop() removing and returning it, "
        "and len(heap). Peek and pop raise IndexError when empty. Use "
        "sift-up and sift-down on your own list for logarithmic updates.",
        "heap = MinHeap(); heap.push(6); heap.push(2); heap.pop() -> 2",
        """
        import heapq
        from random import Random
        from unittest import TestCase

        heap, other = MinHeap(), MinHeap()
        reference = []
        rng = Random(3)
        for _ in range(240):
            if not reference or rng.randrange(3):
                value = rng.randrange(-8, 9)
                assert heap.push(value) is None
                heapq.heappush(reference, value)
            else:
                assert heap.pop() == heapq.heappop(reference)
            assert len(heap) == len(reference) and len(other) == 0
            if reference:
                assert heap.peek() == reference[0]
        while reference:
            assert heap.pop() == heapq.heappop(reference)
        with TestCase().assertRaises(IndexError):
            heap.pop()
        with TestCase().assertRaises(IndexError):
            heap.peek()
        """,
    ),
    Question(
        "declare-disjoint-sets", "Disjoint sets", "step", "Declare singleton sets",
        "Write singleton_parents(n). Represent n singleton sets as a fresh "
        "parent list, where each vertex 0 through n-1 is its own representative.",
        "singleton_parents(4) -> [0, 1, 2, 3]",
        """
        assert singleton_parents(0) == []
        first, second = singleton_parents(4), singleton_parents(4)
        assert first == second == [0, 1, 2, 3] and first is not second
        """,
    ),
    Question(
        "validate-dsu-parents", "Disjoint sets", "implement", "Recognize a disjoint-set parent forest",
        "Write is_parent_forest(parents). Accept a list of integer indices "
        "in bounds, excluding booleans. Every vertex must eventually reach "
        "a root that points to itself. Return False for longer cycles and "
        "malformed inputs. The empty list is valid. Aim for O(n) time.",
        "is_parent_forest([0, 2, 0, 3]) -> True",
        """
        for parents in ([], [0], [0, 2, 0, 3], [1, 2, 3, 3], [0, 1, 2]):
            assert is_parent_forest(parents) is True, parents
        for parents in (None, (0,), [-1], [1], [False], [1, 0], [0, 2, 3, 1], [0, []]):
            assert is_parent_forest(parents) is False, parents
        """,
    ),
    Question(
        "compress-dsu-path", "Disjoint sets", "implement", "Find a root and compress the whole path",
        "Write find_root(parents, node). Given a valid parent forest and "
        "an in-bounds node, return its root and make each node along the "
        "path point directly to the root. Preserve unrelated parents "
        "and handle chains longer than Python's default recursion limit.",
        """
        parents = [0, 0, 1, 2, 1]
        find_root(parents, 3) -> 0
        parents -> [0, 0, 0, 0, 1]
        """,
        """
        parents = [0, 0, 1, 2, 1, 5]
        assert find_root(parents, 3) == 0 and parents == [0, 0, 0, 0, 1, 5]
        assert find_root(parents, 5) == 5 and parents[-1] == 5
        parents = list(range(1, 2500)) + [2499]
        assert find_root(parents, 0) == 2499 and parents == [2499] * 2500
        """,
    ),
    Question(
        "disjoint-set-class", "Disjoint sets", "implement", "Implement union by size with path compression",
        "Write DisjointSet(n) over vertices 0 through n-1. find(v) returns "
        "its representative. union(a, b) returns True if it joins two "
        "sets and False if they were already joined. size(v) reports its "
        "set size. Store the number of sets in components. Use path "
        "compression and union by size. All supplied indices are valid.",
        "sets = DisjointSet(4); sets.union(0, 3); sets.size(3) -> 2",
        """
        assert DisjointSet(0).components == 0
        sets = DisjointSet(6)
        assert sets.components == 6 and sets.size(1) == 1
        assert sets.union(0, 3) is True and sets.union(2, 4) is True
        assert sets.union(3, 2) is True and sets.union(0, 4) is False
        assert sets.find(0) == sets.find(4) and sets.find(0) != sets.find(5)
        assert sets.size(2) == 4 and sets.components == 3
        assert sets.union(1, 1) is False
        assert sets.union(5, 1) is True and sets.size(1) == 2
        assert sets.components == 2
        """,
    ),
    Question(
        "declare-binary-tree", "Binary trees", "step", "Declare an asymmetric binary tree",
        "Write declare_tree() using the supplied TreeNode. Create a new "
        "root with key 8. Its children have keys 3 on the left and 12 on "
        "the right. Node 3 has only a right child with key 5. All other "
        "child pointers are None. Return the root.",
        "declare_tree().left.right.key -> 5",
        """
        root, other = declare_tree(), declare_tree()
        assert root.key == other.key == 8 and root is not other
        assert root.left.key == 3 and root.left.left is None
        assert root.left.right.key == 5
        assert root.left.right.left is None and root.left.right.right is None
        assert root.right.key == 12 and root.right.left is None and root.right.right is None
        """,
        TREE_NODE,
    ),
    Question(
        "validate-binary-tree", "Binary trees", "implement", "Recognize a tree by node identity",
        "Write is_binary_tree(root) using the supplied TreeNode. Accept "
        "None or a finite tree of nodes. Reject non-node child pointers, "
        "cycles, and the same node reachable along two routes. Equal keys "
        "on distinct nodes are valid. Preserve the links.",
        "is_binary_tree(TreeNode(5, TreeNode(5), TreeNode(5))) -> True",
        """
        assert is_binary_tree(None) is True
        root = TreeNode(5, TreeNode(5), TreeNode(5))
        assert is_binary_tree(root) is True
        shared = TreeNode(7)
        assert is_binary_tree(TreeNode(0, shared, shared)) is False
        assert is_binary_tree(TreeNode(0, TreeNode(1, shared), TreeNode(2, None, shared))) is False
        root.left.right = root
        assert is_binary_tree(root) is False and root.left.right is root
        assert is_binary_tree(TreeNode(5, "broken")) is False
        """,
        TREE_NODE,
    ),
    Question(
        "tree-dfs-orders", "Binary trees", "implement", "Move the visit before, between, and after recursion",
        "Write preorder(root), inorder(root), and postorder(root). Return "
        "keys using the corresponding depth-first order. Each tree is valid "
        "and None gives an empty list. Preserve the links.",
        "inorder(TreeNode(8, TreeNode(3), TreeNode(12))) -> [3, 8, 12]",
        """
        tree = TreeNode(8, TreeNode(3, None, TreeNode(5)), TreeNode(12, TreeNode(9)))
        assert preorder(None) == inorder(None) == postorder(None) == []
        assert preorder(tree) == [8, 3, 5, 12, 9]
        assert inorder(tree) == [3, 5, 8, 9, 12]
        assert postorder(tree) == [5, 3, 9, 12, 8]
        assert preorder(TreeNode(2, TreeNode(2))) == [2, 2]
        """,
        TREE_NODE,
    ),
    Question(
        "tree-height", "Binary trees", "step", "Combine two child results after recursion",
        "Write tree_height(root). Height counts nodes on the longest "
        "root-to-leaf path. An empty tree has height zero. Use a "
        "depth-first traversal to compute it.",
        "tree_height(TreeNode(8, None, TreeNode(12))) -> 2",
        """
        assert tree_height(None) == 0 and tree_height(TreeNode(1)) == 1
        tree = TreeNode(8, TreeNode(3, None, TreeNode(5)), TreeNode(12))
        assert tree_height(tree) == 3
        assert tree_height(TreeNode(0, None, TreeNode(1, None, TreeNode(2)))) == 3
        """,
        TREE_NODE,
    ),
    Question(
        "tree-bfs-levels", "Binary trees", "combine", "Take a queue-size snapshot at each level",
        "Write level_keys(root). Use a breadth-first queue. Return one list "
        "of keys per level, from left to right within the level. Return "
        "[] for an empty tree.",
        "level_keys(TreeNode(8, TreeNode(3), TreeNode(12))) -> [[8], [3, 12]]",
        """
        assert level_keys(None) == []
        tree = TreeNode(8, TreeNode(3, None, TreeNode(5)), TreeNode(12, TreeNode(9)))
        assert level_keys(tree) == [[8], [3, 12], [5, 9]]
        assert level_keys(TreeNode(5, None, TreeNode(5))) == [[5], [5]]
        """,
        TREE_NODE,
    ),
    Question(
        "validate-bst", "Binary trees", "implement", "Carry ancestor bounds through BST validation",
        "Write is_bst(root) for a well-formed binary tree with integer "
        "keys. Every key in a left subtree must be smaller and every "
        "key in a right subtree larger than its ancestor. Reject "
        "duplicates. Accept an empty tree and preserve all nodes.",
        "is_bst(TreeNode(8, TreeNode(3), TreeNode(12, TreeNode(5)))) -> False",
        """
        assert is_bst(None) is True
        assert is_bst(TreeNode(0, TreeNode(-10**30), TreeNode(10**30))) is True
        assert is_bst(TreeNode(8, TreeNode(3), TreeNode(12, TreeNode(5)))) is False
        assert is_bst(TreeNode(8, TreeNode(3, None, TreeNode(10)))) is False
        assert is_bst(TreeNode(8, None, TreeNode(12, TreeNode(8)))) is False
        """,
        TREE_NODE,
    ),
    Question(
        "bst-search-insert", "Binary trees", "implement", "Follow one search branch and attach a leaf",
        "Write bst_find(root, key), returning the matching node or None, "
        "and bst_insert(root, key), returning the root after inserting "
        "the key as a leaf. Skip duplicate keys. Preserve existing "
        "nodes and use the supplied TreeNode.",
        "bst_insert(None, 8).key -> 8",
        """
        root = None
        for key in (8, 3, 12, 5, 9):
            root = bst_insert(root, key)
        assert root.key == 8 and root.left.right.key == 5 and root.right.left.key == 9
        old = root.left.right
        assert bst_insert(root, 5) is root and bst_find(root, 5) is old
        assert bst_find(root, 6) is None and bst_find(None, 8) is None
        assert bst_insert(root, -2) is root and root.left.left.key == -2
        """,
        TREE_NODE,
    ),
    Question(
        "rooted-subtree-sizes", "Rooted trees", "combine", "Pass a parent down and accumulate sizes back up",
        "Write subtree_sizes(graph, root) for a nonempty undirected "
        "tree as an adjacency list. Orient it away from root. Return a "
        "dict of subtree sizes, counting each vertex itself. Use linear time.",
        "subtree_sizes({0: [1, 2], 1: [0], 2: [0]}, 1) -> {0: 2, 1: 3, 2: 1}",
        """
        assert subtree_sizes({0: []}, 0) == {0: 1}
        graph = {0: [1, 2], 1: [0], 2: [0, 3], 3: [2]}
        assert subtree_sizes(graph, 0) == {0: 4, 1: 1, 2: 2, 3: 1}
        assert subtree_sizes(graph, 3) == {0: 2, 1: 1, 2: 3, 3: 4}
        """,
    ),
    Question(
        "rooted-preorder-intervals", "Rooted trees", "combine", "Make each subtree a contiguous preorder range",
        "Write subtree_intervals(graph, root) for an undirected tree. "
        "Assign indices in preorder starting at zero, following neighbors "
        "in listed order and skipping the parent. Return vertex to "
        "(enter, exit) pairs, where exit is exclusive and covers exactly "
        "the preorder indices in that vertex's subtree.",
        "subtree_intervals({0: [1, 2], 1: [0], 2: [0]}, 0) -> {0: (0, 3), 1: (1, 2), 2: (2, 3)}",
        """
        assert subtree_intervals({4: []}, 4) == {4: (0, 1)}
        graph = {0: [2, 1], 1: [0], 2: [0, 3], 3: [2]}
        assert subtree_intervals(graph, 0) == {0: (0, 4), 2: (1, 3), 3: (2, 3), 1: (3, 4)}
        assert subtree_intervals(graph, 3) == {3: (0, 4), 2: (1, 4), 0: (2, 4), 1: (3, 4)}
        """,
    ),
    Question(
        "declare-trie", "Tries", "step", "Declare overlapping words in one trie",
        "Write declare_trie(). Return a fresh nested dict for the words "
        "'an', 'ant', and 'as'. A single character key points to the "
        "next dict. A key of None with value True marks the end of a word.",
        "declare_trie()['a']['n'][None] -> True",
        """
        expected = {"a": {"n": {None: True, "t": {None: True}}, "s": {None: True}}}
        first, second = declare_trie(), declare_trie()
        assert first == second == expected and first is not second
        first["a"]["n"].clear()
        assert second == expected
        """,
    ),
    Question(
        "validate-trie", "Tries", "implement", "Validate child labels and terminal markers",
        "Write is_trie(value). A node is a dict whose only permitted entries "
        "are a one-character string mapping to a child dict and None mapping "
        "to True. Distinct prefixes require distinct child objects. Reject "
        "cycles, shared nodes, and malformed entries. An empty trie is valid.",
        "is_trie({'a': {None: True, 'n': {None: True}}}) -> True",
        """
        for value in ({}, {None: True}, {"a": {}}, {"a": {None: True, "n": {None: True}}}):
            assert is_trie(value) is True, value
        shared = {}
        cyclic = {}
        cyclic["a"] = cyclic
        for value in ([], {"ab": {}}, {"": {}}, {"a": None}, {None: 1}, {None: False}, {"a": shared, "b": shared}, cyclic):
            assert is_trie(value) is False
        """,
    ),
    Question(
        "trie-insert-and-match", "Tries", "step", "Walk a prefix and distinguish a word ending",
        "Write trie_insert(root, word) and trie_match(root, text) for a "
        "nested dict with character-to-child entries and a None: True "
        "word-end marker. Insert mutates root and returns None. Match "
        "returns (is_word, is_prefix). The empty string is always a "
        "prefix and is a word only after insertion.",
        "trie = {}; trie_insert(trie, 'ant'); trie_match(trie, 'an') -> (False, True)",
        """
        trie = {}
        assert trie_match(trie, "") == (False, True)
        assert trie_insert(trie, "ant") is None
        assert trie_match(trie, "an") == (False, True)
        assert trie_match(trie, "ant") == (True, True)
        assert trie_match(trie, "ante") == (False, False)
        for word in ("an", "", "ant", "as"):
            trie_insert(trie, word)
        assert trie == {None: True, "a": {"n": {None: True, "t": {None: True}}, "s": {None: True}}}
        assert trie_match(trie, "") == (True, True)
        """,
    ),
    Question(
        "trie-class", "Tries", "implement", "Implement a trie with exact and prefix lookup",
        "Write Trie(). insert(word) returns True when it adds a new "
        "word and False for duplicates. contains(word) checks exact "
        "membership. starts_with(prefix) checks if any stored word "
        "starts with prefix. The empty prefix matches whenever the trie "
        "contains at least one word. Support len(trie) as the number "
        "of distinct words and allow the empty word.",
        "trie = Trie(); trie.insert('ant'); trie.starts_with('an') -> True",
        """
        trie, other = Trie(), Trie()
        assert len(trie) == 0 and trie.starts_with("") is False
        assert trie.insert("ant") is True and trie.insert("ant") is False
        assert trie.contains("an") is False and trie.starts_with("an") is True
        assert trie.starts_with("") is True and trie.contains("") is False
        assert trie.insert("an") is True and trie.insert("") is True
        assert trie.contains("an") is True and trie.contains("") is True
        assert trie.starts_with("af") is False
        assert len(trie) == 3 and len(other) == 0
        """,
    ),
)
