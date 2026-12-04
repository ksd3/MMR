"""Balanced-tree drills with invariant-based grading."""

from textwrap import dedent

from question_model import Question


AVL_NODE = dedent("""
    class AVLNode:
        def __init__(self, key, left=None, right=None, height=1):
            self.key = key
            self.left = left
            self.right = right
            self.height = height
""")

AVL_INVARIANTS = dedent("""
    def check_avl(root, keys):
        seen = set()
        actual = []

        def visit(node):
            if node is None:
                return 0
            assert isinstance(node, AVLNode) and id(node) not in seen
            seen.add(id(node))
            left = visit(node.left)
            actual.append(node.key)
            right = visit(node.right)
            height = 1 + max(left, right)
            assert node.height == height, (node.key, node.height, height)
            assert abs(left - right) <= 1, (node.key, left, right)
            return height

        visit(root)
        assert actual == sorted(keys), (actual, sorted(keys))
""")

RED_BLACK_NODE = dedent("""
    class RBNode:
        def __init__(self, key, color="red", left=None, right=None):
            self.key = key
            self.color = color
            self.left = left
            self.right = right
""")

LLRB_INVARIANTS = dedent("""
    def check_llrb(root, keys):
        seen = set()
        actual = []

        def visit(node):
            if node is None:
                return 1
            assert isinstance(node, RBNode) and id(node) not in seen
            assert node.color in ("red", "black"), node.color
            seen.add(id(node))
            assert node.right is None or node.right.color == "black", ("right red link", node.key)
            if node.left is not None and node.color == "red":
                assert node.left.color == "black", ("consecutive red links", node.key)
            left = visit(node.left)
            actual.append(node.key)
            right = visit(node.right)
            assert left == right, ("unequal black height", node.key, left, right)
            return left + (node.color == "black")

        assert root is None or root.color == "black"
        visit(root)
        assert actual == sorted(keys), (actual, sorted(keys))
""")


BALANCED_TREE_QUESTIONS = (
    Question(
        "declare-avl", "AVL trees", "step", "Declare an AVL tree with stored heights",
        "Write declare_avl() using AVLNode. Create a fresh tree with "
        "root 8, left child 3, and right child 12. Node 3 has a left "
        "child 1 and no right child. Store correct node-count heights "
        "at every node. Missing children have height zero.",
        "declare_avl().left.height -> 2",
        """
        root, other = declare_avl(), declare_avl()
        assert root is not other and root.key == 8 and root.height == 3
        assert root.left.key == 3 and root.left.height == 2 and root.left.right is None
        assert root.left.left.key == 1 and root.left.left.height == 1
        assert root.right.key == 12 and root.right.height == 1
        for leaf in (root.left.left, root.right):
            assert leaf.left is None and leaf.right is None
        """,
        AVL_NODE,
    ),
    Question(
        "validate-avl", "AVL trees", "implement", "Check ordering, cached heights, and balance",
        "Write is_avl(root). Accept None or a proper tree of AVLNode objects "
        "with distinct integer keys in strict BST order. Each node's "
        "height must be 1 plus the larger child height, with missing "
        "children at height zero. The child heights must differ by at "
        "most one. Reject cycles and shared nodes. Preserve the tree.",
        "is_avl(AVLNode(8, AVLNode(3), None, height=2)) -> True",
        """
        assert is_avl(None) is True
        assert is_avl(AVLNode(8, AVLNode(3), None, height=2)) is True
        assert is_avl(AVLNode(8, AVLNode(3))) is False
        assert is_avl(AVLNode(8, AVLNode(3, AVLNode(1), height=2), height=3)) is False
        assert is_avl(AVLNode(8, AVLNode(3), AVLNode(12, AVLNode(5), height=2), 3)) is False
        assert is_avl(AVLNode(8, AVLNode(8), None, 2)) is False
        assert is_avl(AVLNode(8, "broken")) is False
        child = AVLNode(4)
        assert is_avl(AVLNode(8, child, child, 2)) is False
        child.left = child
        assert is_avl(child) is False and child.left is child
        """,
        AVL_NODE,
    ),
    Question(
        "avl-rotations", "AVL trees", "step", "Rotate a subtree and recompute the two changed heights",
        "Write rotate_left(node) and rotate_right(node) for AVLNode "
        "subtrees. The pivot child exists. Rewire existing nodes, keep "
        "the inner subtree between the two keys, update the heights of "
        "the two moved nodes, and return the new subtree root.",
        "rotate_left(AVLNode(4, right=AVLNode(9), height=2)).key -> 9",
        """
        inner = AVLNode(7)
        lower = AVLNode(4, AVLNode(1), AVLNode(9, inner, AVLNode(12), 2), 3)
        upper = lower.right
        assert rotate_left(lower) is upper
        assert upper.left is lower and lower.right is inner and upper.right.key == 12
        assert lower.height == 2 and upper.height == 3
        assert rotate_right(upper) is lower
        assert lower.right is upper and upper.left is inner and lower.left.key == 1
        assert upper.height == 2 and lower.height == 3
        """,
        AVL_NODE,
    ),
    Question(
        "avl-insert", "AVL trees", "implement", "Insert and repair AVL balance on the return path",
        "Write avl_insert(root, key), returning the tree root after "
        "inserting a distinct integer key. Leave duplicates as a single "
        "key. Use BST insertion and rotations on the return path. "
        "Maintain BST order, AVL balance, and cached heights in O(log n).",
        "avl_insert(AVLNode(4), 2).left.key -> 2",
        AVL_INVARIANTS + dedent("""
            from random import Random

            shuffled = list(range(60))
            Random(14).shuffle(shuffled)
            for order in ([3, 2, 1], [1, 2, 3], [3, 1, 2], [1, 3, 2], range(45), shuffled):
                root, keys = None, set()
                for key in list(order) + [order[0]]:
                    root = avl_insert(root, key)
                    keys.add(key)
                    check_avl(root, keys)
        """),
        AVL_NODE,
    ),
    Question(
        "avl-delete", "AVL trees", "implement", "Delete a BST key and rebalance back to the root",
        "Write avl_delete(root, key) for an AVL tree. Return the root "
        "after removal, or an empty tree when the last key is removed. "
        "A missing key leaves the set of keys unchanged. Handle zero, "
        "one, or two children and repair heights and balance on the way "
        "back up in O(log n).",
        "avl_delete(AVLNode(4), 4) -> None",
        AVL_INVARIANTS + dedent("""
            from random import Random

            def fixture(low, high):
                if low >= high:
                    return None
                mid = (low + high) // 2
                left, right = fixture(low, mid), fixture(mid + 1, high)
                height = 1 + max(left.height if left else 0, right.height if right else 0)
                return AVLNode(mid, left, right, height)

            shuffled = list(range(50))
            Random(53).shuffle(shuffled)
            assert avl_delete(None, 3) is None
            for order in (list(range(50)), list(reversed(range(50))), shuffled):
                root, keys = fixture(0, 50), set(range(50))
                for key in [-1, 25] + order + [50]:
                    root = avl_delete(root, key)
                    keys.discard(key)
                    check_avl(root, keys)
        """),
        AVL_NODE,
    ),
    Question(
        "declare-red-black-tree", "Red-black trees", "step", "Declare a balanced tree with color markers",
        "Write declare_red_black() with RBNode. Return a new black root "
        "with key 8 and two red leaves, left key 3 and right key 12. "
        "All missing children are represented by None.",
        "declare_red_black().left.color -> 'red'",
        """
        root, other = declare_red_black(), declare_red_black()
        assert root is not other and root.key == 8 and root.color == "black"
        assert root.left.key == 3 and root.right.key == 12
        for leaf in (root.left, root.right):
            assert leaf.color == "red" and leaf.left is None and leaf.right is None
        """,
        RED_BLACK_NODE,
    ),
    Question(
        "validate-red-black-tree", "Red-black trees", "implement", "Check red-black invariants and black heights",
        "Write is_red_black(root). Accept None or a proper tree of "
        "RBNode objects in strict BST order with distinct integer keys. "
        "Node colors are 'red' or 'black'. The root is black, no red node "
        "has a red child, and every path from a node to a None leaf "
        "contains the same number of black nodes, counting None as "
        "black. Reject cycles and shared nodes. Allow red right children.",
        "is_red_black(RBNode(4, 'black', right=RBNode(6, 'red'))) -> True",
        """
        assert is_red_black(None) is True
        assert is_red_black(RBNode(4, "black", right=RBNode(6, "red"))) is True
        assert is_red_black(RBNode(4, "black", RBNode(2, "black"), RBNode(6, "black"))) is True
        assert is_red_black(RBNode(4, "red")) is False
        assert is_red_black(RBNode(4, "black", RBNode(2, "black"))) is False
        assert is_red_black(RBNode(4, "black", RBNode(2, "red", RBNode(1, "red")))) is False
        assert is_red_black(RBNode(4, "black", RBNode(4, "red"))) is False
        assert is_red_black(RBNode(4, "black", RBNode(2, "orange"))) is False
        cyclic = RBNode(4, "black")
        cyclic.left = cyclic
        assert is_red_black(cyclic) is False and cyclic.left is cyclic
        """,
        RED_BLACK_NODE,
    ),
    Question(
        "red-black-local-repairs", "Red-black trees", "step", "Rotate a red link and flip three colors",
        "Write rotate_left(node), rotate_right(node), and flip_colors(node) "
        "for a left-leaning red-black tree. A rotation moves the red "
        "pivot child up, gives it the old root color, makes the old root "
        "red, preserves in-order keys, and returns the new subtree root. "
        "flip_colors takes a node with two children, toggles all three "
        "colors, and returns None.",
        "rotate_left(RBNode(4, 'black', right=RBNode(6))).key -> 6",
        """
        inner = RBNode(5)
        old = RBNode(4, "black", right=RBNode(6, "red", inner))
        pivot = old.right
        assert rotate_left(old) is pivot and pivot.left is old and old.right is inner
        assert pivot.color == "black" and old.color == "red"
        assert rotate_right(pivot) is old and old.right is pivot and pivot.left is inner
        assert old.color == "black" and pivot.color == "red"
        old.left = RBNode(2)
        assert flip_colors(old) is None
        assert (old.color, old.left.color, old.right.color) == ("red", "black", "black")
        assert flip_colors(old) is None
        assert (old.color, old.left.color, old.right.color) == ("black", "red", "red")
        """,
        RED_BLACK_NODE,
    ),
    Question(
        "red-black-insert", "Red-black trees", "implement", "Insert into a left-leaning red-black tree",
        "Write rb_insert(root, key), returning the updated root. Insert "
        "as a red BST leaf, then restore left-leaning red-black invariants "
        "with rotations and color flips. The root is black, red links "
        "lean left, consecutive red links are forbidden, and black "
        "heights match. Keep one entry for duplicate keys. Use O(log n) time.",
        "rb_insert(None, 5).color -> 'black'",
        LLRB_INVARIANTS + dedent("""
            from random import Random

            shuffled = list(range(70))
            Random(89).shuffle(shuffled)
            for order in ([3, 2, 1], [1, 2, 3], [3, 1, 2], range(50), reversed(range(50)), shuffled):
                root, keys = None, set()
                order = list(order)
                for key in order + [order[0]]:
                    root = rb_insert(root, key)
                    keys.add(key)
                    check_llrb(root, keys)
        """),
        RED_BLACK_NODE,
    ),
    Question(
        "red-black-delete", "Red-black trees", "implement", "Delete while maintaining left-leaning red-black invariants",
        "Write rb_delete(root, key) for a valid left-leaning red-black "
        "tree of RBNode objects. Return the updated root. When the key "
        "is missing, preserve the set of keys. Restore strict BST order, "
        "left-leaning red links, equal black heights, and a black root "
        "when nonempty. Use O(log n) time.",
        "rb_delete(RBNode(5, 'black'), 5) -> None",
        LLRB_INVARIANTS + dedent("""
            from random import Random

            def fixture(low, high):
                if low >= high:
                    return None
                mid = (low + high) // 2
                return RBNode(mid, "black", fixture(low, mid), fixture(mid + 1, high))

            shuffled = list(range(31))
            Random(67).shuffle(shuffled)
            assert rb_delete(None, 3) is None
            assert rb_delete(RBNode(5, "black", RBNode(2)), 5).key == 2
            for order in (range(31), reversed(range(31)), shuffled):
                root, keys = fixture(0, 31), set(range(31))
                for key in [-1, 15] + list(order) + [31]:
                    root = rb_delete(root, key)
                    keys.discard(key)
                    check_llrb(root, keys)
        """),
        RED_BLACK_NODE,
    ),
)
