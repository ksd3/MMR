"""Declaration and validation drills for the core data structures."""

from question_checks import NODE
from question_model import Question


ARRAY_REPRESENTATION = (
    Question(
        "declare-int-list", "Traversal", "step", "Declare a list of integers",
        "Write declare_int_list(). Use a list literal to create and return a "
        "fresh list containing 4, 0, -2, and 4 in that order.",
        "declare_int_list() -> [4, 0, -2, 4]",
        """
        first, second = declare_int_list(), declare_int_list()
        assert type(first) is list and first == [4, 0, -2, 4], first
        assert second == first and second is not first
        """,
    ),
    Question(
        "validate-int-list", "Traversal", "step", "Recognize a list of integers",
        "Write is_int_list(value). Return True for a list containing only "
        "integers, including an empty list. Return False for non-lists, "
        "nested lists, floats, and booleans.",
        "is_int_list([4, False]) -> False",
        """
        for value in ([], [0], [4, 0, -2, 4]):
            assert is_int_list(value) is True, value
        for value in (None, 2, {}, (1, 2), "12", [[1]], [1.0], [False], [4, True]):
            assert is_int_list(value) is False, value
        """,
    ),
)


STACK_REPRESENTATION = (
    Question(
        "declare-stack", "Stacks", "step", "Declare a list-backed stack",
        "Write declare_stack(). Return a fresh list that represents a stack "
        "with 'red' on the bottom, then 'blue', and 'green' on top. "
        "The end of the list is the top.",
        "declare_stack().pop() -> 'green'",
        """
        first, second = declare_stack(), declare_stack()
        assert isinstance(first, list) and first == ["red", "blue", "green"], first
        assert second == first and second is not first
        assert [first.pop(), first.pop(), first.pop()] == ["green", "blue", "red"]
        """,
    ),
    Question(
        "validate-stack-trace", "Stacks", "implement", "Check whether a trace obeys stack order",
        "Write valid_stack_trace(events). Start with an empty stack. Events "
        "must be a list of two-tuples. ('push', value) pushes a value and "
        "('pop', expected) claims the next pop returns expected. Return True "
        "if the trace is consistent. Return False on an unknown operation, "
        "a malformed event, an empty pop, or a mismatched value. Remaining "
        "values are allowed at the end. Preserve the trace.",
        "valid_stack_trace([('push', 1), ('push', 2), ('pop', 1)]) -> False",
        """
        assert valid_stack_trace([]) is True
        events = [("push", 1), ("push", 2), ("pop", 2), ("push", None), ("pop", None)]
        original = events.copy()
        assert valid_stack_trace(events) is True and events == original
        assert valid_stack_trace([("push", [4]), ("pop", [4])]) is True
        for invalid in (
            None, (), [("peek", 1)], [["push", 1]], [("pop",)],
            [("pop", None)], [("push", 1), ("push", 2), ("pop", 1)],
        ):
            assert valid_stack_trace(invalid) is False, invalid
        """,
    ),
)


QUEUE_REPRESENTATION = (
    Question(
        "declare-two-stack-queue", "Queues", "step", "Declare a queue backed by two stacks",
        "Write declare_queue(). Return (inbox, outbox) as two fresh lists. "
        "Their ends are the stack tops. The outbox holds 'a' and 'b' with "
        "'a' ready to dequeue next. The inbox holds 'c' then 'd' in enqueue order.",
        """
        inbox, outbox = declare_queue()
        outbox[-1] -> 'a'
        """,
        """
        first, second = declare_queue(), declare_queue()
        assert first == second == (["c", "d"], ["b", "a"]), (first, second)
        assert first[0] is not second[0] and first[1] is not second[1]
        """,
    ),
    Question(
        "validate-queue-trace", "Queues", "implement", "Check whether a trace obeys queue order",
        "Write valid_queue_trace(events). Start with an empty queue. Events "
        "must be a list of two-tuples. ('enqueue', value) adds a value and "
        "('dequeue', expected) claims that the oldest value returned is expected. "
        "Return False on an unknown operation, a malformed event, an empty "
        "dequeue, or a mismatched value. Return True otherwise. Remaining "
        "values are allowed at the end. Preserve the trace.",
        "valid_queue_trace([('enqueue', 1), ('enqueue', 2), ('dequeue', 1)]) -> True",
        """
        assert valid_queue_trace([]) is True
        events = [("enqueue", None), ("enqueue", 1), ("dequeue", None), ("enqueue", 2), ("dequeue", 1)]
        original = events.copy()
        assert valid_queue_trace(events) is True and events == original
        assert valid_queue_trace([("enqueue", [4]), ("dequeue", [4])]) is True
        for invalid in (
            None, (), [("peek", 1)], [["enqueue", 1]], [("dequeue",)],
            [("dequeue", None)], [("enqueue", 1), ("enqueue", 2), ("dequeue", 2)],
        ):
            assert valid_queue_trace(invalid) is False, invalid
        """,
    ),
)


LINKED_LIST_REPRESENTATION = (
    Question(
        "declare-linked-list", "Linked lists", "step", "Declare and connect three nodes",
        "Write declare_linked_list(). Use the supplied Node class to create "
        "and link three new nodes containing 'a', 'b', and 'c' in that order. "
        "Return the head. The last node's next is None.",
        """
        head = declare_linked_list()
        head.next.value -> 'b'
        """,
        """
        head, other = declare_linked_list(), declare_linked_list()
        for expected in ("a", "b", "c"):
            assert isinstance(head, Node) and head.value == expected, expected
            assert isinstance(other, Node) and other.value == expected and head is not other
            head, other = head.next, other.next
        assert head is None and other is None
        """,
        NODE,
    ),
    Question(
        "validate-linked-list", "Linked lists", "implement", "Recognize a valid node chain",
        "Write is_linked_list(head) for the supplied Node class. Return True "
        "if head is None or following next from head reaches None through a "
        "finite chain of Node objects. Return False for cycles or non-Node "
        "links. Repeated node values are allowed. Preserve all links.",
        "is_linked_list(Node('a', Node('a'))) -> True",
        """
        assert is_linked_list(None) is True
        assert is_linked_list(Node(None)) is True
        tail = Node("a")
        head = Node("a", tail)
        assert is_linked_list(head) is True and head.next is tail and tail.next is None
        assert is_linked_list([1, 2]) is False
        assert is_linked_list(Node("a", "b")) is False
        tail.next = tail
        assert is_linked_list(head) is False and tail.next is tail
        tail.next = head
        assert is_linked_list(head) is False and tail.next is head
        """,
        NODE,
    ),
)


HASH_MAP_REPRESENTATION = (
    Question(
        "declare-hash-buckets", "Hash maps", "step", "Declare a bucket array with a collision",
        "Write declare_buckets(). Return a fresh list of three distinct bucket "
        "lists for the entries (1, 'red'), (4, 'blue'), and (2, None). Put each "
        "entry at hash(key) % 3 and keep the listed order within each bucket.",
        """
        buckets = declare_buckets()
        len(buckets[1]) -> 2
        """,
        """
        first, second = declare_buckets(), declare_buckets()
        assert first == second == [[], [(1, "red"), (4, "blue")], [(2, None)]]
        assert first is not second
        assert len({id(bucket) for bucket in first + second}) == 6
        """,
    ),
    Question(
        "validate-hash-buckets", "Hash maps", "implement", "Check a bucket array's invariants",
        "Write is_hash_bucket_array(value). Its representation is a nonempty "
        "list of distinct bucket lists. Each entry is a (key, value) tuple "
        "with a hashable key placed at hash(key) % len(value). Equal keys can "
        "appear only once. Values can be anything. Return a boolean and preserve "
        "the input. A table with no entries is valid.",
        "is_hash_bucket_array([[], [(1, 'red'), (4, 'blue')], []]) -> True",
        """
        assert is_hash_bucket_array([[]]) is True
        assert is_hash_bucket_array([[], [(1, "red"), (4, "blue")], [(2, [])]]) is True
        assert is_hash_bucket_array([[(0, None)]]) is True
        shared = []
        for invalid in (
            None, [], ([], []), [shared, shared], [[], ()], [[(1,)]],
            [[[1, "value"]]], [[([], "value")]], [[(1, "wrong bucket")], []],
            [[(1, "first"), (True, "duplicate")]],
        ):
            assert is_hash_bucket_array(invalid) is False, invalid
        """,
    ),
)
