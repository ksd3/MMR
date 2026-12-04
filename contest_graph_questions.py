"""Graph and rooted-tree patterns that combine fundamental drills."""

from question_model import Question


CONTEST_GRAPH_QUESTIONS = (
    Question(
        "multi-source-bfs", "Graph algorithms", "combine", "Start one BFS from several sources",
        "Write nearest_sources(graph, sources). Vertices are indices of "
        "a directed adjacency list. Use one multi-source BFS and return "
        "each vertex's shortest distance from any listed source, or -1 "
        "if unreachable. Sources are valid indices and repeats are allowed.",
        "nearest_sources([[1], [2], [], [2], []], [0, 3]) -> [0, 1, 1, 0, -1]",
        """
        assert nearest_sources([], []) == []
        assert nearest_sources([[], []], []) == [-1, -1]
        graph = [[1], [2], [0], [2], []]
        assert nearest_sources(graph, [0, 3, 3]) == [0, 1, 1, 0, -1]
        assert nearest_sources(graph, [1, 2]) == [1, 0, 0, -1, -1]
        """,
    ),
    Question(
        "zero-one-bfs", "Graph algorithms", "combine", "Push zero-cost relaxations to the front",
        "Write zero_one_distances(graph, source). Each graph row lists "
        "(neighbor, weight) for directed edges of weight 0 or 1. Use "
        "a deque to return distances from the valid source. Return "
        "None for unreachable vertices. Handle cycles and parallel edges.",
        "zero_one_distances([[(1, 1), (2, 0)], [], [(1, 0)]], 0) -> [0, 0, 0]",
        """
        assert zero_one_distances([[]], 0) == [0]
        graph = [[(1, 1), (2, 0)], [(3, 1)], [(1, 0), (2, 0)], [(0, 0)], []]
        assert zero_one_distances(graph, 0) == [0, 0, 0, 1, None]
        assert zero_one_distances(graph, 3) == [0, 0, 0, 0, None]
        assert zero_one_distances([[(1, 1), (1, 0)], []], 0) == [0, 0]
        """,
    ),
    Question(
        "dijkstra-distances", "Graph algorithms", "implement", "Relax weighted edges using a min-heap",
        "Write dijkstra(graph, source). A row holds (neighbor, weight) "
        "pairs with nonnegative integer weights. Return shortest directed "
        "distances from the valid source as a list with None for "
        "unreachable vertices. Use a min-heap and skip stale entries.",
        "dijkstra([[(1, 8), (2, 2)], [], [(1, 3)]], 0) -> [0, 5, 2]",
        """
        assert dijkstra([[]], 0) == [0]
        graph = [[(1, 9), (2, 2), (1, 5)], [(3, 1)], [(1, 1), (3, 6)], [(0, 0)], []]
        assert dijkstra(graph, 0) == [0, 3, 2, 4, None]
        assert dijkstra(graph, 4) == [None, None, None, None, 0]
        assert dijkstra([[(1, 10**16)], []], 0) == [0, 10**16]
        """,
    ),
    Question(
        "topological-sort", "Graph algorithms", "implement", "Process vertices once their prerequisites are gone",
        "Write topological_order(graph) for a directed adjacency list "
        "indexed by 0 through n-1. Use indegrees and a queue. Return "
        "any list of all vertices in which each source comes before its "
        "target, or None when there is a cycle. Include isolated vertices.",
        "topological_order([[1], [0]]) -> None",
        """
        assert topological_order([]) == []
        for graph in ([[1], [], []], [[1, 2], [3], [3], [], []], [[2], [2], [3], []]):
            order = topological_order(graph)
            assert sorted(order) == list(range(len(graph))), order
            position = {vertex: index for index, vertex in enumerate(order)}
            assert all(position[v] < position[w] for v, row in enumerate(graph) for w in row)
        assert topological_order([[0]]) is None
        assert topological_order([[1], [0], []]) is None
        """,
    ),
    Question(
        "directed-cycle-dfs", "Graph algorithms", "combine", "Distinguish active DFS frames from finished vertices",
        "Write has_directed_cycle(graph). Use DFS with unvisited, active, "
        "and finished states. The graph is an index-based directed "
        "adjacency list. Return a boolean and search all components.",
        "has_directed_cycle([[1, 2], [2], [1], []]) -> True",
        """
        assert has_directed_cycle([]) is False
        assert has_directed_cycle([[1, 2], [2], [], []]) is False
        assert has_directed_cycle([[0]]) is True
        assert has_directed_cycle([[1], [], [3], [2]]) is True
        assert has_directed_cycle([[1], [2], [], [2]]) is False
        """,
    ),
    Question(
        "bipartite-two-color", "Graph algorithms", "combine", "Propagate opposite colors across edges",
        "Write is_bipartite(graph) for an undirected adjacency list "
        "over integer indices. Try coloring every component with two "
        "colors so neighbors differ. Self-loops count as conflicts. "
        "Return a boolean.",
        "is_bipartite([[1, 2], [0, 2], [0, 1]]) -> False",
        """
        assert is_bipartite([]) is True
        assert is_bipartite([[], [2], [1], []]) is True
        assert is_bipartite([[1, 3], [0, 2], [1, 3], [0, 2]]) is True
        assert is_bipartite([[0]]) is False
        assert is_bipartite([[], [2, 3], [1, 3], [1, 2]]) is False
        """,
    ),
    Question(
        "strongly-connected-components", "Graph algorithms", "combine", "Use finish order and reverse edges",
        "Write strongly_connected(graph). Return a list of sets, one per "
        "strongly connected component of an index-based directed graph. "
        "Use two linear-time DFS passes with a reversed adjacency list. "
        "Component order can vary.",
        "strongly_connected([[1], [0, 2], []]) -> [{0, 1}, {2}] in either order",
        """
        assert strongly_connected([]) == []
        graph = [[1], [0, 2], [3], [4], [2], [5], []]
        actual = [frozenset(group) for group in strongly_connected(graph)]
        expected = {frozenset(group) for group in ({0, 1}, {2, 3, 4}, {5}, {6})}
        assert len(actual) == len(expected) and set(actual) == expected
        actual = [frozenset(group) for group in strongly_connected([[1], [2], []])]
        assert len(actual) == 3 and set(actual) == {frozenset({i}) for i in range(3)}
        """,
    ),
    Question(
        "graph-bridges", "Graph algorithms", "combine", "Propagate DFS low links to find bridge edges",
        "Write bridge_ids(n, edges) for an undirected multigraph of n "
        "vertices numbered from zero. Edges are endpoint tuples with "
        "their list indices as IDs. Return the IDs of all bridges in "
        "a set. Use DFS entry times and low links. Distinguish parent "
        "edges by ID so parallel edges are handled. Self-loops are allowed.",
        "bridge_ids(4, [(0, 1), (1, 2), (2, 0), (2, 3)]) -> {3}",
        """
        assert bridge_ids(0, []) == set()
        assert bridge_ids(4, [(0, 1), (1, 2), (2, 0), (2, 3)]) == {3}
        assert bridge_ids(4, [(0, 1), (0, 1), (1, 2), (2, 2)]) == {2}
        assert bridge_ids(6, [(0, 1), (2, 3), (3, 4), (4, 2), (4, 5)]) == {0, 4}
        """,
    ),
    Question(
        "kruskal-weight", "Graph algorithms", "combine", "Sort edges and join components greedily",
        "Write mst_weight(n, edges). Each (a, b, weight) is an undirected "
        "edge between vertices indexed from zero. Use Kruskal's algorithm "
        "and disjoint sets. Return total MST weight, None if disconnected, "
        "or zero when n is zero or one. Handle parallel edges, self-loops, "
        "and negative weights.",
        "mst_weight(3, [(0, 1, 4), (0, 2, 3), (1, 2, 2)]) -> 5",
        """
        assert mst_weight(0, []) == 0
        assert mst_weight(1, [(0, 0, -9)]) == 0
        assert mst_weight(3, [(0, 1, 4), (0, 2, 3), (1, 2, 2)]) == 5
        assert mst_weight(3, [(0, 0, -99), (0, 1, 4), (0, 1, -3), (1, 2, 2)]) == -1
        assert mst_weight(4, [(0, 1, 1), (2, 3, 1)]) is None
        """,
    ),
    Question(
        "euler-trail", "Graph algorithms", "combine", "Consume edge IDs and backtrack to build a trail",
        "Write euler_trail(n, edges) for a nonempty undirected vertex set "
        "numbered from zero. Return vertices along any walk that uses "
        "each edge exactly once, or None if impossible. Use Hierholzer's "
        "algorithm. Parallel edges and self-loops are allowed. Return [0] "
        "if there are no edges.",
        "euler_trail(3, [(0, 1), (1, 2)]) -> [0, 1, 2] or [2, 1, 0]",
        """
        from collections import Counter

        assert euler_trail(3, []) == [0]
        assert euler_trail(4, [(0, 1), (2, 3)]) is None
        assert euler_trail(4, [(0, 1), (0, 2), (0, 3)]) is None
        assert euler_trail(4, [(0, 1), (0, 1), (2, 3), (2, 3)]) is None
        for edges in ([(0, 1), (1, 2)], [(0, 1), (0, 1), (1, 1)], [(1, 1), (1, 2), (2, 0), (0, 1)]):
            trail = euler_trail(3, edges)
            actual = Counter(tuple(sorted(pair)) for pair in zip(trail, trail[1:]))
            assert len(trail) == len(edges) + 1, trail
            assert actual == Counter(tuple(sorted(edge)) for edge in edges), (edges, trail)
        """,
    ),
    Question(
        "binary-lift-jumps", "Ancestor queries", "step", "Compose two equal jumps into one",
        "Write jump_table(parent). A valid rooted tree is represented "
        "by each vertex's parent, with the root pointing to itself. "
        "Return max(1, len(parent).bit_length()) rows, where row k "
        "contains the 2**k-th ancestor of each vertex. For an empty "
        "parent list return [].",
        "jump_table([0, 0, 1, 2]) -> [[0, 0, 1, 2], [0, 0, 0, 1], [0, 0, 0, 0]]",
        """
        assert jump_table([]) == []
        assert jump_table([0]) == [[0]]
        assert jump_table([0, 0, 1, 2]) == [[0, 0, 1, 2], [0, 0, 0, 1], [0, 0, 0, 0]]
        assert jump_table([1, 1, 1, 2]) == [[1, 1, 1, 2], [1, 1, 1, 1], [1, 1, 1, 1]]
        """,
    ),
    Question(
        "lowest-common-ancestor", "Ancestor queries", "combine", "Equalize depths, then lift both vertices",
        "Write LCA(parent) for a nonempty rooted tree whose root is its "
        "own parent. Precompute binary jumps and depths in O(n log n). "
        "Implement query(a, b), returning the deepest vertex that is "
        "an ancestor of both in O(log n). A vertex is its own ancestor.",
        "tree = LCA([0, 0, 0, 1, 1]); tree.query(3, 4) -> 1",
        """
        assert LCA([0]).query(0, 0) == 0
        tree = LCA([0, 0, 0, 1, 1, 3, 2])
        for a, b, expected in ((3, 4, 1), (5, 4, 1), (5, 6, 0), (5, 3, 3), (6, 6, 6), (0, 6, 0)):
            assert tree.query(a, b) == tree.query(b, a) == expected, (a, b)
        reordered = LCA([2, 0, 2, 1, 2])
        assert reordered.query(3, 4) == 2
        assert reordered.query(1, 3) == 1
        """,
    ),
    Question(
        "two-sat-implications", "Implication graphs", "combine", "Translate clauses into implications and use SCCs",
        "Write solve_2sat(n, clauses). Each clause is a pair of signed "
        "nonzero integers with absolute values from 1 through n. A "
        "positive literal means that variable, and a negative literal "
        "means its negation. Return n booleans satisfying all clauses, "
        "or None if impossible. Use an implication graph and strongly "
        "connected components in linear time.",
        "solve_2sat(2, [(1, 1), (-2, -2)]) -> [True, False]",
        """
        from itertools import product

        assert solve_2sat(0, []) == []
        for n, clauses in (
            (1, [(1, 1), (-1, -1)]), (2, [(1, 1), (-2, -2)]),
            (2, [(1, 2), (-1, 2), (1, -2), (-1, -2)]),
            (3, [(1, 2), (-1, 3), (-3, -2)]), (3, [(1, -1)]),
        ):
            def satisfies(values):
                return all(any(values[abs(x) - 1] == (x > 0) for x in pair) for pair in clauses)
            result = solve_2sat(n, clauses)
            if any(satisfies(values) for values in product((False, True), repeat=n)):
                assert len(result) == n and all(type(value) is bool for value in result)
                assert satisfies(result), (clauses, result)
            else:
                assert result is None, (clauses, result)
        """,
    ),
)
