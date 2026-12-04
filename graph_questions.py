"""Graph drills from literal declarations through basic traversal."""

from question_model import Question


GRAPH_QUESTIONS = (
    Question(
        "declare-graph", "Graphs", "step", "Declare a directed adjacency list",
        "Write declare_graph(). Return a fresh dict for vertices 'a', 'b', 'c', "
        "and 'd', with a separate neighbor list for each vertex. Add directed "
        "edges from 'a' to 'b' and 'c', in that order, and from 'c' to 'b'. "
        "Include 'd' as an isolated vertex.",
        """
        graph = declare_graph()
        graph['c'] -> ['b']
        graph['d'] -> []
        """,
        """
        first, second = declare_graph(), declare_graph()
        assert isinstance(first, dict) and isinstance(second, dict)
        assert first == second == {"a": ["b", "c"], "b": [], "c": ["b"], "d": []}
        assert first is not second
        assert len({id(row) for row in [*first.values(), *second.values()]}) == 8
        """,
    ),
    Question(
        "declare-graph-matrix", "Graphs", "step", "Declare an undirected adjacency matrix",
        "Write declare_graph_matrix(). Return a fresh 4 by 4 list of independent "
        "rows, with vertices 0 through 3 in index order. The only edges are "
        "0–1 and 1–2, so vertex 3 is isolated. Encode edges as integer 1 and "
        "absent edges as integer 0.",
        """
        matrix = declare_graph_matrix()
        matrix[0][1] -> 1
        matrix[1][0] -> 1
        """,
        """
        first, second = declare_graph_matrix(), declare_graph_matrix()
        expected = [[0, 1, 0, 0], [1, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 0]]
        assert first == second == expected and first is not second
        assert len({id(row) for row in first + second}) == 8
        assert all(type(cell) is int for matrix in (first, second) for row in matrix for cell in row)
        """,
    ),
    Question(
        "validate-directed-graph", "Graphs", "implement", "Recognize a directed adjacency list",
        "Write is_directed_graph(value). A valid graph is a dict with string "
        "vertices as keys and lists of string neighbors as values. Every "
        "neighbor must be a declared vertex and can occur only once per list. "
        "Allow self-loops, cycles, isolated vertices, and the empty graph. "
        "Return True or False and preserve the input.",
        """
        is_directed_graph({'a': ['a', 'b'], 'b': [], 'c': []}) -> True
        is_directed_graph({'a': ['b']}) -> False
        """,
        """
        for valid in (
            {}, {"a": []}, {"a": [], "b": []}, {"a": ["a"]},
            {"a": ["b"], "b": ["a"], "c": []}, {"a": ["b"], "b": []},
        ):
            before = {vertex: row.copy() for vertex, row in valid.items()}
            assert is_directed_graph(valid) is True, valid
            assert valid == before
        for invalid in (
            None, [], 7, {1: []}, {"a": "a"}, {"a": ("a",)}, {"a": [None]},
            {"a": ["a", []]}, {"a": ["b"]}, {"a": ["a", "a"]},
            {"a": [], "b": None}, {"a": [], "b": [[]]},
        ):
            assert is_directed_graph(invalid) is False, invalid
        """,
    ),
    Question(
        "validate-undirected-graph", "Graphs", "implement", "Recognize a simple undirected adjacency list",
        "Write is_undirected_graph(value). Check the same representation of "
        "string vertices mapped to lists of distinct declared string neighbors. "
        "Each edge must appear in both directions and a vertex cannot be its "
        "own neighbor. The empty graph and isolated vertices are valid. "
        "Return True or False and preserve the input.",
        """
        is_undirected_graph({'a': ['b'], 'b': ['a'], 'c': []}) -> True
        is_undirected_graph({'a': ['b'], 'b': []}) -> False
        """,
        """
        assert is_undirected_graph({}) is True
        graph = {"a": ["b", "c"], "b": ["a", "c"], "c": ["b", "a"], "d": []}
        before = {vertex: row.copy() for vertex, row in graph.items()}
        assert is_undirected_graph(graph) is True and graph == before
        assert is_undirected_graph({"a": []}) is True
        for invalid in (
            [], {1: []}, {"a": ["a"]}, {"a": ["b"]}, {"a": ["b"], "b": []},
            {"a": ["b", "b"], "b": ["a"]}, {"a": ["b"], "b": None},
            {"a": {"b"}, "b": ["a"]}, {"a": [[]]},
        ):
            assert is_undirected_graph(invalid) is False, invalid
        """,
    ),
    Question(
        "validate-graph-matrix", "Graphs", "implement", "Recognize a simple undirected adjacency matrix",
        "Write is_graph_matrix(value). Accept square lists of lists. Each cell "
        "must be integer 0 or 1, with zeros on the main diagonal. Every cell "
        "must equal its counterpart across the diagonal. The empty matrix is "
        "valid. Return False for malformed objects, including booleans or floats "
        "used as cells. Preserve the input.",
        """
        is_graph_matrix([[0, 1], [1, 0]]) -> True
        is_graph_matrix([[0, 1], [0, 0]]) -> False
        """,
        """
        for valid in ([], [[0]], [[0, 0], [0, 0]], [[0, 1], [1, 0]], [[0, 1, 0], [1, 0, 0], [0, 0, 0]]):
            before = [row.copy() for row in valid]
            assert is_graph_matrix(valid) is True and valid == before, valid
        for invalid in (
            None, (), [0], [[]], [[0, 1], [1]], [[0, 1], None], [(0,)],
            [[1]], [[False]], [[0.0]], [[0, True], [True, 0]],
            [[0, 2], [2, 0]], [[0, 1], [0, 0]], [[0, -1], [-1, 0]],
        ):
            assert is_graph_matrix(invalid) is False, invalid
        """,
    ),
    Question(
        "validate-graph-edge-list", "Graphs", "implement", "Recognize a directed edge-list representation",
        "Write is_graph_edge_list(vertices, edges). Both arguments must be "
        "lists. Vertices are distinct strings. Edges are (source, target) "
        "tuples with both endpoints declared. An exact duplicate edge is "
        "invalid. Reverse edges and self-loops are allowed. Isolated vertices "
        "and an empty graph are also valid. Return a boolean.",
        """
        is_graph_edge_list(['a', 'b', 'c'], [('a', 'b')]) -> True
        is_graph_edge_list(['a', 'b'], [('a', 'c')]) -> False
        """,
        """
        assert is_graph_edge_list([], []) is True
        assert is_graph_edge_list(["a", "b"], []) is True
        assert is_graph_edge_list(["a", "b", "c"], [("a", "b"), ("b", "a"), ("a", "a")]) is True
        for vertices, edges in (
            (("a",), []), (["a"], ()), (["a", "a"], []),
            ([1], []), ([[]], []), (["a"], [("a",)]), (["a"], [["a", "a"]]),
            (["a"], [("a", "missing")]), (["a"], [("missing", "a")]),
            (["a"], [("a", [])]), (["a"], [("a", "a"), ("a", "a")]),
        ):
            assert is_graph_edge_list(vertices, edges) is False, (vertices, edges)
        """,
    ),
    Question(
        "build-directed-graph", "Graphs", "implement", "Build adjacency lists from edges",
        "Write build_directed_graph(vertices, edges). Given distinct string "
        "vertices and a list of (source, target) string pairs, return a new "
        "dict of independent neighbor lists, including isolated vertices. Keep "
        "neighbors in first-seen order, collapse repeated edges, and allow "
        "self-loops. Raise ValueError if either endpoint is undeclared. "
        "Preserve both inputs.",
        """
        build_directed_graph(['a', 'b', 'c'], [('a', 'b'), ('a', 'b'), ('b', 'b')])
        -> {'a': ['b'], 'b': ['b'], 'c': []}
        """,
        """
        from unittest import TestCase

        assert build_directed_graph([], []) == {}
        vertices = ["a", "b", "c", "d"]
        edges = [("a", "c"), ("a", "b"), ("a", "c"), ("b", "b")]
        before_vertices, before_edges = vertices.copy(), edges.copy()
        graph = build_directed_graph(vertices, edges)
        assert graph == {"a": ["c", "b"], "b": ["b"], "c": [], "d": []}, graph
        assert len({id(row) for row in graph.values()}) == 4
        assert vertices == before_vertices and edges == before_edges
        for bad_edge in (("a", "missing"), ("missing", "a")):
            with TestCase().assertRaises(ValueError):
                build_directed_graph(vertices, edges + [bad_edge])
        """,
    ),
    Question(
        "graph-out-degrees", "Graphs", "step", "Count each vertex's outgoing edges",
        "Write out_degrees(graph). Given a valid directed adjacency list, "
        "return a dict mapping each vertex to its number of outgoing edges. "
        "A self-loop counts once and isolated vertices have degree zero.",
        "out_degrees({'a': ['a', 'b'], 'b': [], 'c': []}) -> {'a': 2, 'b': 0, 'c': 0}",
        """
        assert out_degrees({}) == {}
        assert out_degrees({"a": ["a", "b"], "b": [], "c": []}) == {"a": 2, "b": 0, "c": 0}
        assert out_degrees({"a": ["b"], "b": ["a"]}) == {"a": 1, "b": 1}
        """,
    ),
    Question(
        "graph-add-edge", "Graphs", "step", "Add one directed edge",
        "Write add_edge(graph, source, target) for a valid directed adjacency "
        "list. Append the target to the source's neighbor list and return True "
        "when the edge is new. Return False for an existing edge. Self-loops "
        "are allowed. If either endpoint is missing, raise KeyError and leave "
        "the graph unchanged.",
        """
        graph = {'a': [], 'b': []}
        add_edge(graph, 'a', 'b') -> True
        graph -> {'a': ['b'], 'b': []}
        """,
        """
        from unittest import TestCase

        graph = {"a": [], "b": [], "c": []}
        assert add_edge(graph, "a", "b") is True
        assert add_edge(graph, "a", "b") is False
        assert add_edge(graph, "a", "a") is True
        for source, target in (("a", "missing"), ("missing", "b")):
            with TestCase().assertRaises(KeyError):
                add_edge(graph, source, target)
        assert graph == {"a": ["b", "a"], "b": [], "c": []}, graph
        """,
    ),
    Question(
        "directed-graph-class", "Graphs", "implement", "Implement a DirectedGraph",
        "Write DirectedGraph() with a dict of neighbor lists. add_vertex(vertex) "
        "adds a string vertex and returns True, or False if it already exists. "
        "add_edge(source, target) adds a directed edge and returns True, or False "
        "if it already exists. Allow self-loops. Raise KeyError for undeclared "
        "endpoints. neighbors(vertex) returns a fresh list in edge insertion "
        "order or raises KeyError for an undeclared vertex. len(graph) is the "
        "vertex count.",
        """
        graph = DirectedGraph()
        graph.add_vertex('a') -> True
        graph.add_vertex('b') -> True
        graph.add_edge('a', 'b') -> True
        graph.neighbors('a') -> ['b']
        """,
        """
        from unittest import TestCase

        graph, other = DirectedGraph(), DirectedGraph()
        assert len(graph) == 0
        assert graph.add_vertex("a") is True and graph.add_vertex("b") is True
        assert graph.add_vertex("a") is False and len(graph) == 2 and len(other) == 0
        assert graph.add_edge("a", "b") is True and graph.add_edge("a", "b") is False
        assert graph.add_edge("a", "a") is True
        assert graph.add_vertex("a") is False and graph.neighbors("a") == ["b", "a"]
        graph.neighbors("a").clear()
        assert graph.neighbors("a") == ["b", "a"] and graph.neighbors("b") == []
        for source, target in (("a", "missing"), ("missing", "b")):
            with TestCase().assertRaises(KeyError):
                graph.add_edge(source, target)
        with TestCase().assertRaises(KeyError):
            graph.neighbors("missing")
        assert len(graph) == 2 and graph.neighbors("a") == ["b", "a"]
        """,
    ),
    Question(
        "graph-bfs", "Graphs", "implement", "Write breadth-first traversal",
        "Write bfs(graph, start) for a valid directed adjacency list. Use a "
        "queue and return reachable vertices in discovery order, including "
        "start. Visit neighbors in their listed order and discover each vertex "
        "once. If start is undeclared, return []. Preserve the graph.",
        "bfs({'a': ['b', 'c'], 'b': ['d'], 'c': [], 'd': []}, 'a') -> ['a', 'b', 'c', 'd']",
        """
        assert bfs({}, "absent") == []
        graph = {"a": ["c", "b"], "b": ["d", "b"], "c": ["d", "a"], "d": ["a"], "e": []}
        before = {vertex: row.copy() for vertex, row in graph.items()}
        assert bfs(graph, "a") == ["a", "c", "b", "d"]
        assert bfs(graph, "b") == ["b", "d", "a", "c"]
        assert bfs(graph, "e") == ["e"]
        assert bfs(graph, "missing") == [] and graph == before
        """,
    ),
    Question(
        "graph-dfs", "Graphs", "implement", "Write depth-first traversal",
        "Write dfs(graph, start) for a valid directed adjacency list. Return "
        "each reachable vertex when first visited, beginning at start. Explore "
        "each vertex's neighbors in their listed order before backtracking. "
        "Use recursion or an explicit stack. Return [] if start is undeclared. "
        "Preserve the graph.",
        "dfs({'a': ['b', 'c'], 'b': ['d'], 'c': [], 'd': []}, 'a') -> ['a', 'b', 'd', 'c']",
        """
        assert dfs({}, "absent") == []
        graph = {"a": ["c", "b"], "b": ["d", "b"], "c": ["d", "a"], "d": ["a"], "e": []}
        before = {vertex: row.copy() for vertex, row in graph.items()}
        assert dfs(graph, "a") == ["a", "c", "d", "b"]
        assert dfs(graph, "b") == ["b", "d", "a", "c"]
        assert dfs(graph, "e") == ["e"]
        assert dfs(graph, "missing") == [] and graph == before
        """,
    ),
    Question(
        "graph-has-path", "Graphs", "combine", "Check directed reachability",
        "Write has_path(graph, source, target) for a valid directed adjacency "
        "list. Return whether following outgoing edges can reach target from source. "
        "Allow a zero-edge path when both are the same declared vertex. Return "
        "False if either vertex is undeclared. Handle cycles and preserve the graph.",
        "has_path({'a': ['b'], 'b': ['c'], 'c': []}, 'a', 'c') -> True",
        """
        graph = {"a": ["b"], "b": ["a", "c"], "c": [], "d": []}
        before = {vertex: row.copy() for vertex, row in graph.items()}
        assert has_path(graph, "a", "c") is True
        assert has_path(graph, "c", "a") is False
        assert has_path(graph, "a", "d") is False
        assert has_path(graph, "d", "d") is True
        assert has_path(graph, "a", "missing") is False
        assert has_path(graph, "missing", "missing") is False
        assert has_path({}, "a", "a") is False and graph == before
        """,
    ),
    Question(
        "graph-bfs-distances", "Graphs", "combine", "Record shortest unweighted distances",
        "Write bfs_distances(graph, start) for a valid directed adjacency list. "
        "Use breadth-first search and return a dict of the fewest edges from "
        "start to each reachable vertex. Include start at distance zero. "
        "Return an empty dict for an undeclared start. Preserve the graph.",
        "bfs_distances({'a': ['b', 'c'], 'b': ['c'], 'c': []}, 'a') -> {'a': 0, 'b': 1, 'c': 1}",
        """
        graph = {"a": ["b", "c"], "b": ["d"], "c": ["e"], "d": ["e", "a"], "e": ["e"], "f": []}
        before = {vertex: row.copy() for vertex, row in graph.items()}
        assert bfs_distances(graph, "a") == {"a": 0, "b": 1, "c": 1, "d": 2, "e": 2}
        assert bfs_distances(graph, "f") == {"f": 0}
        assert bfs_distances(graph, "missing") == {} and graph == before
        assert bfs_distances({}, "a") == {}
        """,
    ),
    Question(
        "graph-connected-components", "Graphs", "combine", "Find all connected components",
        "Write connected_components(graph) for a valid simple undirected "
        "adjacency list. Return a list of sets of vertices, one set per "
        "component. Start each component at the first unvisited vertex in "
        "dict order. Include every isolated vertex in its own component. "
        "Preserve the graph.",
        "connected_components({'a': ['b'], 'b': ['a'], 'c': []}) -> [{'a', 'b'}, {'c'}]",
        """
        assert connected_components({}) == []
        graph = {"a": ["c"], "b": [], "c": ["a", "d"], "d": ["c"], "e": ["f"], "f": ["e"]}
        before = {vertex: row.copy() for vertex, row in graph.items()}
        assert connected_components(graph) == [{"a", "c", "d"}, {"b"}, {"e", "f"}]
        assert connected_components({"x": [], "y": []}) == [{"x"}, {"y"}]
        cycle = {"a": ["b", "c"], "b": ["a", "c"], "c": ["a", "b"]}
        assert connected_components(cycle) == [{"a", "b", "c"}] and graph == before
        """,
    ),
)
