import abc
from typing import List, Optional, Set, Dict, Tuple
import numpy as np
from collections import deque


class Graph(abc.ABC):
    """Abstract base class for graph implementations."""

    def __init__(self, num_vertices: int, directed: bool = False) -> None:
        """
        Initialize a graph.

        Args:
            num_vertices: Number of vertices in the graph
            directed: Whether the graph is directed
        """
        if num_vertices <= 0:
            raise ValueError("Number of vertices must be positive")

        self.num_vertices = num_vertices
        self.directed = directed

    @abc.abstractmethod
    def add_edge(self, v1: int, v2: int, weight: float = 1.0) -> None:
        """Add an edge between vertices v1 and v2 with optional weight."""
        pass

    @abc.abstractmethod
    def remove_edge(self, v1: int, v2: int) -> None:
        """Remove the edge between vertices v1 and v2."""
        pass

    @abc.abstractmethod
    def get_adjacent_vertices(self, v: int) -> List[int]:
        """Get all vertices adjacent to vertex v."""
        pass

    @abc.abstractmethod
    def get_indegree(self, v: int) -> int:
        """Get the indegree of vertex v."""
        pass

    @abc.abstractmethod
    def get_outdegree(self, v: int) -> int:
        """Get the outdegree of vertex v."""
        pass

    @abc.abstractmethod
    def get_edge_weight(self, v1: int, v2: int) -> float:
        """Get the weight of the edge between v1 and v2."""
        pass

    @abc.abstractmethod
    def has_edge(self, v1: int, v2: int) -> bool:
        """Check if there's an edge between v1 and v2."""
        pass

    @abc.abstractmethod
    def display(self) -> None:
        """Display the graph edges."""
        pass

    def get_vertex_count(self) -> int:
        """Get the number of vertices in the graph."""
        return self.num_vertices

    def is_directed(self) -> bool:
        """Check if the graph is directed."""
        return self.directed


class AdjacencyMatrixGraph(Graph):
    """Graph implementation using adjacency matrix."""

    def __init__(self, num_vertices: int, directed: bool = False) -> None:
        super().__init__(num_vertices, directed)
        self.matrix = np.zeros((num_vertices, num_vertices), dtype=float)
        self.edge_count = 0

    def add_edge(self, v1: int, v2: int, weight: float = 1.0) -> None:
        """
        Add an edge between vertices v1 and v2.

        Args:
            v1: First vertex
            v2: Second vertex
            weight: Edge weight (must be > 0)
        """
        self._validate_vertex(v1)
        self._validate_vertex(v2)

        if weight <= 0:
            raise ValueError(f"Edge weight must be positive, got {weight}")

        if self.matrix[v1][v2] == 0:
            self.edge_count += 1

        self.matrix[v1][v2] = weight
        if not self.directed:
            self.matrix[v2][v1] = weight

    def remove_edge(self, v1: int, v2: int) -> None:
        """Remove the edge between vertices v1 and v2."""
        self._validate_vertex(v1)
        self._validate_vertex(v2)

        if self.matrix[v1][v2] > 0:
            self.edge_count -= 1

        self.matrix[v1][v2] = 0
        if not self.directed:
            self.matrix[v2][v1] = 0

    def get_adjacent_vertices(self, v: int) -> List[int]:
        """Get all vertices adjacent to vertex v."""
        self._validate_vertex(v)

        return [i for i in range(self.num_vertices) if self.matrix[v][i] > 0]

    def get_indegree(self, v: int) -> int:
        """Get the indegree of vertex v."""
        self._validate_vertex(v)

        return sum(1 for i in range(self.num_vertices) if self.matrix[i][v] > 0)

    def get_outdegree(self, v: int) -> int:
        """Get the outdegree of vertex v."""
        self._validate_vertex(v)

        return sum(1 for i in range(self.num_vertices) if self.matrix[v][i] > 0)

    def get_edge_weight(self, v1: int, v2: int) -> float:
        """Get the weight of the edge between v1 and v2."""
        self._validate_vertex(v1)
        self._validate_vertex(v2)

        return float(self.matrix[v1][v2])

    def has_edge(self, v1: int, v2: int) -> bool:
        """Check if there's an edge between v1 and v2."""
        self._validate_vertex(v1)
        self._validate_vertex(v2)

        return self.matrix[v1][v2] > 0

    def display(self) -> None:
        """Display the graph edges."""
        print(f"\nGraph edges ({'Directed' if self.directed else 'Undirected'}):")
        for i in range(self.num_vertices):
            adjacent = self.get_adjacent_vertices(i)
            if adjacent:
                for j in adjacent:
                    weight = self.matrix[i][j]
                    print(f"  {i} --{f'({weight})' if weight != 1 else ''}--> {j}")

    def get_edge_count(self) -> int:
        """Get the number of edges in the graph."""
        return self.edge_count

    def get_adjacency_matrix(self) -> np.ndarray:
        """Get a copy of the adjacency matrix."""
        return self.matrix.copy()

    def _validate_vertex(self, v: int) -> None:
        """Validate that vertex v is within bounds."""
        if v < 0 or v >= self.num_vertices:
            raise ValueError(f"Vertex {v} is out of bounds (0-{self.num_vertices - 1})")


class AdjacencyListGraph(Graph):
    """Graph implementation using adjacency list."""

    def __init__(self, num_vertices: int, directed: bool = False) -> None:
        super().__init__(num_vertices, directed)
        self.adjacency_list: List[Dict[int, float]] = [{} for _ in range(num_vertices)]
        self.edge_count = 0

    def add_edge(self, v1: int, v2: int, weight: float = 1.0) -> None:
        """Add an edge between vertices v1 and v2."""
        self._validate_vertex(v1)
        self._validate_vertex(v2)

        if weight <= 0:
            raise ValueError(f"Edge weight must be positive, got {weight}")

        if v2 not in self.adjacency_list[v1]:
            self.edge_count += 1

        self.adjacency_list[v1][v2] = weight
        if not self.directed:
            self.adjacency_list[v2][v1] = weight

    def remove_edge(self, v1: int, v2: int) -> None:
        """Remove the edge between vertices v1 and v2."""
        self._validate_vertex(v1)
        self._validate_vertex(v2)

        if v2 in self.adjacency_list[v1]:
            self.edge_count -= 1
            del self.adjacency_list[v1][v2]

        if not self.directed and v1 in self.adjacency_list[v2]:
            del self.adjacency_list[v2][v1]

    def get_adjacent_vertices(self, v: int) -> List[int]:
        """Get all vertices adjacent to vertex v."""
        self._validate_vertex(v)

        return list(self.adjacency_list[v].keys())

    def get_indegree(self, v: int) -> int:
        """Get the indegree of vertex v."""
        self._validate_vertex(v)

        if self.directed:
            return sum(1 for i in range(self.num_vertices) if v in self.adjacency_list[i])
        else:
            return self.get_outdegree(v)

    def get_outdegree(self, v: int) -> int:
        """Get the outdegree of vertex v."""
        self._validate_vertex(v)

        return len(self.adjacency_list[v])

    def get_edge_weight(self, v1: int, v2: int) -> float:
        """Get the weight of the edge between v1 and v2."""
        self._validate_vertex(v1)
        self._validate_vertex(v2)

        return self.adjacency_list[v1].get(v2, 0.0)

    def has_edge(self, v1: int, v2: int) -> bool:
        """Check if there's an edge between v1 and v2."""
        self._validate_vertex(v1)
        self._validate_vertex(v2)

        return v2 in self.adjacency_list[v1]

    def display(self) -> None:
        """Display the graph edges."""
        print(f"\nGraph edges ({'Directed' if self.directed else 'Undirected'}):")
        for i in range(self.num_vertices):
            if self.adjacency_list[i]:
                for j, weight in self.adjacency_list[i].items():
                    print(f"  {i} --{f'({weight})' if weight != 1 else ''}--> {j}")

    def get_edge_count(self) -> int:
        """Get the number of edges in the graph."""
        return self.edge_count

    def _validate_vertex(self, v: int) -> None:
        """Validate that vertex v is within bounds."""
        if v < 0 or v >= self.num_vertices:
            raise ValueError(f"Vertex {v} is out of bounds (0-{self.num_vertices - 1})")


def bfs(graph: Graph, start_vertex: int) -> Tuple[List[int], List[int]]:
    """
    Perform Breadth-First Search traversal.

    Args:
        graph: The graph to traverse
        start_vertex: Starting vertex for traversal

    Returns:
        Tuple of (traversal_order, traversal_levels)
    """
    if start_vertex < 0 or start_vertex >= graph.num_vertices:
        raise ValueError(f"Start vertex {start_vertex} is out of bounds")

    visited = [False] * graph.num_vertices
    level = [-1] * graph.num_vertices  # Distance from start vertex
    queue = deque()
    traversal_order = []

    visited[start_vertex] = True
    level[start_vertex] = 0
    queue.append(start_vertex)

    print(f"\nBFS Traversal (start = {start_vertex}):")

    while queue:
        vertex = queue.popleft()
        traversal_order.append(vertex)
        print(f"  Visited: {vertex} (level {level[vertex]})")

        for neighbour in sorted(graph.get_adjacent_vertices(vertex)):  # Sort for consistent output
            if not visited[neighbour]:
                visited[neighbour] = True
                level[neighbour] = level[vertex] + 1
                queue.append(neighbour)

    return traversal_order, [l for l in level if l >= 0]


def dfs(graph: Graph, start_vertex: int) -> Tuple[List[int], List[int]]:
    """
    Perform Depth-First Search traversal.

    Args:
        graph: The graph to traverse
        start_vertex: Starting vertex for traversal

    Returns:
        Tuple of (traversal_order, discovery_times)
    """
    if start_vertex < 0 or start_vertex >= graph.num_vertices:
        raise ValueError(f"Start vertex {start_vertex} is out of bounds")

    visited = [False] * graph.num_vertices
    discovery_time = [-1] * graph.num_vertices
    stack = []
    traversal_order = []
    time = 0

    stack.append((start_vertex, iter(sorted(graph.get_adjacent_vertices(start_vertex)))))

    print(f"\nDFS Traversal (start = {start_vertex}):")

    while stack:
        vertex, neighbors_iter = stack[-1]

        if not visited[vertex]:
            visited[vertex] = True
            discovery_time[vertex] = time
            time += 1
            traversal_order.append(vertex)
            print(f"  Visited: {vertex} (time {discovery_time[vertex]})")

        try:
            neighbor = next(neighbors_iter)
            if not visited[neighbor]:
                stack.append((neighbor, iter(sorted(graph.get_adjacent_vertices(neighbor)))))
        except StopIteration:
            stack.pop()

    return traversal_order, [t for t in discovery_time if t >= 0]


def create_sample_graph() -> Graph:
    """Create a sample graph for demonstration."""
    g = AdjacencyListGraph(8, directed=False)  # Using adjacency list for efficiency

    # Add edges to create a more interesting graph
    edges = [
        (0, 1), (0, 2), (0, 3),
        (1, 4), (1, 5),
        (3, 6),
        (4, 7), (5, 7), (6, 7)
    ]

    for v1, v2 in edges:
        g.add_edge(v1, v2)

    return g


def print_graph_visualization() -> None:
    """Print a visual representation of the sample graph."""
    print("\nGraph Structure:")
    print("        0")
    print("      / | \\")
    print("     1  2  3")
    print("    / \\     \\")
    print("   4   5     6")
    print("    \\ /     /")
    print("     7 <---/")
    print()


def main():
    """Main function to run the graph traversal demo."""
    # Create and display the graph
    g = create_sample_graph()

    print_graph_visualization()
    g.display()
    print(f"\nGraph statistics:")
    print(f"  Vertices: {g.get_vertex_count()}")
    print(f"  Edges: {g.get_edge_count()}")
    print(f"  Directed: {g.is_directed()}")

    # User interaction for traversal choice
    while True:
        print("\n" + "=" * 50)
        print("GRAPH TRAVERSAL MENU")
        print("=" * 50)
        print("1. BFS (Breadth-First Search)")
        print("2. DFS (Depth-First Search)")
        print("3. Both BFS and DFS")
        print("4. Exit")
        print("-" * 50)

        choice = input("Enter your choice (1-4): ").strip()

        if choice == "4":
            print("\nExiting program. Goodbye!")
            break

        if choice not in ["1", "2", "3"]:
            print("\nInvalid choice. Please enter 1, 2, 3, or 4.")
            continue

        try:
            start_vertex = int(input("Enter start vertex (0-7): ").strip())

            if choice == "1":
                order, levels = bfs(g, start_vertex)
                print(f"\nFinal BFS Order: {order}")
                print(f"BFS Levels: {levels}")

            elif choice == "2":
                order, times = dfs(g, start_vertex)
                print(f"\nFinal DFS Order: {order}")
                print(f"DFS Discovery Times: {times}")

            else:  # choice == "3"
                bfs_order, levels = bfs(g, start_vertex)
                print(f"\nFinal BFS Order: {bfs_order}")
                print(f"BFS Levels: {levels}")

                dfs_order, times = dfs(g, start_vertex)
                print(f"\nFinal DFS Order: {dfs_order}")
                print(f"DFS Discovery Times: {times}")

        except ValueError as e:
            print(f"\nError: {e}")
        except KeyboardInterrupt:
            print("\n\nInterrupted by user.")
            break


if __name__ == "__main__":
    main()