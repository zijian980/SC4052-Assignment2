import numpy as np
from collections import defaultdict

# =========================================
# SECTION 1: SMALL GRAPH (MATRIX VERSION)
# =========================================
def pagerank_small(p):
    print(f"\n=== SMALL GRAPH (MATRIX) with p={p} ===")

    M = np.array([
        [0, 0, 1],
        [0.5, 0, 0],
        [0.5, 1, 0]
    ])

    n = M.shape[0]
    #p = 0.85
    rank = np.ones(n) / n

    for i in range(8):
        rank = p * np.dot(M, rank) + (1 - p) / n
        print(f"Iteration {i+1}: {rank}")

    print("\nFinal PageRank:", rank)
    return rank


# =========================================
# SECTION 2: LOAD LARGE GRAPH DATASET
# =========================================
def load_graph(file_path):
    graph = defaultdict(list)
    nodes = set()

    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()

            # Skip comments
            if not line or line.startswith('#'):
                continue

            parts = line.split()
            if len(parts) != 2:
                continue

            src, dst = map(int, parts)
            graph[src].append(dst)
            nodes.add(src)
            nodes.add(dst)

    return graph, list(nodes)


# =========================================
# SECTION 3: GENERIC PAGERANK (SCALABLE)
# =========================================
def pagerank_graph(graph, nodes, p=0.85, iterations=100, tol=1e-6):
    n = len(nodes)
    rank = {node: 1/n for node in nodes}

    for i in range(iterations):
        new_rank = {node: (1 - p)/n for node in nodes}

        # distribute ranks
        for node in graph:
            out_links = graph[node]

            if len(out_links) == 0:
                continue

            share = rank[node] / len(out_links)

            for dest in out_links:
                new_rank[dest] += p * share

        # compute convergence (L1 norm)
        diff = sum(abs(new_rank[node] - rank[node]) for node in nodes)

        print(f"Iteration {i+1} | Change = {diff:.8f}")

        # OPTIONAL: track top node
        top_node = max(new_rank, key=new_rank.get)
        print(f"Top node: {top_node} → {new_rank[top_node]:.6f}")

        # check convergence
        if diff < tol:
            print(f"\nConverged at iteration {i+1}")
            return new_rank

        rank = new_rank

    print("\nReached max iterations without full convergence")
    return rank

# =========================================
# SECTION 4: PRINT TOP K RESULTS
# =========================================
def print_top_k(rank, k=10):
    print("\n=== TOP RANKED PAGES (LARGE GRAPH) ===")
    sorted_pages = sorted(rank.items(), key=lambda x: x[1], reverse=True)

    for i in range(k):
        node, score = sorted_pages[i]
        print(f"{i+1}. Node {node} → {score:.6f}")


# =========================================
# SECTION 5: SMALL WEB GRAPH (URL VERSION)
# =========================================
def small_web_graph():
    return {
        "https://siteA.com": ["https://siteB.com", "https://siteC.com"],
        "https://siteB.com": ["https://siteC.com"],
        "https://siteC.com": ["https://siteA.com"]
    }


# =========================================
# SECTION 6: AI CRAWLER (UNIFORM TELEPORT)
# =========================================
def run_ai_crawler():
    print("\n=== AI WEB CRAWLER (UNIFORM) ===")

    graph = small_web_graph()
    nodes = list(graph.keys())

    ranks = pagerank_graph(graph, nodes, p=0.85, iterations=10)

    sorted_pages = sorted(ranks.items(), key=lambda x: x[1], reverse=True)

    print("\nTop URLs to Crawl:")
    for url, score in sorted_pages:
        print(f"{url} → {score:.4f}")


# =========================================
# SECTION 7: BIASED TELEPORTATION q
# =========================================
def biased_q():
    return {
        "https://siteA.com": 0.8, # Strong bias towards siteA
        "https://siteB.com": 0.1,
        "https://siteC.com": 0.1
    }


# =========================================
# SECTION 8: PAGERANK WITH q
# =========================================
def pagerank_with_q(graph, nodes, q, p=0.85, iterations=10):
    n = len(nodes)
    rank = {node: 1/n for node in nodes}

    for _ in range(iterations):
        new_rank = {node: 0 for node in nodes}

        # biased teleportation
        for node in nodes:
            new_rank[node] += (1 - p) * q[node]

        # link-following
        for node in graph:
            out_links = graph[node]

            if len(out_links) == 0:
                continue

            share = rank[node] / len(out_links)

            for dest in out_links:
                new_rank[dest] += p * share

        rank = new_rank

    return rank


# =========================================
# SECTION 9: AI CRAWLER WITH BIAS
# =========================================
def run_ai_crawler_with_bias():
    print("\n=== AI WEB CRAWLER (BIASED q) ===")

    graph = small_web_graph()
    nodes = list(graph.keys())

    q = biased_q()

    ranks = pagerank_with_q(graph, nodes, q, p=0.85, iterations=10)

    sorted_pages = sorted(ranks.items(), key=lambda x: x[1], reverse=True)

    print("\nTop URLs to Crawl (with bias):")
    for url, score in sorted_pages:
        print(f"{url} → {score:.4f}")


# =========================================
# MAIN EXECUTION
# =========================================
if __name__ == "__main__":
    # 1. Small graph demonstration with different p values
    pagerank_small(0.15)
    pagerank_small(0.85)

    # 2. Large dataset
    print("\nLoading large dataset...")
    graph, nodes = load_graph("web-Google_10k.txt")

    print(f"Total nodes: {len(nodes)}")

    print("\nRunning PageRank on large dataset...")
    ranks = pagerank_graph(graph, nodes, p=0.85, iterations=10)
    print_top_k(ranks, k=10)


    # 3. AI crawler (uniform)
    run_ai_crawler()

    # 4. AI crawler (biased teleportation q)
    run_ai_crawler_with_bias()

    