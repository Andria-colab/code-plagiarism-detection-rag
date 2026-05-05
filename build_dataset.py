"""
Extract Python functions from cloned repos and build a labeled test dataset.
"""
import ast
import os
import json
import random
import re
import textwrap

random.seed(42)

CORPUS_DIR = "data/reference_corpus"
REPOS = [
    "repo_algorithms",
    "repo_keon",
    "repo_pygorithm",
    "repo_geekcomputers",
    "repo_allalgo",
]

# ── Step 1: Extract functions using AST ──────────────────────────────────────

def extract_functions_from_file(filepath):
    """Parse a Python file and extract top-level functions with ≥4 lines."""
    try:
        with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
            source = f.read()
        tree = ast.parse(source)
    except (SyntaxError, UnicodeDecodeError):
        return []

    functions = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            try:
                src = ast.get_source_segment(source, node)
                if src and len(src.strip().split("\n")) >= 4:
                    functions.append({
                        "name": node.name,
                        "source": src.strip(),
                        "file": filepath,
                        "lines": len(src.strip().split("\n")),
                    })
            except Exception:
                continue
    return functions


def collect_all_functions():
    """Walk all repos and extract functions."""
    all_funcs = []
    for repo in REPOS:
        repo_path = os.path.join(CORPUS_DIR, repo)
        if not os.path.isdir(repo_path):
            print(f"  Skipping {repo} (not found)")
            continue
        count = 0
        for root, dirs, files in os.walk(repo_path):
            # skip hidden dirs, tests, venvs
            dirs[:] = [d for d in dirs if not d.startswith(".") and d not in ("test", "tests", "__pycache__", "venv", ".git")]
            for fname in files:
                if fname.endswith(".py") and not fname.startswith("test"):
                    fpath = os.path.join(root, fname)
                    funcs = extract_functions_from_file(fpath)
                    for fn in funcs:
                        fn["repo"] = repo
                    all_funcs.extend(funcs)
                    count += len(funcs)
        print(f"  {repo}: {count} functions")
    return all_funcs


# ── Step 2: Transformations for positive examples ────────────────────────────

def rename_variables(source: str) -> str:
    """Rename local variables to generic names."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return source

    # Collect local variable names (from assignments)
    local_vars = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            if not node.id.startswith("_") and node.id not in ("self", "cls"):
                local_vars.add(node.id)

    # Create mapping
    mapping = {}
    for i, var in enumerate(sorted(local_vars)):
        mapping[var] = f"var_{i}"

    # Apply via regex (word boundary replace)
    result = source
    for old, new in mapping.items():
        result = re.sub(rf'\b{re.escape(old)}\b', new, result)
    return result


def remove_comments_and_docstrings(source: str) -> str:
    """Strip all comments and docstrings."""
    # Remove single-line comments
    result = re.sub(r'#.*$', '', source, flags=re.MULTILINE)
    # Remove docstrings (triple-quoted)
    result = re.sub(r'"""[\s\S]*?"""', '', result)
    result = re.sub(r"'''[\s\S]*?'''", '', result)
    # Remove blank lines
    lines = [l for l in result.split("\n") if l.strip()]
    return "\n".join(lines)


def reorder_helper_logic(source: str) -> str:
    """Swap independent statements where possible + rename func."""
    lines = source.split("\n")
    if len(lines) < 3:
        return source
    # Rename the function
    lines[0] = re.sub(r'def (\w+)', lambda m: f'def modified_{m.group(1)}', lines[0])
    # Try to swap two adjacent assignment lines in the body
    body_start = 1
    for i in range(body_start, len(lines) - 1):
        l1, l2 = lines[i].strip(), lines[i + 1].strip()
        if ("=" in l1 and "=" in l2 and
            not l1.startswith("if") and not l1.startswith("for") and
            not l1.startswith("return") and not l2.startswith("return") and
            not l2.startswith("if") and not l2.startswith("for")):
            lines[i], lines[i + 1] = lines[i + 1], lines[i]
            break
    return "\n".join(lines)


def combined_transform(source: str) -> str:
    """Apply all transformations."""
    s = rename_variables(source)
    s = remove_comments_and_docstrings(s)
    s = reorder_helper_logic(s)
    return s


TRANSFORMS = [
    ("variable_renaming", rename_variables),
    ("comment_removal", remove_comments_and_docstrings),
    ("reorder_and_rename", reorder_helper_logic),
    ("combined", combined_transform),
]

# ── Step 3: Negative examples ────────────────────────────────────────────────

NEGATIVE_ORIGINALS = [
    {
        "code": textwrap.dedent("""\
            def compute_average(numbers):
                if not numbers:
                    return 0
                total = 0
                for num in numbers:
                    total += num
                return total / len(numbers)"""),
        "description": "Original average computation using loop"
    },
    {
        "code": textwrap.dedent("""\
            def flatten_list(nested):
                result = []
                stack = [nested]
                while stack:
                    current = stack.pop()
                    if isinstance(current, list):
                        stack.extend(current)
                    else:
                        result.append(current)
                return result"""),
        "description": "Iterative list flattening with stack"
    },
    {
        "code": textwrap.dedent("""\
            def caesar_cipher(text, shift):
                result = []
                for char in text:
                    if char.isalpha():
                        base = ord('A') if char.isupper() else ord('a')
                        shifted = (ord(char) - base + shift) % 26 + base
                        result.append(chr(shifted))
                    else:
                        result.append(char)
                return ''.join(result)"""),
        "description": "Caesar cipher encryption"
    },
    {
        "code": textwrap.dedent("""\
            def matrix_multiply(a, b):
                rows_a, cols_a = len(a), len(a[0])
                rows_b, cols_b = len(b), len(b[0])
                if cols_a != rows_b:
                    raise ValueError("Incompatible dimensions")
                result = [[0] * cols_b for _ in range(rows_a)]
                for i in range(rows_a):
                    for j in range(cols_b):
                        for k in range(cols_a):
                            result[i][j] += a[i][k] * b[k][j]
                return result"""),
        "description": "Naive matrix multiplication"
    },
    {
        "code": textwrap.dedent("""\
            def count_words(text):
                word_freq = {}
                for word in text.lower().split():
                    cleaned = ''.join(c for c in word if c.isalnum())
                    if cleaned:
                        word_freq[cleaned] = word_freq.get(cleaned, 0) + 1
                return dict(sorted(word_freq.items(), key=lambda x: x[1], reverse=True))"""),
        "description": "Word frequency counter"
    },
    {
        "code": textwrap.dedent("""\
            def is_balanced_parens(s):
                stack = []
                mapping = {')': '(', ']': '[', '}': '{'}
                for char in s:
                    if char in mapping.values():
                        stack.append(char)
                    elif char in mapping:
                        if not stack or stack[-1] != mapping[char]:
                            return False
                        stack.pop()
                return len(stack) == 0"""),
        "description": "Balanced parentheses checker"
    },
    {
        "code": textwrap.dedent("""\
            def run_length_encode(data):
                if not data:
                    return []
                encoded = []
                count = 1
                for i in range(1, len(data)):
                    if data[i] == data[i - 1]:
                        count += 1
                    else:
                        encoded.append((data[i - 1], count))
                        count = 1
                encoded.append((data[-1], count))
                return encoded"""),
        "description": "Run-length encoding"
    },
    {
        "code": textwrap.dedent("""\
            def dijkstra(graph, start):
                distances = {node: float('inf') for node in graph}
                distances[start] = 0
                visited = set()
                while len(visited) < len(graph):
                    current = min((d, n) for n, d in distances.items() if n not in visited)[1]
                    visited.add(current)
                    for neighbor, weight in graph[current].items():
                        new_dist = distances[current] + weight
                        if new_dist < distances[neighbor]:
                            distances[neighbor] = new_dist
                return distances"""),
        "description": "Dijkstra's shortest path (naive priority)"
    },
    {
        "code": textwrap.dedent("""\
            def lcs_length(s1, s2):
                m, n = len(s1), len(s2)
                dp = [[0] * (n + 1) for _ in range(m + 1)]
                for i in range(1, m + 1):
                    for j in range(1, n + 1):
                        if s1[i-1] == s2[j-1]:
                            dp[i][j] = dp[i-1][j-1] + 1
                        else:
                            dp[i][j] = max(dp[i-1][j], dp[i][j-1])
                return dp[m][n]"""),
        "description": "Longest common subsequence length"
    },
    {
        "code": textwrap.dedent("""\
            def sieve_of_eratosthenes(limit):
                is_prime = [True] * (limit + 1)
                is_prime[0] = is_prime[1] = False
                for i in range(2, int(limit**0.5) + 1):
                    if is_prime[i]:
                        for j in range(i*i, limit + 1, i):
                            is_prime[j] = False
                return [i for i in range(2, limit + 1) if is_prime[i]]"""),
        "description": "Sieve of Eratosthenes"
    },
    {
        "code": textwrap.dedent("""\
            def knapsack_01(weights, values, capacity):
                n = len(weights)
                dp = [[0] * (capacity + 1) for _ in range(n + 1)]
                for i in range(1, n + 1):
                    for w in range(capacity + 1):
                        if weights[i-1] <= w:
                            dp[i][w] = max(dp[i-1][w], dp[i-1][w - weights[i-1]] + values[i-1])
                        else:
                            dp[i][w] = dp[i-1][w]
                return dp[n][capacity]"""),
        "description": "0/1 Knapsack dynamic programming"
    },
    {
        "code": textwrap.dedent("""\
            def topological_sort(graph):
                in_degree = {u: 0 for u in graph}
                for u in graph:
                    for v in graph[u]:
                        in_degree[v] = in_degree.get(v, 0) + 1
                queue = [u for u in in_degree if in_degree[u] == 0]
                result = []
                while queue:
                    node = queue.pop(0)
                    result.append(node)
                    for neighbor in graph.get(node, []):
                        in_degree[neighbor] -= 1
                        if in_degree[neighbor] == 0:
                            queue.append(neighbor)
                return result"""),
        "description": "Topological sort (Kahn's algorithm)"
    },
    {
        "code": textwrap.dedent("""\
            def edit_distance(s1, s2):
                m, n = len(s1), len(s2)
                dp = [[0] * (n + 1) for _ in range(m + 1)]
                for i in range(m + 1):
                    dp[i][0] = i
                for j in range(n + 1):
                    dp[0][j] = j
                for i in range(1, m + 1):
                    for j in range(1, n + 1):
                        if s1[i-1] == s2[j-1]:
                            dp[i][j] = dp[i-1][j-1]
                        else:
                            dp[i][j] = 1 + min(dp[i-1][j], dp[i][j-1], dp[i-1][j-1])
                return dp[m][n]"""),
        "description": "Levenshtein edit distance"
    },
    {
        "code": textwrap.dedent("""\
            def tower_of_hanoi(n, source='A', target='C', auxiliary='B'):
                moves = []
                def solve(n, src, tgt, aux):
                    if n == 1:
                        moves.append((src, tgt))
                        return
                    solve(n - 1, src, aux, tgt)
                    moves.append((src, tgt))
                    solve(n - 1, aux, tgt, src)
                solve(n, source, target, auxiliary)
                return moves"""),
        "description": "Tower of Hanoi recursive solver"
    },
    {
        "code": textwrap.dedent("""\
            def json_flatten(data, prefix=''):
                items = {}
                if isinstance(data, dict):
                    for key, value in data.items():
                        new_key = f"{prefix}.{key}" if prefix else key
                        items.update(json_flatten(value, new_key))
                elif isinstance(data, list):
                    for i, value in enumerate(data):
                        new_key = f"{prefix}[{i}]"
                        items.update(json_flatten(value, new_key))
                else:
                    items[prefix] = data
                return items"""),
        "description": "Flatten nested JSON to dot-notation"
    },
]

# ── Step 4: Build test dataset ───────────────────────────────────────────────

def build_test_dataset(all_funcs):
    """Create 30+ labeled test cases: ~16 positive, ~16 negative."""
    test_cases = []
    case_id = 0

    # ─ Filter for good candidate functions (8-50 lines, not too short) ─
    candidates = [f for f in all_funcs if 6 <= f["lines"] <= 60 and not f["name"].startswith("_")]
    random.shuffle(candidates)
    candidates = candidates[:50]  # take a pool

    # ─ Positive examples: transform real repo functions ─
    used = set()
    for fn in candidates:
        if case_id >= 16:
            break
        if fn["name"] in used:
            continue
        used.add(fn["name"])

        transform_name, transform_fn = TRANSFORMS[case_id % len(TRANSFORMS)]
        transformed = transform_fn(fn["source"])
        if transformed == fn["source"]:
            # transformation was no-op, try combined
            transformed = combined_transform(fn["source"])
            transform_name = "combined"

        test_cases.append({
            "id": case_id,
            "query_code": transformed,
            "source_function": fn["name"],
            "source_repo": fn["repo"],
            "source_file": fn["file"],
            "original_code": fn["source"],
            "label": 1,
            "transformation": transform_name,
            "description": f"Plagiarized from {fn['repo']}::{fn['name']} via {transform_name}",
        })
        case_id += 1

    # ─ Negative examples: original code with different implementations ─
    for neg in NEGATIVE_ORIGINALS:
        test_cases.append({
            "id": case_id,
            "query_code": neg["code"],
            "source_function": None,
            "source_repo": None,
            "source_file": None,
            "original_code": None,
            "label": 0,
            "transformation": None,
            "description": f"Original code: {neg['description']}",
        })
        case_id += 1

    print(f"\nDataset: {sum(1 for t in test_cases if t['label']==1)} positive, "
          f"{sum(1 for t in test_cases if t['label']==0)} negative, "
          f"{len(test_cases)} total")
    return test_cases


# ── Main ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    print("Extracting functions from repos...")
    all_funcs = collect_all_functions()
    print(f"\nTotal functions extracted: {len(all_funcs)}")

    # Save reference corpus metadata
    corpus = []
    for fn in all_funcs:
        corpus.append({
            "name": fn["name"],
            "source": fn["source"],
            "repo": fn["repo"],
            "file": fn["file"],
            "lines": fn["lines"],
        })
    with open("data/reference_corpus.json", "w") as f:
        json.dump(corpus, f, indent=2)
    print(f"Saved {len(corpus)} functions to data/reference_corpus.json")

    # Build test dataset
    test_cases = build_test_dataset(all_funcs)
    with open("data/test_dataset.json", "w") as f:
        json.dump(test_cases, f, indent=2)
    print(f"Saved {len(test_cases)} test cases to data/test_dataset.json")
