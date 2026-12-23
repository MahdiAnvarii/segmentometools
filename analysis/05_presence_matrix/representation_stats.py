
import numpy as np
from collections import Counter, defaultdict

# ============================================================
# 0. LOAD DATA
# ============================================================

representingPairs = np.load(
    "representingPairs.npy",
    mmap_mode="r"
)

n_pairs = len(representingPairs)

print("=" * 75)
print("SEGMENTOME REPRESENTATION ANALYSIS")
print("=" * 75)
print(f"Qualifying pairs: {n_pairs:,}")


# ============================================================
# 1. SEGMENT-LENGTH DISTRIBUTIONS
# ============================================================

print("\nCalculating segment-length distributions...")

lengthA = (
    representingPairs["end_A"].astype(np.int64)
    - representingPairs["start_A"].astype(np.int64)
)

lengthB = (
    representingPairs["end_B"].astype(np.int64)
    - representingPairs["start_B"].astype(np.int64)
)

pairEndpointLengths = np.concatenate([lengthA, lengthB])

# Build structured interval array to deduplicate intervals.
interval_dtype = np.dtype([
    ("chrom", representingPairs["chrom_id"].dtype),
    ("start", np.int64),
    ("end", np.int64),
])

allIntervals = np.empty(
    2 * n_pairs,
    dtype=interval_dtype
)

allIntervals["chrom"] = np.concatenate([
    representingPairs["chrom_id"],
    representingPairs["chrom_id"]
])

allIntervals["start"] = np.concatenate([
    representingPairs["start_A"],
    representingPairs["start_B"]
])

allIntervals["end"] = np.concatenate([
    representingPairs["end_A"],
    representingPairs["end_B"]
])

uniqueIntervals = np.unique(allIntervals)

uniqueLengths = (
    uniqueIntervals["end"] - uniqueIntervals["start"]
)

del allIntervals


def report_distribution(name, lengths):
    lengths = np.asarray(lengths, dtype=np.int64)

    print("\n" + "=" * 75)
    print(name)
    print("=" * 75)

    print(f"Observations:    {len(lengths):,}")
    print(f"Minimum:         {lengths.min():,} bp")
    print(f"Q1 (25%):        {np.percentile(lengths, 25):,.2f} bp")
    print(f"Median:          {np.percentile(lengths, 50):,.2f} bp")
    print(f"Mean:            {lengths.mean():,.2f} bp")
    print(f"Q3 (75%):        {np.percentile(lengths, 75):,.2f} bp")
    print(f"95th percentile: {np.percentile(lengths, 95):,.2f} bp")
    print(f"99th percentile: {np.percentile(lengths, 99):,.2f} bp")
    print(f"Maximum:         {lengths.max():,} bp")

    bins = [
        (0, 100),
        (101, 200),
        (201, 500),
        (501, 1_000),
        (1_001, 2_000),
        (2_001, 5_000),
        (5_001, 10_000),
        (10_001, 50_000),
        (50_001, np.inf),
    ]

    print("\nLength bins:")
    print(f"{'Length (bp)':<20}{'Count':>15}{'Percentage':>15}")

    for low, high in bins:
        mask = (lengths >= low) & (lengths <= high)
        count = int(mask.sum())
        percentage = 100 * count / len(lengths)

        label = (
            f"{low:,}+"
            if high == np.inf
            else f"{low:,}-{int(high):,}"
        )

        print(f"{label:<20}{count:>15,}{percentage:>14.3f}%")


report_distribution(
    "UNIQUE INTERVALS IN QUALIFYING PAIRS",
    uniqueLengths
)

report_distribution(
    "PAIR-WEIGHTED INTERVAL ENDPOINTS",
    pairEndpointLengths
)

print(
    "\nUnique intervals in qualifying pairs:",
    f"{len(uniqueIntervals):,}"
)


# ============================================================
# 2. RECONSTRUCT CONNECTED GROUPS
# ============================================================

print("\nBuilding connected groups...")

intervalToID = {}
intervals = []
parent = []
rank = []


def get_interval_id(chrom, start, end):
    interval = (int(chrom), int(start), int(end))

    idx = intervalToID.get(interval)

    if idx is None:
        idx = len(intervals)
        intervalToID[interval] = idx
        intervals.append(interval)
        parent.append(idx)
        rank.append(0)

    return idx


def find(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


def union(a, b):
    rootA = find(a)
    rootB = find(b)

    if rootA == rootB:
        return

    if rank[rootA] < rank[rootB]:
        rootA, rootB = rootB, rootA

    parent[rootB] = rootA

    if rank[rootA] == rank[rootB]:
        rank[rootA] += 1


for i, p in enumerate(representingPairs):
    chrom = int(p["chrom_id"])

    a = get_interval_id(chrom, p["start_A"], p["end_A"])
    b = get_interval_id(chrom, p["start_B"], p["end_B"])

    union(a, b)

    if (i + 1) % 2_000_000 == 0:
        print(
            f"Processed {i + 1:,}/{n_pairs:,} pairs; "
            f"{len(intervals):,} unique intervals"
        )

n_intervals = len(intervals)

print(f"Unique intervals in pairs: {n_intervals:,}")


# ============================================================
# 3. CONNECTED-GROUP SIZE DISTRIBUTION
# ============================================================

print("Calculating group sizes...")

groupSizes = Counter(find(i) for i in range(n_intervals))
sizes = np.fromiter(groupSizes.values(), dtype=np.int64)

print("\n" + "=" * 75)
print("CONNECTED-GROUP DIAGNOSTICS")
print("=" * 75)

print(f"Intervals appearing in pairs: {n_intervals:,}")
print(f"Connected groups:             {len(sizes):,}")
print(f"Singleton groups:             {np.sum(sizes == 1):,}")
print(f"Multi-interval groups:        {np.sum(sizes > 1):,}")
print(f"Intervals in multi-groups:    {sizes[sizes > 1].sum():,}")
print(f"Largest group size:           {sizes.max():,}")

bins = [
    (1, 1),
    (2, 2),
    (3, 5),
    (6, 10),
    (11, 20),
    (21, 50),
    (51, 100),
    (101, 500),
    (501, 1_000),
    (1_001, np.inf),
]

print("\nGROUP-SIZE DISTRIBUTION")
print(f"{'Group size':<18}{'Groups':>15}{'Intervals':>18}")

for low, high in bins:
    mask = (sizes >= low) & (sizes <= high)
    count = int(mask.sum())
    interval_count = int(sizes[mask].sum())

    label = (
        f"{low}+"
        if high == np.inf
        else str(low) if low == high
        else f"{low}-{int(high)}"
    )

    print(f"{label:<18}{count:>15,}{interval_count:>18,}")

print("\nGROUP-SIZE PERCENTILES")

for percentile in [50, 75, 90, 95, 99, 99.9]:
    print(
        f"{percentile:>5}%: "
        f"{np.percentile(sizes, percentile):,.1f} intervals"
    )


# ============================================================
# 4. IDENTIFY THE LARGEST GROUP
# ============================================================

largestRoot = max(groupSizes, key=groupSizes.get)
largestSize = groupSizes[largestRoot]

largestIDs = [
    i for i in range(n_intervals)
    if find(i) == largestRoot
]

print("\n" + "=" * 75)
print("LARGEST CONNECTED GROUP")
print("=" * 75)
print(f"Group size: {largestSize:,} intervals")


# ============================================================
# 5. EXTRACT DIRECT PAIRS IN THE LARGEST GROUP
# ============================================================

largestIDSet = set(largestIDs)
adjacency = defaultdict(list)
largestEdges = []

print("Extracting direct relationships in the largest group...")

for p in representingPairs:
    chrom = int(p["chrom_id"])

    intervalA = (
        chrom, int(p["start_A"]), int(p["end_A"])
    )
    intervalB = (
        chrom, int(p["start_B"]), int(p["end_B"])
    )

    a = intervalToID[intervalA]
    b = intervalToID[intervalB]

    if a in largestIDSet and b in largestIDSet:
        ratio = float(p["overlap_ratio"])

        adjacency[a].append((b, ratio))
        adjacency[b].append((a, ratio))

        largestEdges.append((a, b, ratio))


# ============================================================
# 6. PRINT ALL INTERVALS AND THEIR DIRECT PARTNERS
# ============================================================

print("\n" + "=" * 100)
print("LARGEST GROUP: INTERVALS AND DIRECT QUALIFYING PARTNERS")
print("=" * 100)

orderedIDs = sorted(
    largestIDs,
    key=lambda i: (
        intervals[i][0],
        intervals[i][1],
        intervals[i][2]
    )
)

for i in orderedIDs:
    chrom, start, end = intervals[i]
    length = end - start
    partners = sorted(
        adjacency[i],
        key=lambda x: intervals[x[0]]
    )

    print(
        f"\nchr{chrom}:{start:,}-{end:,} "
        f"| length={length:,} bp "
        f"| direct partners={len(partners)}"
    )

    for j, ratio in partners:
        c2, s2, e2 = intervals[j]

        print(
            f"    <-> chr{c2}:{s2:,}-{e2:,} "
            f"| length={e2-s2:,} bp "
            f"| overlap ratio={ratio:.6f}"
        )

print("\nLargest group summary:")
print(f"Intervals: {len(largestIDs):,}")
print(f"Direct qualifying pairs: {len(largestEdges):,}")
print(
    "Intervals with no direct partner:",
    sum(len(adjacency[i]) == 0 for i in largestIDs)
)

print("\nAnalysis complete.")
