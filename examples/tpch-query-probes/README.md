# tpch-query-probes

Query-driven extractor for TPC-H SF10 parquet data that materializes:

1. a unique build-side `.keys` domain for a candidate join,
2. a duplicate-preserving probe stream file for the corresponding fact-side key
   accesses, and
3. summary JSON with probe cardinality and skew statistics.

Current query/join targets:

- `q5_supplier_lineitem`
- `q8_part_lineitem`
- `q21_supplier_lineitem`

The output is intended for downstream PerfectHash and cuCollections lookup
benchmarks on realistic probe streams instead of the current unique-key
microbenchmarks.

## Usage

```bash
PYTHONPATH=/tmp/tpch_duckdb python examples/tpch-query-probes/extract_tpch_query_probes.py \
  --dataset-root /mnt/data/tpch/scale-10 \
  --output-root /mnt/data/tpch/scale-10/query-probes
```

If `duckdb` is installed elsewhere, the script will use the normal import path.

## Q21 supplier lookups

The build keys are suppliers in Saudi Arabia. For each finalized order with
at least two distinct suppliers and exactly one late supplier, the default
`q21_supplier_lineitem` stream contains one probe per late line item, sorted
by order key. Two late items from the same supplier produce two probes. A late
supplier outside Saudi Arabia produces a lookup miss.

Add `--q21-postfilter` to the extraction command for an all-hit control.
This writes `q21_supplier_lineitem_postfilter` in place of the default Q21
candidate. It retains only probes matching a build key. Use separate output
roots to keep both runs' `summary.csv` files.

Regenerate older `q21_supplier_lineitem` data before comparing lookup rates.
Earlier versions filtered probes to Saudi suppliers and counted line items
when deciding how many suppliers an order had.

## Hot and cold partitions

```bash
python examples/tpch-query-probes/partition_hot_subset.py \
  --candidate-dir /mnt/data/tpch/scale-10/query-probes/q21_supplier_lineitem
```

The partitioner checks the lengths of all four binary inputs against
`summary.json` before writing outputs. In each partition summary, `hit_mass`
is the fraction of probes matching the selected hot build keys. The remaining
fraction, `miss_mass`, includes both cold build keys and lookup misses.

Run the regression tests without DuckDB or a dataset with
`python examples/tpch-query-probes/test_partition_hot_subset.py`.
