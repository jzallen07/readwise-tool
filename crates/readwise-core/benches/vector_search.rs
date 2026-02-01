//! Benchmarks for vector search performance.

use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use readwise_core::VectorStore;
use std::path::PathBuf;

fn generate_test_data(count: usize, dims: usize) -> (Vec<i64>, Vec<f32>) {
    let ids: Vec<i64> = (0..count as i64).collect();
    let vectors: Vec<f32> = (0..count * dims)
        .map(|i| ((i % 256) as f32 - 128.0) / 128.0)
        .collect();
    (ids, vectors)
}

fn bench_vector_search(c: &mut Criterion) {
    let temp_dir = tempfile::tempdir().unwrap();
    let dims = 768;

    // Create test stores of different sizes
    let sizes = [1000, 10000, 50000];

    let mut group = c.benchmark_group("vector_search");

    for size in sizes {
        let (ids, vectors) = generate_test_data(size, dims);

        let store = VectorStore::rebuild(
            temp_dir.path(),
            &ids,
            &vectors,
            dims,
            "bench-model",
            true, // quantized
        )
        .unwrap();

        // Random query vector
        let query: Vec<f32> = (0..dims)
            .map(|i| ((i * 7) % 256) as f32 / 256.0 - 0.5)
            .collect();

        group.throughput(Throughput::Elements(size as u64));
        group.bench_with_input(BenchmarkId::new("int8", size), &query, |b, query| {
            b.iter(|| black_box(store.search(query, 10).unwrap()))
        });
    }

    group.finish();
}

fn bench_quantization(c: &mut Criterion) {
    let temp_dir = tempfile::tempdir().unwrap();
    let dims = 768;
    let size = 10000;

    let (ids, vectors) = generate_test_data(size, dims);

    let mut group = c.benchmark_group("quantization");

    // Benchmark store creation with quantization
    group.bench_function("build_int8", |b| {
        b.iter(|| {
            VectorStore::rebuild(
                temp_dir.path(),
                &ids,
                &vectors,
                dims,
                "bench-model",
                true,
            )
            .unwrap()
        })
    });

    group.bench_function("build_f32", |b| {
        b.iter(|| {
            VectorStore::rebuild(
                temp_dir.path(),
                &ids,
                &vectors,
                dims,
                "bench-model",
                false,
            )
            .unwrap()
        })
    });

    group.finish();
}

criterion_group!(benches, bench_vector_search, bench_quantization);
criterion_main!(benches);
