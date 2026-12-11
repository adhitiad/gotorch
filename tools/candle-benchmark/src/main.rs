// Isolated Candle CPU comparison harness for GoTorch TASK_37 (T37.2).
//
// This binary is NOT part of the GoTorch Go module: it is a standalone
// Cargo project (Apache-2.0; Candle itself is MIT/Apache-2.0) that measures
// the same shapes/dtypes as tools/pytorch-benchmark and the selected Go
// benchmarks (named per workload) on the same host, with correctness
// verified against an f64 reference before timing. Results are written as
// JSON (schema "candle-benchmark/1"); this mirrors the per-framework
// isolated-harness precedent of pytorch-benchmark/1 and does not introduce
// a second GoTorch result format.
//
// Thread budget: Candle's CPU kernels parallelize through rayon; set
// RAYON_NUM_THREADS before launching to pick a stratum (recorded in the
// JSON environment block). Default when unset is the library default.

use candle_core::{DType, Device, Tensor};
use std::time::Instant;

const CANDLE_VERSION: &str = "0.11.1";

fn pattern(n: usize, seed: f32) -> Vec<f32> {
    // Mirrors the Go/PyTorch harness pattern: seed + ((i % 31) - 15) / 32.
    (0..n)
        .map(|i| seed + ((i % 31) as f32 - 15.0) / 32.0)
        .collect()
}

fn check_close(name: &str, got: &[f32], want: &[f64], atol: f64) {
    assert_eq!(got.len(), want.len(), "{name}: length mismatch");
    let mut max_diff = 0.0f64;
    for (g, w) in got.iter().zip(want.iter()) {
        let d = (*g as f64 - *w).abs();
        if d > max_diff {
            max_diff = d;
        }
    }
    assert!(
        max_diff.is_finite() && max_diff <= atol,
        "{name}: max abs diff {max_diff} exceeds {atol}"
    );
}

fn to_vec(t: &Tensor) -> Vec<f32> {
    t.flatten_all()
        .expect("flatten")
        .to_dtype(DType::F32)
        .expect("dtype")
        .to_vec1::<f32>()
        .expect("to_vec1")
}

struct Workload {
    name: &'static str,
    go_equivalent: &'static str,
    run: Box<dyn FnMut() -> Result<Tensor, candle_core::Error>>,
}

fn calibrate(run: &mut dyn FnMut() -> Result<Tensor, candle_core::Error>, target_secs: f64) -> usize {
    let mut reps = 1usize;
    loop {
        let start = Instant::now();
        for _ in 0..reps {
            std::hint::black_box(run().unwrap());
        }
        if start.elapsed().as_secs_f64() >= target_secs || reps >= 1_000_000 {
            return reps;
        }
        reps *= 2;
    }
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn measure(w: &mut Workload, samples: usize, target_secs: f64) -> String {
    // Warmup (untimed), then calibrate, then timed samples.
    for _ in 0..3 {
        std::hint::black_box((w.run)().unwrap());
    }
    let reps = calibrate(&mut *w.run, target_secs);
    let mut ns: Vec<f64> = Vec::new();
    for _ in 0..samples {
        let start = Instant::now();
        for _ in 0..reps {
            std::hint::black_box((w.run)().unwrap());
        }
        ns.push(start.elapsed().as_secs_f64() * 1e9 / reps as f64);
    }
    let med = median(ns.clone());
    let mean = ns.iter().sum::<f64>() / ns.len() as f64;
    let var = ns.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / ns.len() as f64;
    let cv = var.sqrt() / med * 100.0;
    println!(
        "{:<28} median={:>12.0} ns/op cv={:.2}%",
        w.name, med, cv
    );
    format!(
        "    {{\"workload\": \"{}\", \"mode\": \"eager\", \"status\": \"ok\", \"reps_per_sample\": {}, \"samples_ns_per_op\": [{}], \"median_ns_per_op\": {}, \"cv_percent\": {}, \"equivalence\": \"f32 tolerance vs f64 reference\", \"go_equivalent\": \"{}\"}}",
        w.name,
        reps,
        ns.iter().map(|x| format!("{x:.3}")).collect::<Vec<_>>().join(", "),
        med,
        cv,
        w.go_equivalent
    )
}

fn mlp_weights() -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    // Deterministic xorshift weights in (-0.1, 0.1); the same generated
    // arrays feed the f64 reference below, so this is self-verification of
    // the matmul/relu composition, matching the PyTorch harness approach.
    let mut state: u64 = 1234;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        ((state % 2001) as f32 / 10000.0) - 0.1
    };
    let w1: Vec<f32> = (0..64 * 64).map(|_| next()).collect();
    let w2: Vec<f32> = (0..64 * 10).map(|_| next()).collect();
    (w1, vec![0.0; 64], w2, vec![0.0; 10])
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let output = args.get(1).map(|s| s.as_str()).unwrap_or("results.json");
    let samples = 5usize;
    let target_secs = 0.2;
    let device = Device::Cpu;

    // --- build workloads with verification before timing ---
    let mut workloads: Vec<Workload> = Vec::new();

    {
        let a = pattern(65536, 1.0);
        let b = pattern(65536, 2.0);
        let ta = Tensor::new(a.clone(), &device).unwrap();
        let tb = Tensor::new(b.clone(), &device).unwrap();
        let want: Vec<f64> = a.iter().zip(&b).map(|(x, y)| *x as f64 + *y as f64).collect();
        check_close("add", &to_vec(&(&ta + &tb).unwrap()), &want, 1e-6);
        workloads.push(Workload {
            name: "elementwise-add-n65536",
            go_equivalent: "BenchmarkCPUElementwise/purego-reference/add/float32/contiguous/n=65536",
            run: Box::new(move || &ta + &tb),
        });
    }
    {
        let a = pattern(65536, 0.0);
        let ta = Tensor::new(a.clone(), &device).unwrap();
        let want: Vec<f64> = a.iter().map(|x| (*x as f64).max(0.0)).collect();
        check_close("relu", &to_vec(&ta.relu().unwrap()), &want, 1e-6);
        workloads.push(Workload {
            name: "elementwise-relu-n65536",
            go_equivalent: "BenchmarkCPUElementwiseUnary/purego-reference/relu/float32/contiguous/n=65536",
            run: Box::new(move || ta.relu()),
        });
    }
    {
        let a = pattern(1048576, 1.0);
        let ta = Tensor::new(a.clone(), &device).unwrap();
        let want: f64 = a.iter().map(|x| *x as f64).sum();
        let got = ta.sum_all().unwrap().to_scalar::<f32>().unwrap() as f64;
        assert!((got - want).abs() <= 1e-2 + 1e-4 * want.abs(), "sum: got {got} want {want}");
        workloads.push(Workload {
            name: "reduction-sum-n1048576",
            go_equivalent: "BenchmarkCPUReduction/sum/float32/n=1048576",
            run: Box::new(move || ta.sum_all()),
        });
    }
    for n in [64usize, 256] {
        let a = pattern(n * n, 1.0);
        let b = pattern(n * n, 2.0);
        let ta = Tensor::new(a.clone(), &device).unwrap().reshape((n, n)).unwrap();
        let tb = Tensor::new(b.clone(), &device).unwrap().reshape((n, n)).unwrap();
        let mut want = vec![0.0f64; n * n];
        for i in 0..n {
            for k in 0..n {
                let av = a[i * n + k] as f64;
                for j in 0..n {
                    want[i * n + j] += av * b[k * n + j] as f64;
                }
            }
        }
        check_close(&format!("matmul{n}"), &to_vec(&ta.matmul(&tb).unwrap()), &want, 1e-3);
        workloads.push(Workload {
            name: if n == 64 { "matmul-n64" } else { "matmul-n256" },
            go_equivalent: "BenchmarkCPUMatMulReference/float32/contiguous/n=64 (n=256: BenchmarkCPUComparativeMatMul sizes)",
            run: Box::new(move || ta.matmul(&tb)),
        });
    }
    {
        let (w1v, b1v, w2v, b2v) = mlp_weights();
        let x = pattern(64, 1.0);
        let tx = Tensor::new(x.clone(), &device).unwrap().reshape((1, 64)).unwrap();
        let tw1 = Tensor::new(w1v.clone(), &device).unwrap().reshape((64, 64)).unwrap();
        let tb1 = Tensor::new(b1v.clone(), &device).unwrap().reshape((1, 64)).unwrap();
        let tw2 = Tensor::new(w2v.clone(), &device).unwrap().reshape((64, 10)).unwrap();
        let tb2 = Tensor::new(b2v.clone(), &device).unwrap().reshape((1, 10)).unwrap();
        let forward = |tx: &Tensor, tw1: &Tensor, tb1: &Tensor, tw2: &Tensor, tb2: &Tensor| {
            let h = tx.matmul(tw1)?.broadcast_add(tb1)?.relu()?;
            h.matmul(tw2)?.broadcast_add(tb2)?.relu()
        };
        // f64 reference from the same generated arrays.
        let mut want = vec![0.0f64; 10];
        for j in 0..10 {
            let mut acc = b2v[j] as f64;
            for i in 0..64 {
                let mut hacc = b1v[i] as f64;
                for k in 0..64 {
                    hacc += x[k] as f64 * w1v[k * 64 + i] as f64;
                }
                acc += hacc.max(0.0) * w2v[i * 10 + j] as f64;
            }
            want[j] = acc.max(0.0);
        }
        let got = forward(&tx, &tw1, &tb1, &tw2, &tb2).unwrap();
        check_close("mlp", &to_vec(&got), &want, 1e-4);
        workloads.push(Workload {
            name: "mlp-forward-batch1",
            go_equivalent: "BenchmarkCPUModelLevel/mlp-small/batch=1/mixed",
            run: Box::new(move || forward(&tx, &tw1, &tb1, &tw2, &tb2)),
        });
    }

    let rayon_threads = std::env::var("RAYON_NUM_THREADS").unwrap_or_else(|_| "library-default".into());
    let mut entries: Vec<String> = Vec::new();
    for w in workloads.iter_mut() {
        entries.push(measure(w, samples, target_secs));
    }
    let json = format!(
        "{{\n  \"schema\": \"candle-benchmark/1\",\n  \"environment\": {{\"candle\": \"{}\", \"device\": \"Cpu\", \"rayon_num_threads\": \"{}\", \"samples\": {}, \"target_seconds\": {}}},\n  \"results\": [\n{}\n  ]\n}}\n",
        CANDLE_VERSION,
        rayon_threads,
        samples,
        target_secs,
        entries.join(",\n")
    );
    std::fs::write(output, json).expect("write results");
    println!("wrote {output}");
}
