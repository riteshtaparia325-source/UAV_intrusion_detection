import onnxruntime as ort
import numpy as np
import time
import os
import json
import tracemalloc

def main():
    model_path = os.path.expanduser('~/uav_ids_ws/ml_ids/saved_models/ids_model.onnx')
    results_dir = os.path.expanduser('~/uav_ids_ws/ml_ids/results')
    
    print(">>> Initializing ONNX Runtime CPU Execution Provider...")
    # Configure threading to mirror Raspberry Pi 5 core allocation
    sess_options = ort.SessionOptions()
    sess_options.intra_op_num_threads = 2
    sess_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    
    session = ort.InferenceSession(model_path, sess_options, providers=['CPUExecutionProvider'])
    input_name = session.get_inputs()[0].name
    
    # Single-window input: shape (1, 30, 10)
    dummy_window = np.random.randn(1, 30, 10).astype(np.float32)
    
    # 1. Warm-up passes (100 iterations) to warm CPU instruction cache and branch predictor
    print(">>> Warming up runtime engine (100 passes)...")
    for _ in range(100):
        _ = session.run(None, {input_name: dummy_window})
        
    # 2. Timed benchmark passes (1,000 iterations)
    num_runs = 1000
    latencies = []
    
    tracemalloc.start()
    print(f">>> Running {num_runs} timed single-window inference cycles...")
    for _ in range(num_runs):
        t0 = time.perf_counter()
        _ = session.run(None, {input_name: dummy_window})
        t1 = time.perf_counter()
        latencies.append((t1 - t0) * 1000.0) # Convert to milliseconds
        
    current_mem, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    
    latencies = np.array(latencies)
    mean_lat = float(np.mean(latencies))
    median_lat = float(np.median(latencies))
    p95_lat = float(np.percentile(latencies, 95))
    p99_lat = float(np.percentile(latencies, 99))
    min_lat = float(np.min(latencies))
    max_lat = float(np.max(latencies))
    throughput_fps = float(1000.0 / mean_lat)
    
    # 20 Hz loop budget is 50.0 ms
    loop_budget_ms = 50.0
    cpu_duty_cycle = (mean_lat / loop_budget_ms) * 100.0
    
    print("\n" + "="*55)
    print("      EDGE COMPUTING LATENCY & RESOURCE PROFILE")
    print("="*55)
    print(f"  Model File Size:          {os.path.getsize(model_path)/1024.0:.2f} KB")
    print(f"  Mean Latency:             {mean_lat:.3f} ms")
    print(f"  Median (P50) Latency:     {median_lat:.3f} ms")
    print(f"  P95 Latency:              {p95_lat:.3f} ms")
    print(f"  P99 Latency:              {p99_lat:.3f} ms")
    print(f"  Throughput:               {throughput_fps:.1f} inferences/sec")
    print(f"  Real-Time Loop Budget:    {loop_budget_ms:.1f} ms (@ 20 Hz)")
    print(f"  Real-Time CPU Duty Cycle: {cpu_duty_cycle:.2f}% of 20 Hz tick")
    print(f"  Peak Working Memory:      {peak_mem / (1024.0 * 1024.0):.3f} MB")
    print("="*55)
    
    benchmarks = {
        'model_size_kb': os.path.getsize(model_path) / 1024.0,
        'mean_latency_ms': mean_lat,
        'median_latency_ms': median_lat,
        'p95_latency_ms': p95_lat,
        'p99_latency_ms': p99_lat,
        'min_latency_ms': min_lat,
        'max_latency_ms': max_lat,
        'throughput_fps': throughput_fps,
        'real_time_duty_cycle_percent': cpu_duty_cycle,
        'peak_memory_mb': peak_mem / (1024.0 * 1024.0)
    }
    
    out_file = os.path.join(results_dir, 'edge_benchmark_metrics.json')
    with open(out_file, 'w') as f:
        json.dump(benchmarks, f, indent=4)
        
    print(f">>> Edge benchmark metrics saved to: {out_file}")

if __name__ == '__main__':
    main()