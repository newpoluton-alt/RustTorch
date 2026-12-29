//! Rust workers for scripts/benchmark-mlp.py. The script creates the shared
//! CPU inputs and parameters and checks all resulting predictions and weights.
use rusttorch::{
    Device, DeviceSpec, Result, Tensor,
    nn::{Sequential, functional},
    optim::Sgd,
    profiling::{BenchmarkOptions, benchmark},
};
use serde_json::json;
use std::{collections::BTreeMap, path::PathBuf};
use tch::nn::{self, Module, OptimizerConfig};

const LR: f64 = 0.01;

// Loading, serialization and extra verification forwards stay untimed.
fn measure(
    predictions: PathBuf,
    options: BenchmarkOptions,
    forward: impl Fn() -> Result<Tensor>,
    update: impl FnMut() -> Result<()>,
) -> Result<serde_json::Value> {
    let infer = || rusttorch::no_grad(&forward);
    let initial = infer()?;
    let inference = benchmark(options, infer, || Ok(()))?;
    let training = benchmark(options, update, || Ok(()))?;
    let final_output = infer()?;
    Tensor::write_safetensors(
        &[("initial", initial), ("final", final_output)],
        predictions,
    )?;
    Ok(json!({"inference": inference.seconds, "training": training.seconds}))
}

fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let directory = PathBuf::from(args.next().ok_or("run scripts/benchmark-mlp.py")?);
    let options = BenchmarkOptions {
        warmup: args
            .next()
            .ok_or("missing warmup")?
            .to_string_lossy()
            .parse()?,
        samples: args
            .next()
            .ok_or("missing samples")?
            .to_string_lossy()
            .parse()?,
    };
    tch::set_num_threads(1);
    tch::set_num_interop_threads(1);
    let data = Tensor::read_safetensors(directory.join("batch.safetensors"))?
        .into_iter()
        .collect::<BTreeMap<_, _>>();
    let x = &data["x"];
    let y = &data["y"];
    let weights = directory.join("initial.safetensors");

    let mut store = nn::VarStore::new(Device::Cpu);
    let raw = nn::seq()
        .add(nn::linear(
            &store.root() / "0",
            128,
            256,
            Default::default(),
        ))
        .add_fn(|x| x.relu())
        .add(nn::linear(&store.root() / "2", 256, 32, Default::default()));
    store.load(&weights)?;
    let mut raw_opt = nn::Sgd::default().build(&store, LR)?;
    let raw_times = measure(
        directory.join("tch-predictions.safetensors"),
        options,
        || Ok(raw.forward(x)),
        || {
            raw_opt.backward_step(&raw.forward(x).f_mse_loss(y, tch::Reduction::Mean)?);
            Ok(())
        },
    )?;
    store.save(directory.join("tch.safetensors"))?;

    let model = Sequential::builder()
        .linear(128, 256)
        .relu()
        .linear(256, 32)
        .build(DeviceSpec::Cpu)?;
    model.load_weights(weights)?;
    let mut opt = Sgd::builder().learning_rate(LR).build(model.var_store())?;
    let times = measure(
        directory.join("rusttorch-predictions.safetensors"),
        options,
        || model.forward_t(x, false),
        || opt.backward_step(&functional::mse_loss(&model.forward_t(x, true)?, y)?),
    )?;
    model.save_weights(directory.join("rusttorch.safetensors"))?;
    println!("{}", json!({"rusttorch": times, "tch": raw_times}));
    Ok(())
}
