//! Train, resume, and export a small CPU image classifier.
//! Run `cargo run --example cnn` or add `--features vision -- IMAGES_IDX LABELS_IDX`.

use rusttorch::{
    DeviceSpec, Tensor,
    checkpoint::{self, CheckpointLimits, TrainingCheckpoint},
    deployment::{
        DType, Dimension, Dimension::Known, Model, Operation, Operator, Program, StateRole, Tree,
        ValueSpec,
    },
    nn::{ConvConfig, MaxPool2d, Sequential, functional},
    no_grad,
    optim::{Adam, Optimizer},
    reproducibility::RuntimeConfig,
};
use std::{
    error::Error,
    ffi::OsString,
    fs,
    time::{SystemTime, UNIX_EPOCH},
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

// Two training batches and one held-out batch, all in a fixed order.
const BATCH: i64 = 16;
const COUNT: i64 = 3 * BATCH;

fn samples(paths: &[OsString]) -> Result<(Tensor, Tensor)> {
    match paths {
        [] => {
            println!("Using synthetic grayscale stripes.");
            let mut pixels = vec![0_f32; COUNT as usize * 28 * 28];
            let mut labels = Vec::new();
            for (i, image) in pixels
                .as_chunks_mut::<{ 28 * 28 }>()
                .0
                .iter_mut()
                .enumerate()
            {
                let class = i % 10;
                labels.push(class as i64);
                for row in image
                    .as_chunks_mut::<28>()
                    .0
                    .iter_mut()
                    .skip(i % 5)
                    .take(22)
                {
                    row[3 + 2 * class] = 1.;
                }
            }
            Ok((
                Tensor::from_slice(&pixels).reshape([COUNT, 1, 28, 28]),
                Tensor::from_slice(&labels),
            ))
        }
        #[cfg(feature = "vision")]
        [images, labels] => {
            use rusttorch::{
                Kind,
                data::{DataLoader, ResourceLimits},
                vision::Mnist,
            };
            let limits = ResourceLimits {
                max_image_dimension: 28,
                ..Default::default()
            };
            let data = Mnist::open(images, labels, limits)?;
            let mut loader = DataLoader::builder(data)
                .batch_size(COUNT as usize)
                .build()?;
            let batch = loader.iter().next().ok_or("empty MNIST pair")??;
            if batch.images.size() != [COUNT, 3, 28, 28] {
                return Err("expected at least 48 MNIST records of size 28×28".into());
            }
            // The vision reader repeats the grayscale channel to produce RGB.
            let x = batch
                .images
                .f_narrow(1, 0, 1)?
                .f_to_kind(Kind::Float)?
                .f_div_scalar(255.)?;
            let y = batch
                .labels
                .into_iter()
                .collect::<Option<Vec<_>>>()
                .ok_or("missing class label")?;
            println!("Using the first {COUNT} local MNIST records.");
            Ok((x, Tensor::from_slice(&y)))
        }
        _ => {
            Err("usage: cargo run --example cnn --features vision -- IMAGES_IDX LABELS_IDX".into())
        }
    }
}

fn classifier() -> Result<(Sequential, Optimizer)> {
    let mut model = Sequential::builder()
        .conv2d(ConvConfig::new(1, 4, [3, 3]).padding([1, 1]))
        .relu()
        .layer(|_| MaxPool2d::new([2, 2]))
        .flatten(1, -1)
        .linear(4 * 14 * 14, 10)
        .build(DeviceSpec::Cpu)?;
    model.train();
    let optimizer = Adam::builder()
        .learning_rate(0.003)
        .build(model.var_store())?;
    Ok((model, optimizer))
}

fn portable(model: &Sequential) -> Result<Model> {
    // Sequential names parameters by layer position, including parameterless layers.
    let batch = Dimension::Symbol {
        name: "batch".into(),
        min: 1,
        max: Some(BATCH),
    };
    let program = Program::new(
        vec![ValueSpec::new(
            "x",
            DType::Float,
            vec![batch, Known(1), Known(28), Known(28)],
        )],
        vec![
            Operation::new(
                "conv",
                Operator::Conv2d {
                    stride: [1; 2],
                    padding: [1; 2],
                    dilation: [1; 2],
                    groups: 1,
                },
                ["x", "0.weight", "0.bias"],
            ),
            Operation::new("activation", Operator::Relu, ["conv"]),
            Operation::new(
                "pool",
                Operator::MaxPool2d {
                    kernel_size: [2; 2],
                    stride: [2; 2],
                    padding: [0; 2],
                    dilation: [1; 2],
                },
                ["activation"],
            ),
            Operation::new("flat", Operator::Flatten { start: 1, end: -1 }, ["pool"]),
            Operation::new("scores", Operator::Linear, ["flat", "4.weight", "4.bias"]),
        ],
        Tree::Tensor("scores".into()),
    );
    let state = model
        .var_store()
        .variables()
        .into_iter()
        .map(|(name, tensor)| (name, StateRole::Parameter, tensor));
    Ok(Model::new(program, state)?)
}

fn run(paths: &[OsString]) -> Result<()> {
    RuntimeConfig {
        seed: 42,
        threads: Some(1),
    }
    .apply()?;
    let (images, labels) = samples(paths)?;
    let step = |model: &Sequential, opt: &mut Optimizer, index: i64| -> Result<()> {
        let output = model.forward(&images.f_narrow(0, index * BATCH, BATCH)?)?;
        let targets = labels.f_narrow(0, index * BATCH, BATCH)?;
        opt.backward_step(&functional::cross_entropy(&output, &targets)?)?;
        Ok(())
    };
    let (original, mut optimizer) = classifier()?;
    step(&original, &mut optimizer, 0)?;

    let dir = std::env::temp_dir().join(format!(
        "rusttorch-cnn-{}-{}",
        std::process::id(),
        SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos()
    ));
    fs::create_dir(&dir)?;
    let path = dir.join("step1.rtckpt");
    let limits = CheckpointLimits::default();
    checkpoint::save(&path, original.var_store(), &mut optimizer, &1_i64, limits)?;
    step(&original, &mut optimizer, 1)?;

    let (mut resumed, mut restored) = classifier()?;
    let checkpoint = TrainingCheckpoint::<i64>::read(path, limits)?;
    let next = checkpoint.restore(resumed.var_store(), &mut restored)?;
    assert_eq!(next, 1);
    step(&resumed, &mut restored, next)?;
    for (name, weight) in original.var_store().variables() {
        assert!(
            weight.f_equal(&resumed.var_store().variables()[&name])?,
            "{name}"
        );
    }
    assert_eq!(optimizer.state_dict()?, restored.state_dict()?);
    println!("Resumed update matched all weights and Adam moments exactly.");

    resumed.eval();
    let held_out = images.f_narrow(0, 2 * BATCH, BATCH)?;
    let logits = no_grad(|| resumed.forward(&held_out))?;
    let exported = portable(&resumed)?;
    let pt2 = dir.join("digits.pt2");
    let onnx = dir.join("digits.onnx");
    exported.save_pt2(&pt2)?;
    exported.save_onnx(&onnx)?;
    for model in [Model::load_pt2(pt2)?, Model::load_onnx(onnx)?] {
        let output = no_grad(|| model.run(std::slice::from_ref(&held_out)))?;
        assert!(logits.f_allclose(&output[0], 1e-5, 1e-6, false)?);
    }
    println!("PT2 and ONNX reproduced the eager logits for {BATCH} held-out images.");
    fs::remove_dir_all(dir)?;
    Ok(())
}

fn main() -> Result<()> {
    run(&std::env::args_os().skip(1).collect::<Vec<_>>())
}

#[test]
fn offline_cnn_resume_and_interchange() -> Result<()> {
    run(&[])
}
