use rusttorch::{
    DeviceSpec, Kind, Tensor,
    checkpoint::{self, CheckpointLimits, TrainingCheckpoint},
    nn::Sequential,
    optim::{Adam, AdamW},
};
use std::process::Command;

#[test]
#[ignore = "requires pinned PyTorch and safetensors"]
fn named_adam_checkpoints_resume_in_both_languages()
-> std::result::Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::temp_dir().join(format!("rusttorch-adam-interop-{}", std::process::id()));
    std::fs::create_dir(&dir)?;
    let python = std::env::var("RUSTTORCH_PYTHON").unwrap_or_else(|_| "python3".into());
    let fixture = |phase: &str| {
        assert!(
            Command::new(&python)
                .args(["tests/python_reference/checkpoint_interop.py", phase])
                .arg(&dir)
                .status()
                .unwrap()
                .success()
        );
    };
    fixture("generate");
    for family in ["adam", "adamw"] {
        let initial = dir.join(format!("{family}.pt"));
        let converted = dir.join(format!("{family}.rtckpt"));
        let saved = dir.join(format!("{family}-continued.rtckpt"));
        let exported = dir.join(format!("{family}-continued.pt"));
        assert!(
            Command::new(&python)
                .args(["scripts/checkpoint_interop.py", "from-pytorch"])
                .arg(initial)
                .arg(&converted)
                .status()?
                .success()
        );
        let model = Sequential::builder().linear(2, 1).build(DeviceSpec::Cpu)?;
        let mut optimizer = if family == "adam" {
            Adam::builder().build(model.var_store())?
        } else {
            AdamW::builder().build(model.var_store())?
        };
        let limits = CheckpointLimits::default();
        let checkpoint = TrainingCheckpoint::<u64>::read(&converted, limits)?;
        let step = checkpoint.restore(model.var_store(), &mut optimizer)?;
        assert_eq!(step, 2);
        let x = Tensor::from_slice(&[0.5_f32, -1., 2., 0.25]).view([2, 2]);
        optimizer.backward_step(&model.forward(&x)?.square().mean(Kind::Float))?;
        checkpoint::save(
            &saved,
            model.var_store(),
            &mut optimizer,
            &(step + 1),
            limits,
        )?;
        assert!(
            Command::new(&python)
                .args(["scripts/checkpoint_interop.py", "to-pytorch"])
                .arg(saved)
                .arg(exported)
                .args(["--parameter-order", "0.weight", "0.bias"])
                .status()?
                .success()
        );
    }
    fixture("verify");
    std::fs::remove_dir_all(dir)?;
    Ok(())
}
