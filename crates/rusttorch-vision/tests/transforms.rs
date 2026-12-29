use rusttorch_core::{Device, Kind, Tensor};
use rusttorch_vision::{BoundingBox, Keypoint, Result, VisionSample};

fn sample() -> Result<VisionSample> {
    let image = Tensor::arange(18, (Kind::Uint8, Device::Cpu)).reshape([3, 2, 3]);
    let mut sample = VisionSample::new(image, Some(42))?;
    sample.mask = Some(Tensor::from_slice(&[0_i64, 1, 2, 3, 4, 1_i64 << 40]).reshape([2, 3]));
    sample.boxes.push(BoundingBox {
        x_min: 0.25,
        x_max: 2.,
        y_min: 0.5,
        y_max: 2.,
        category: 7,
    });
    sample.keypoints.push(Keypoint {
        x: 1.,
        y: 0.25,
        visibility: 2,
    });
    Ok(sample)
}

#[test]
fn quarter_turns_and_vertical_flip_preserve_targets_and_large_mask_ids() -> Result<()> {
    let original = sample()?;
    let rotated = sample()?.rotate90(1)?;
    rotated.validate()?;
    assert_eq!(rotated.image.size(), [3, 3, 2]);
    assert_eq!(rotated.label, Some(42));
    assert_eq!(
        rotated.boxes,
        [BoundingBox {
            x_min: 0.5,
            x_max: 2.,
            y_min: 1.,
            y_max: 2.75,
            category: 7
        }]
    );
    assert_eq!(
        rotated.keypoints,
        [Keypoint {
            x: 0.25,
            y: 2.,
            visibility: 2
        }]
    );
    assert_eq!(
        rotated.mask.as_ref().unwrap().int64_value(&[0, 1]),
        1_i64 << 40
    );
    let restored = rotated.rotate90(-1)?;
    assert_eq!(restored.boxes, original.boxes);
    assert_eq!(restored.keypoints, original.keypoints);
    assert!(restored.image.equal(&original.image));
    assert!(
        restored
            .mask
            .unwrap()
            .equal(original.mask.as_ref().unwrap())
    );
    let flipped = sample()?.vertical_flip()?;
    assert_eq!(flipped.keypoints[0].y, 1.75);
    assert_eq!(flipped.boxes[0].y_min, 0.);
    assert_eq!(flipped.boxes[0].y_max, 1.5);
    assert_eq!(
        flipped.mask.as_ref().unwrap().int64_value(&[0, 2]),
        1_i64 << 40
    );
    assert!(flipped.vertical_flip()?.image.equal(&original.image));
    assert!(sample()?.rotate90(i64::MIN)?.image.equal(&original.image));
    Ok(())
}

#[test]
fn channel_statistics_invert_and_invalid_transforms_fail() -> Result<()> {
    let mean = [0.1, 0.2, 0.3];
    let std = [0.5, 0.25, 0.125];
    let rgb = sample()?.to_float()?;
    let input = rgb.image.shallow_clone();
    let normalized = rgb.normalize(mean, std)?;
    assert!((normalized.image.double_value(&[0, 0, 0]) + 0.2).abs() < 1e-6);
    let restored = normalized.denormalize(mean, std)?;
    assert!(restored.image.allclose(&input, 1e-6, 1e-7, false));
    assert_eq!(input.double_value(&[0, 0, 0]), 0.);
    assert!(sample()?.normalize(mean, std).is_err());
    assert!(sample()?.to_float()?.normalize([f32::NAN; 3], std).is_err());
    assert!(sample()?.to_float()?.denormalize(mean, [0.; 3]).is_err());
    let mut invalid = sample()?;
    invalid.boxes[0].x_max = 4.;
    assert!(invalid.rotate90(2).is_err());
    Ok(())
}

#[test]
#[ignore = "requires pinned Python PyTorch and SafeTensors"]
fn transformed_pixels_masks_and_gradients_match_pinned_python()
-> std::result::Result<(), Box<dyn std::error::Error>> {
    let path = std::env::temp_dir().join(format!(
        "rusttorch-vision-{}.safetensors",
        std::process::id()
    ));
    let python = std::env::var("RUSTTORCH_PYTHON").unwrap_or_else(|_| "python".into());
    let status = std::process::Command::new(python)
        .arg("tests/transforms.py")
        .arg(&path)
        .status()?;
    assert!(status.success());
    let reference = Tensor::read_safetensors(&path)?
        .into_iter()
        .collect::<std::collections::BTreeMap<_, _>>();
    std::fs::remove_file(path)?;
    let mut sample = sample()?.to_float()?;
    let pixels = sample.image.set_requires_grad(true);
    sample.image = pixels.shallow_clone();
    let result = sample
        .normalize([0.1, 0.2, 0.3], [0.2, 0.5, 1.])?
        .rotate90(-1)?
        .vertical_flip()?;
    assert!(
        result
            .image
            .allclose(&reference["image"], 1e-6, 1e-7, false)
    );
    assert!(result.mask.unwrap().equal(&reference["mask"]));
    result.image.square().sum(Kind::Float).backward();
    assert!(
        pixels
            .grad()
            .allclose(&reference["gradient"], 1e-6, 1e-7, false)
    );
    Ok(())
}
