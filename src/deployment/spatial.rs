//! Shape rules for the NCHW subset shared by portable JSON, PT2 and ONNX.
//! PyTorch v2.13.0 cf30153c4c131c8164ee7798e5022d810682e2cb,
//! aten/src/ATen/native/{ConvUtils,Pool}.h (conv_output_size, pooling_output_shape).

use super::*;

// Check both branches without executing either or altering running statistics.
pub(super) fn validate(program: &Program, state: &BTreeMap<String, Tensor>) -> Result<()> {
    let mut needs_shapes = false;
    for node in &program.operations {
        needs_shapes |= node.operator.requires_shape_validation();
        match &node.operator {
            Operator::BatchNorm2dEval { .. } => {
                for name in &node.inputs[3..] {
                    if state.get(name).is_none_or(Tensor::requires_grad) {
                        return Err(error(
                            "BatchNorm2dEval requires non-trainable running statistics in model state",
                        ));
                    }
                }
            }
            Operator::If {
                then_branch,
                else_branch,
                ..
            } => {
                validate(then_branch, state)?;
                validate(else_branch, state)?;
            }
            _ => {}
        }
    }
    if needs_shapes {
        infer_program_specs(program, state)?;
    }
    Ok(())
}

fn positive(d: &Dimension) -> Result<i64> {
    match d {
        Dimension::Known(n) if *n > 0 && i32::try_from(*n).is_ok() => Ok(*n),
        _ => Err(error(
            "image channel and spatial dimensions must be fixed positive i32 values",
        )),
    }
}

pub(super) fn dimensions(op: &Operator, inputs: &[&ValueSpec]) -> Result<Vec<Dimension>> {
    let image = inputs[0];
    if !matches!(image.dtype, DType::Float | DType::Double) || image.dimensions.len() != 4 {
        return Err(error("image operations require NCHW Float or Double input"));
    }
    let channels = positive(&image.dimensions[1])?;
    let height = positive(&image.dimensions[2])?;
    let width = positive(&image.dimensions[3])?;
    let (out_channels, kernel, stride, padding, dilation) = match op {
        Operator::BatchNorm2dEval { .. } => {
            if inputs[1..]
                .iter()
                .any(|spec| spec.dimensions != [Dimension::Known(channels)])
            {
                return Err(error(
                    "BatchNorm2dEval needs one value per channel in each vector",
                ));
            }
            return Ok(image.dimensions.clone());
        }
        Operator::GlobalAvgPool2d => {
            return Ok(vec![
                image.dimensions[0].clone(),
                Dimension::Known(channels),
                Dimension::Known(1),
                Dimension::Known(1),
            ]);
        }
        Operator::Conv2d {
            stride,
            padding,
            dilation,
            groups,
        } => {
            let [out, per_group, height, width] = inputs[1].dimensions.as_slice() else {
                return Err(error("Conv2d requires OIHW weight"));
            };
            let out_channels = positive(out)?;
            let kernel = [positive(height)?, positive(width)?];
            crate::nn::functional::validate_conv_config(
                channels,
                out_channels,
                &kernel,
                stride,
                padding,
                dilation,
                *groups,
            )?;
            if positive(per_group)? != channels / groups {
                return Err(error(
                    "Conv2d weight channels disagree with input and groups",
                ));
            }
            if inputs.len() == 3 && inputs[2].dimensions != [Dimension::Known(out_channels)] {
                return Err(error("Conv2d bias needs one element per output channel"));
            }
            (out_channels, kernel, stride, padding, dilation)
        }
        Operator::MaxPool2d {
            kernel_size,
            stride,
            padding,
            dilation,
        } => {
            if (0..2).any(|i| padding[i] > kernel_size[i] / 2) {
                return Err(error("MaxPool2d padding exceeds half the kernel size"));
            }
            (channels, *kernel_size, stride, padding, dilation)
        }
        _ => unreachable!("only image operators have spatial dimensions"),
    };
    let mut spatial = [0; 2];
    for i in 0..2 {
        let size = [height, width][i];
        if [kernel[i], stride[i], dilation[i]]
            .iter()
            .any(|&v| v <= 0 || i32::try_from(v).is_err())
            || padding[i] < 0
            || i32::try_from(padding[i]).is_err()
        {
            return Err(error("invalid image kernel, stride, dilation or padding"));
        }
        // All operands fit i32, so both expressions fit i64 without wrapping.
        let padded = size + 2 * padding[i];
        let effective = (kernel[i] - 1) * dilation[i] + 1;
        if padded < effective || i32::try_from(padded).is_err() {
            return Err(error(
                "image window exceeds input or spatial indexing limits",
            ));
        }
        spatial[i] = (padded - effective) / stride[i] + 1;
    }
    let batch = &image.dimensions[0];
    let count = match batch {
        Dimension::Known(n) => *n,
        Dimension::Symbol { min, .. } => *min,
    };
    byte_count(
        &[count.max(1), out_channels, spatial[0], spatial[1]],
        image.dtype,
    )?;
    Ok(vec![
        batch.clone(),
        Dimension::Known(out_channels),
        Dimension::Known(spatial[0]),
        Dimension::Known(spatial[1]),
    ])
}
