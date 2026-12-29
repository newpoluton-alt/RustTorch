use rusttorch::{
    Kind, Result, Tensor,
    testing::{GradcheckOptions, gradcheck_many, gradgradcheck},
};
use std::process::Command;

fn coupled(a: &[Tensor]) -> Result<Vec<Tensor>> {
    Ok(vec![
        a[0].f_mul(&a[1])?.f_sin()?,
        a[0].f_square()?.f_sum(Kind::Double)?.f_mul(&a[1])?,
    ])
}

fn wrong_first(a: &[Tensor]) -> Result<Vec<Tensor>> {
    Ok(vec![
        a[0].f_mul(&a[1])?.f_sin()?,
        a[0].f_square()?
            .f_sum(Kind::Double)?
            .f_mul(&a[1].f_detach()?)?,
    ])
}

fn wrong_second(a: &[Tensor]) -> Result<Vec<Tensor>> {
    // The correction and its first derivative vanish at every evaluation,
    // yet its recorded second derivative is 2 instead of zero.
    let correction = a[0].f_sub(&a[0].f_detach()?)?.f_square()?;
    Ok(vec![
        a[0].f_mul(&a[1])?.f_sin()?,
        a[0].f_square()?
            .f_add(&correction)?
            .f_sum(Kind::Double)?
            .f_mul(&a[1])?,
    ])
}

fn fixture() -> (Tensor, Tensor, Tensor, Tensor) {
    (
        Tensor::from_slice(&[0.3f64, -0.7]).set_requires_grad(true),
        Tensor::from(0.5f64),
        Tensor::from_slice(&[0.4f64, -0.2]).set_requires_grad(true),
        Tensor::from(1.3f64),
    )
}

#[test]
fn gradcheck_many_checks_every_block_and_preserves_input_gradients() -> Result<()> {
    let (x, y, _, _) = fixture();
    x.f_sum(Kind::Double)?.f_backward()?;
    let inputs = [&x, &y];
    rusttorch::testing::gradcheck_many(coupled, &inputs, GradcheckOptions::default())?;
    assert!(
        rusttorch::testing::gradcheck_many(wrong_first, &inputs, GradcheckOptions::default())
            .is_err()
    );
    assert_eq!(Vec::<f64>::try_from(&x.grad())?, [1., 1.]);
    assert!(!y.requires_grad());
    let strided = Tensor::from_slice(&[0.3f64, 0.1, -0.7, 0.2])
        .reshape([2, 2])
        .transpose(0, 1);
    gradcheck_many(coupled, &[&strided, &y], GradcheckOptions::default())
}

#[test]
fn gradgradcheck_checks_inputs_and_differentiable_seeds() -> Result<()> {
    let (x, y, u, v) = fixture();
    let inputs = [&x, &y];
    let seeds = [&u, &v];
    let options = GradcheckOptions::default();
    rusttorch::testing::gradgradcheck(coupled, &inputs, &seeds, options)?;
    gradcheck_many(wrong_second, &inputs, options)?;
    let bad =
        rusttorch::testing::gradgradcheck(wrong_second, &inputs, &seeds, options).unwrap_err();
    assert!(bad.to_string().contains("values differ"), "{bad}");
    // An enclosing inference scope must not turn both derivatives into zeros.
    rusttorch::no_grad(|| {
        gradcheck_many(coupled, &inputs, options)?;
        gradgradcheck(coupled, &inputs, &seeds, options)?;
        assert!(gradgradcheck(wrong_second, &inputs, &seeds, options).is_err());
        Ok::<(), rusttorch::RustTorchError>(())
    })?;
    // Only the seed derivative is nonzero for a linear map.
    gradgradcheck(
        |a| Ok(vec![a[0].f_mul_scalar(3.)?]),
        &inputs,
        &[&u],
        options,
    )?;
    assert!(!x.grad().defined() && !u.grad().defined());
    assert!(!y.requires_grad() && !v.requires_grad());
    Ok(())
}

#[test]
fn derivative_checks_bound_combined_work_and_shape_changes() -> Result<()> {
    let (x, y, u, v) = fixture();
    let inputs = [&x, &y];
    let seeds = [&u, &v];
    let limit = |max_jacobian_elements| GradcheckOptions {
        max_jacobian_elements,
        ..Default::default()
    };
    gradcheck_many(coupled, &inputs, limit(9))?;
    assert!(gradcheck_many(coupled, &inputs, limit(8)).is_err());
    gradgradcheck(coupled, &inputs, &seeds, limit(18))?;
    assert!(gradgradcheck(|_| panic!("over budget"), &inputs, &seeds, limit(17)).is_err());
    assert!(gradcheck_many(|_| panic!("over budget"), &inputs, limit(2)).is_err());
    assert!(gradcheck_many(coupled, &[], limit(10)).is_err());
    assert!(gradcheck_many(|_| Ok(vec![]), &inputs, limit(10)).is_err());
    assert!(gradgradcheck(coupled, &inputs, &[&u], limit(30)).is_err());
    assert!(gradgradcheck(coupled, &inputs, &[&u, &v.reshape([1])], limit(30)).is_err());
    assert!(gradgradcheck(coupled, &inputs, &[&u, &Tensor::from(f64::NAN)], limit(30)).is_err());
    assert!(gradcheck_many(coupled, &[&x, &y.to_kind(Kind::Float)], limit(20)).is_err());
    // The total element count is unchanged while the second output changes shape.
    let change = |a: &[Tensor]| {
        let mut out = coupled(a)?;
        if a[1].double_value(&[]) > 0.5 {
            out[1] = out[1].f_reshape([1])?;
        }
        Ok(out)
    };
    assert!(gradcheck_many(change, &inputs, limit(20)).is_err());
    assert!(gradgradcheck(change, &inputs, &seeds, limit(20)).is_err());
    Ok(())
}

#[test]
#[ignore = "requires the pinned CPU PyTorch environment"]
fn pinned_python_derivative_checks_match() {
    let output = Command::new("python")
        .arg("tests/python_reference/derivative_checks.py")
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let expected: [bool; 5] = serde_json::from_slice(&output.stdout).unwrap();
    let (x, y, u, v) = fixture();
    let inputs = [&x, &y];
    let seeds = [&u, &v];
    let options = GradcheckOptions::default();
    assert_eq!(
        [
            gradcheck_many(coupled, &inputs, options).is_ok(),
            gradcheck_many(wrong_first, &inputs, options).is_ok(),
            gradgradcheck(coupled, &inputs, &seeds, options).is_ok(),
            gradcheck_many(wrong_second, &inputs, options).is_ok(),
            gradgradcheck(wrong_second, &inputs, &seeds, options).is_ok(),
        ],
        expected
    );
}
